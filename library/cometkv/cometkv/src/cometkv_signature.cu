#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <vector>

#include "cometkv_signature_kernel.cuh"
#include "cometkv_topk_kernel.cuh"
#include "cometkv_tc_score_kernel.cuh"
#include "cometkv_pps_kernel.cuh"

namespace {

void check_cuda_tensor(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_cuda_tensor_allow_strided(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
}

void check_int32_tensor(const torch::Tensor& tensor, const char* name) {
    check_cuda_tensor(tensor, name);
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
}

}  // namespace


void asym_signature_score_into(
    torch::Tensor query_proj,
    torch::Tensor query_proj_total,
    torch::Tensor keys,
    torch::Tensor range_starts,
    torch::Tensor range_ends,
    torch::Tensor scores,
    int64_t sig_bits_used,
    int64_t active_candidates,
    c10::optional<torch::Tensor> norm_lo,
    c10::optional<torch::Tensor> norm_step) {
    check_cuda_tensor(query_proj, "query_proj");
    check_cuda_tensor(query_proj_total, "query_proj_total");
    check_cuda_tensor(keys, "keys");
    check_int32_tensor(range_starts, "range_starts");
    check_int32_tensor(range_ends, "range_ends");
    check_cuda_tensor(scores, "scores");
    TORCH_CHECK(query_proj.scalar_type() == torch::kFloat32, "query_proj must be fp32");
    TORCH_CHECK(query_proj_total.scalar_type() == torch::kFloat32, "query_proj_total must be fp32");
    TORCH_CHECK(keys.scalar_type() == torch::kUInt8, "keys must be uint8");
    TORCH_CHECK(scores.scalar_type() == torch::kFloat32, "scores must be fp32");
    TORCH_CHECK(keys.dim() == 3, "keys must be [rows, tokens, sig_bytes]");

    const int64_t rows = keys.size(0);
    const int64_t tokens = keys.size(1);
    const int64_t sig_bytes = keys.size(2);
    const int64_t proj_width = query_proj.size(1);
    TORCH_CHECK(query_proj.sizes().vec() == std::vector<int64_t>({rows, proj_width}), "query_proj must be [rows, width]");
    TORCH_CHECK(query_proj_total.sizes().vec() == std::vector<int64_t>({rows}), "query_proj_total must be [rows]");
    TORCH_CHECK(scores.sizes().vec() == std::vector<int64_t>({rows, tokens}), "scores must be [rows, tokens]");
    TORCH_CHECK(range_starts.sizes().vec() == std::vector<int64_t>({rows, cometkv::kMaxRanges}), "range_starts must be [rows, 2]");
    TORCH_CHECK(range_ends.sizes().vec() == std::vector<int64_t>({rows, cometkv::kMaxRanges}), "range_ends must be [rows, 2]");
    TORCH_CHECK(sig_bits_used > 0 && sig_bits_used <= cometkv::kMaxHammingDistance, "sig_bits_used must be in (0, 128]");
    TORCH_CHECK(sig_bits_used % 8 == 0, "sig_bits_used must be a multiple of 8");
    TORCH_CHECK(sig_bits_used <= proj_width * 1, "sig_bits_used must fit query_proj width");
    TORCH_CHECK(sig_bits_used / 8 <= sig_bytes, "sig_bits_used must fit signature bytes");

    const float* norm_lo_ptr = nullptr;
    const float* norm_step_ptr = nullptr;
    if (norm_lo.has_value() || norm_step.has_value()) {
        TORCH_CHECK(norm_lo.has_value() && norm_step.has_value(), "norm_lo/norm_step must be passed together");
        check_cuda_tensor(norm_lo.value(), "norm_lo");
        check_cuda_tensor(norm_step.value(), "norm_step");
        TORCH_CHECK(norm_lo->scalar_type() == torch::kFloat32 && norm_step->scalar_type() == torch::kFloat32,
                    "norm_lo/norm_step must be fp32");
        TORCH_CHECK(norm_lo->sizes().vec() == std::vector<int64_t>({rows}), "norm_lo must be [rows]");
        TORCH_CHECK(norm_step->sizes().vec() == std::vector<int64_t>({rows}), "norm_step must be [rows]");
        TORCH_CHECK(sig_bits_used / 8 < sig_bytes, "asym_n8 needs a spare signature byte for the norm code");
        norm_lo_ptr = norm_lo->data_ptr<float>();
        norm_step_ptr = norm_step->data_ptr<float>();
    }

    int64_t candidates = active_candidates >= 0 ? std::min<int64_t>(active_candidates, tokens) : tokens;
    const int64_t max_chunks = (candidates + cometkv::kHammingTopkChunkSize - 1) / cometkv::kHammingTopkChunkSize;
    if (rows == 0 || max_chunks == 0) {
        return;
    }
    dim3 grid(rows, max_chunks);
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::asym_signature_score_kernel<<<grid, cometkv::kHammingTopkThreads, 0, stream>>>(
        query_proj.data_ptr<float>(),
        query_proj_total.data_ptr<float>(),
        keys.data_ptr<uint8_t>(),
        range_starts.data_ptr<int32_t>(),
        range_ends.data_ptr<int32_t>(),
        norm_lo_ptr,
        norm_step_ptr,
        scores.data_ptr<float>(),
        static_cast<int>(rows),
        static_cast<int>(tokens),
        static_cast<int>(sig_bytes),
        static_cast<int>(sig_bits_used),
        static_cast<int>(proj_width),
        static_cast<int>(max_chunks));
}


void grouped_signature_score_into(
    torch::Tensor query_proj, torch::Tensor query_total, torch::Tensor keys,
    torch::Tensor range_starts, torch::Tensor range_ends,
    torch::Tensor norm_lo, torch::Tensor norm_step, torch::Tensor center_bias,
    torch::Tensor head_logits, torch::Tensor chunk_lse, torch::Tensor head_lse,
    torch::Tensor scores, int64_t sig_bits_used, int64_t active_candidates,
    int64_t prompt_length, int64_t indexed_length, int64_t block_size, int64_t overlap,
    double residual_scale, double bias_scale, bool normalize_heads, bool use_lookup) {
    check_cuda_tensor(keys, "keys");
    const c10::cuda::CUDAGuard device_guard(keys.device());
    TORCH_CHECK(keys.dim() == 3 && keys.scalar_type() == torch::kUInt8,
                "keys must be uint8 [rows, tokens, sig_bytes]");
    check_cuda_tensor(query_proj, "query_proj");
    TORCH_CHECK(query_proj.dim() == 3, "query_proj must be [rows, group, width]");
    const int64_t rows = keys.size(0), tokens = keys.size(1), bytes = keys.size(2);
    const int64_t group = query_proj.size(1), width = query_proj.size(2);
    TORCH_CHECK(norm_lo.dim() == 2, "norm_lo must be [rows, blocks]");
    const int64_t blocks = norm_lo.size(1);
    const int64_t chunk_capacity = (tokens + 255) / 256;
    for (const auto& item : std::vector<std::pair<torch::Tensor, const char*>>{
             {query_proj, "query_proj"}, {query_total, "query_total"},
             {norm_lo, "norm_lo"}, {norm_step, "norm_step"}, {center_bias, "center_bias"},
             {head_logits, "head_logits"}, {chunk_lse, "chunk_lse"},
             {head_lse, "head_lse"}, {scores, "scores"}}) {
        check_cuda_tensor(item.first, item.second);
        TORCH_CHECK(item.first.scalar_type() == torch::kFloat32, item.second, " must be fp32");
        TORCH_CHECK(item.first.device() == keys.device(), item.second, " must be on the keys device");
    }
    check_int32_tensor(range_starts, "range_starts");
    check_int32_tensor(range_ends, "range_ends");
    TORCH_CHECK(range_starts.device() == keys.device() && range_ends.device() == keys.device(),
                "ranges must be on the keys device");
    TORCH_CHECK(group > 0 && query_proj.size(0) == rows, "query group/rows mismatch");
    TORCH_CHECK(sig_bits_used > 0 && sig_bits_used <= 128 && sig_bits_used % 8 == 0
                && sig_bits_used <= width && sig_bits_used / 8 < bytes,
                "invalid signature dimensions: reserve one byte for the norm");
    TORCH_CHECK(query_total.sizes().vec() == std::vector<int64_t>({rows, group}), "query_total shape mismatch");
    TORCH_CHECK(norm_lo.size(0) == rows && blocks > 0 && norm_step.sizes() == norm_lo.sizes(), "norm shapes mismatch");
    TORCH_CHECK(center_bias.sizes().vec() == std::vector<int64_t>({rows, group, blocks}), "center_bias shape mismatch");
    TORCH_CHECK(head_logits.sizes().vec() == std::vector<int64_t>({rows, group, tokens}), "head_logits shape mismatch");
    TORCH_CHECK(chunk_lse.sizes().vec() == std::vector<int64_t>({rows, group, chunk_capacity}), "chunk_lse shape mismatch");
    TORCH_CHECK(head_lse.sizes().vec() == std::vector<int64_t>({rows, group}), "head_lse shape mismatch");
    TORCH_CHECK(scores.sizes().vec() == std::vector<int64_t>({rows, tokens}), "scores shape mismatch");
    TORCH_CHECK(range_starts.sizes().vec() == std::vector<int64_t>({rows, 2})
                && range_ends.sizes() == range_starts.sizes(), "ranges must be [rows, 2]");
    TORCH_CHECK(prompt_length >= 0 && prompt_length <= tokens && block_size > 0 && overlap >= 0,
                "invalid block layout");
    TORCH_CHECK(indexed_length >= 0 && indexed_length <= tokens, "invalid indexed_length");
    const int64_t required_blocks = indexed_length > prompt_length
        ? 2 + (indexed_length - prompt_length - 1 + overlap) / block_size : 1;
    TORCH_CHECK(blocks >= required_blocks, "block metadata does not cover signature capacity");
    TORCH_CHECK(normalize_heads || group == 1, "unnormalized scoring requires one query group");
    const int64_t candidates = active_candidates < 0 ? tokens : std::min(active_candidates, tokens);
    const int64_t chunks = (candidates + 255) / 256;
    if (!rows || !chunks) return;
    dim3 grid(rows, chunks, (group + 3) / 4);
    auto stream = at::cuda::getCurrentCUDAStream();
    // Unnormalized group=1 writes directly into the final score buffer.
    float* logit_ptr = normalize_heads ? head_logits.data_ptr<float>() : scores.data_ptr<float>();
    #define COMETKV_GROUPED_ARGS \
        query_proj.data_ptr<float>(), query_total.data_ptr<float>(), keys.data_ptr<uint8_t>(), \
        range_starts.data_ptr<int32_t>(), range_ends.data_ptr<int32_t>(), \
        norm_lo.data_ptr<float>(), norm_step.data_ptr<float>(), center_bias.data_ptr<float>(), \
        logit_ptr, chunk_lse.data_ptr<float>(), static_cast<int>(tokens), static_cast<int>(bytes), \
        static_cast<int>(sig_bits_used), static_cast<int>(width), static_cast<int>(group), \
        static_cast<int>(blocks), static_cast<int>(chunk_capacity), static_cast<int>(prompt_length), \
        static_cast<int>(block_size), static_cast<int>(overlap), \
        static_cast<float>(residual_scale), static_cast<float>(bias_scale)
    if (normalize_heads) {
        if (use_lookup)
            cometkv::grouped_signature_logits_kernel<true, true><<<grid, 256, 0, stream>>>(COMETKV_GROUPED_ARGS);
        else
            cometkv::grouped_signature_logits_kernel<true><<<grid, 256, 0, stream>>>(COMETKV_GROUPED_ARGS);
        cometkv::grouped_signature_lse_kernel<<<rows * group, 256, 0, stream>>>(
            chunk_lse.data_ptr<float>(), head_lse.data_ptr<float>(), group, chunks, chunk_capacity);
        cometkv::grouped_signature_merge_kernel<<<dim3(rows, chunks), 256, 0, stream>>>(
            head_logits.data_ptr<float>(), head_lse.data_ptr<float>(),
            range_starts.data_ptr<int32_t>(), range_ends.data_ptr<int32_t>(),
            scores.data_ptr<float>(), group, tokens);
    } else {
        if (use_lookup)
            cometkv::grouped_signature_logits_kernel<false, true><<<grid, 256, 0, stream>>>(COMETKV_GROUPED_ARGS);
        else
            cometkv::grouped_signature_logits_kernel<false><<<grid, 256, 0, stream>>>(COMETKV_GROUPED_ARGS);
    }
    #undef COMETKV_GROUPED_ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// Largest dynamic shared memory one tail-merge block may request on this device (opt-in carve-out
// minus the kernel's static reductions and a small margin), cached per device.
template <typename Kernel>
size_t tail_merge_dynamic_smem_limit(Kernel kernel, int device) {
    static size_t limits[64] = {};
    TORCH_CHECK(device >= 0 && device < 64, "unsupported CUDA device index");
    if (!limits[device]) {
        int optin = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        cudaFuncAttributes attributes;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        limits[device] = static_cast<size_t>(optin) - attributes.sharedSizeBytes - 512;
    }
    return limits[device];
}

void sampled_tail_attention_merge(
    torch::Tensor queries,      // [rows, group, dim] bf16
    torch::Tensor tail_keys,    // [rows, m, dim] bf16
    torch::Tensor tail_values,  // [rows, m, dim] bf16
    torch::Tensor corr,         // [rows, m] fp32
    torch::Tensor out_main,     // [rows, group, dim] bf16 (in/out)
    torch::Tensor lse_main,     // [rows, group] fp32
    double scale,
    double clip,
    c10::optional<torch::Tensor> sample_indices,
    c10::optional<torch::Tensor> head_indices,
    int64_t head_len,
    c10::optional<torch::Tensor> log_gamma = c10::nullopt,
    c10::optional<torch::Tensor> out_exact_logits = c10::nullopt,
    c10::optional<torch::Tensor> out_tail_mass = c10::nullopt) {
    check_cuda_tensor(queries, "queries");
    check_cuda_tensor(tail_keys, "tail_keys");
    check_cuda_tensor(tail_values, "tail_values");
    check_cuda_tensor(corr, "corr");
    check_cuda_tensor(out_main, "out_main");
    check_cuda_tensor(lse_main, "lse_main");
    TORCH_CHECK(queries.scalar_type() == torch::kBFloat16, "queries must be bf16");
    TORCH_CHECK(tail_keys.scalar_type() == torch::kBFloat16, "tail_keys must be bf16");
    TORCH_CHECK(tail_values.scalar_type() == torch::kBFloat16, "tail_values must be bf16");
    TORCH_CHECK(out_main.scalar_type() == torch::kBFloat16, "out_main must be bf16");
    TORCH_CHECK(corr.scalar_type() == torch::kFloat32, "corr must be fp32");
    TORCH_CHECK(lse_main.scalar_type() == torch::kFloat32, "lse_main must be fp32");
    TORCH_CHECK(queries.dim() == 3 && tail_keys.dim() == 3 && tail_values.dim() == 3,
                "queries/tail_keys/tail_values must be 3D");
    TORCH_CHECK(queries.is_contiguous() && tail_keys.is_contiguous()
                && tail_values.is_contiguous() && corr.is_contiguous()
                && out_main.is_contiguous() && lse_main.is_contiguous(),
                "all sampled-tail tensors must be contiguous");
    const int64_t rows = queries.size(0);
    const int64_t group = queries.size(1);
    const int64_t dim = queries.size(2);
    const int64_t m = tail_keys.size(1);
    TORCH_CHECK(tail_keys.size(0) == rows && tail_values.size(0) == rows, "rows mismatch");
    TORCH_CHECK(tail_keys.size(2) == dim && tail_values.size(2) == dim, "dim mismatch");
    TORCH_CHECK(tail_values.size(1) == m, "tail_values m mismatch");
    TORCH_CHECK(corr.size(0) == rows && corr.size(1) == m, "corr must be [rows, m]");
    TORCH_CHECK(out_main.sizes() == queries.sizes(), "out_main must match queries shape");
    TORCH_CHECK(lse_main.size(0) == rows && lse_main.size(1) == group, "lse_main must be [rows, group]");
    TORCH_CHECK(dim <= 256, "head_dim must be <= 256");
    TORCH_CHECK(sample_indices.has_value() == head_indices.has_value(),
                "sample_indices and head_indices must be provided together");
    const int32_t* sample_ptr = nullptr;
    const int32_t* head_ptr = nullptr;
    int64_t head_stride = 0;
    if (sample_indices.has_value()) {
        const auto& samples = sample_indices.value();
        const auto& heads = head_indices.value();
        check_cuda_tensor(samples, "sample_indices");
        check_cuda_tensor(heads, "head_indices");
        TORCH_CHECK(samples.device() == queries.device() && heads.device() == queries.device(),
                    "sample/head indices must be on the query device");
        TORCH_CHECK(samples.scalar_type() == torch::kInt32 && heads.scalar_type() == torch::kInt32,
                    "sample/head indices must be int32");
        TORCH_CHECK(samples.is_contiguous() && heads.is_contiguous(), "indices must be contiguous");
        TORCH_CHECK(samples.dim() == 2 && samples.size(0) == rows && samples.size(1) == m,
                    "sample_indices must be [rows, m]");
        TORCH_CHECK(heads.dim() == 2 && heads.size(0) == rows, "head_indices must be [rows, capacity]");
        head_stride = heads.size(1);
        if (head_len == -1) head_len = head_stride;
        TORCH_CHECK(head_len >= 0 && head_len <= head_stride, "invalid head_len");
        sample_ptr = samples.data_ptr<int32_t>();
        head_ptr = heads.data_ptr<int32_t>();
    } else {
        TORCH_CHECK(head_len == -1 || head_len == 0, "head_len requires indices");
        head_len = 0;
    }
    const float* log_gamma_ptr = nullptr;
    int log_gamma_stride = 0;
    if (log_gamma.has_value()) {
        const auto& lg = log_gamma.value();
        check_cuda_tensor(lg, "log_gamma");
        TORCH_CHECK(lg.scalar_type() == torch::kFloat32, "log_gamma must be fp32");
        TORCH_CHECK(lg.device() == queries.device(), "log_gamma must be on query device");
        if (lg.dim() == 1) {
            TORCH_CHECK(lg.size(0) == rows, "log_gamma 1D must be [rows]");
            log_gamma_stride = 0;
        } else if (lg.dim() == 2) {
            TORCH_CHECK(lg.size(0) == rows && lg.size(1) == group, "log_gamma 2D must be [rows, group]");
            log_gamma_stride = static_cast<int>(group);
        } else {
            TORCH_CHECK(false, "log_gamma must be [rows] or [rows, group]");
        }
        log_gamma_ptr = lg.data_ptr<float>();
    }
    float* exact_logits_ptr = nullptr;
    if (out_exact_logits.has_value()) {
        const auto& el = out_exact_logits.value();
        check_cuda_tensor(el, "out_exact_logits");
        TORCH_CHECK(el.scalar_type() == torch::kFloat32, "out_exact_logits must be fp32");
        TORCH_CHECK(el.device() == queries.device(), "out_exact_logits must be on query device");
        TORCH_CHECK(el.dim() == 3 && el.size(0) == rows && el.size(1) == group && el.size(2) == m,
                    "out_exact_logits must be [rows, group, m]");
        exact_logits_ptr = el.data_ptr<float>();
    }
    float* tail_mass_ptr = nullptr;
    if (out_tail_mass.has_value()) {
        const auto& tm = out_tail_mass.value();
        check_cuda_tensor(tm, "out_tail_mass");
        TORCH_CHECK(tm.scalar_type() == torch::kFloat32, "out_tail_mass must be fp32");
        TORCH_CHECK(tm.device() == queries.device(), "out_tail_mass must be on query device");
        TORCH_CHECK(tm.dim() == 2 && tm.size(0) == rows && tm.size(1) == group,
                    "out_tail_mass must be [rows, group]");
        tail_mass_ptr = tm.data_ptr<float>();
    }
    if (rows == 0 || m == 0) {
        return;
    }
    size_t smem = static_cast<size_t>((dim + m + 3) & ~int64_t(3)) * sizeof(float);
    constexpr int threads = 256;
    constexpr size_t shared_limit = 48 * 1024 - 512;  // Includes static reduction storage/alignment.
    constexpr size_t vector_scratch = (threads / 32) * 128 * sizeof(float);
    const bool vectorized = dim == 128 && smem + vector_scratch <= shared_limit
        && reinterpret_cast<uintptr_t>(tail_keys.data_ptr()) % alignof(uint2) == 0
        && reinterpret_cast<uintptr_t>(tail_values.data_ptr()) % alignof(uint2) == 0;
    const size_t value_scratch = vectorized ? vector_scratch : 0;
    TORCH_CHECK(smem <= shared_limit, "sampled tail m too large for shared memory");
    // Exact head-set membership table. Small head sets keep the <=50% load table in the default
    // 48 KB; larger ones (k > 4096, e.g. >=6% at 96K) use the opt-in shared-memory carve-out and
    // up to 75% load instead of degrading to the O(m * head_len) global-memory scan below.
    const auto kernel = cometkv::sampled_tail_attention_merge_kernel<threads>;
    const size_t optin_limit = tail_merge_dynamic_smem_limit(kernel, queries.get_device());
    int hash_capacity = 0;
    if (head_len > 0) {
        hash_capacity = 32;
        while (hash_capacity < 2 * head_len) hash_capacity *= 2;
        const auto fits = [&](size_t limit) { return smem + hash_capacity * sizeof(int32_t) <= limit; };
        if (!fits(shared_limit)) {
            while (!fits(optin_limit) && 4 * head_len <= 3 * (hash_capacity / 2)) hash_capacity /= 2;
            if (!fits(optin_limit)) hash_capacity = 0;
        }
    }
    smem += std::max(hash_capacity * sizeof(int32_t), value_scratch);
    if (smem > shared_limit) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
    }
    dim3 grid(rows, group);
    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<grid, threads, smem, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(queries.data_ptr()),
        reinterpret_cast<const nv_bfloat16*>(tail_keys.data_ptr()),
        reinterpret_cast<const nv_bfloat16*>(tail_values.data_ptr()),
        corr.data_ptr<float>(),
        sample_ptr, head_ptr, static_cast<int>(head_len), static_cast<int>(head_stride),
        hash_capacity, vectorized,
        reinterpret_cast<nv_bfloat16*>(out_main.data_ptr()),
        lse_main.data_ptr<float>(),
        static_cast<float>(scale),
        static_cast<float>(clip),
        static_cast<int>(group),
        static_cast<int>(m),
        static_cast<int>(dim),
        log_gamma_ptr,
        log_gamma_stride,
        exact_logits_ptr,
        tail_mass_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void uva_gather_kv_rows(
    torch::Tensor indices,   // [rows, m_cap] int32 (device)
    torch::Tensor cpu_kv,    // [rows, tokens, 2, dim] bf16 pinned host
    torch::Tensor out_k,     // [rows, m_cap, dim] bf16 (device)
    torch::Tensor out_v,     // [rows, m_cap, dim] bf16 (device)
    int64_t m) {
    check_int32_tensor(indices, "indices");
    check_cuda_tensor(out_k, "out_k");
    check_cuda_tensor(out_v, "out_v");
    TORCH_CHECK(cpu_kv.is_pinned() || cpu_kv.is_cuda(), "cpu_kv must be pinned host or device memory");
    TORCH_CHECK(cpu_kv.scalar_type() == torch::kBFloat16, "cpu_kv must be bf16");
    TORCH_CHECK(out_k.scalar_type() == torch::kBFloat16 && out_v.scalar_type() == torch::kBFloat16,
                "out_k/out_v must be bf16");
    TORCH_CHECK(cpu_kv.dim() == 4 && cpu_kv.size(2) == 2, "cpu_kv must be [rows, tokens, 2, dim]");
    TORCH_CHECK(indices.dim() == 2 && out_k.dim() == 3 && out_v.dim() == 3, "shape ranks mismatch");
    TORCH_CHECK(indices.is_contiguous() && out_k.is_contiguous() && out_v.is_contiguous()
                && cpu_kv.is_contiguous(), "all tensors must be contiguous");
    const int64_t rows = indices.size(0);
    const int64_t dim = cpu_kv.size(3);
    TORCH_CHECK(cpu_kv.size(0) == rows && out_k.size(0) == rows && out_v.size(0) == rows, "rows mismatch");
    TORCH_CHECK(out_k.size(2) == dim && out_v.size(2) == dim, "dim mismatch");
    TORCH_CHECK(m >= 0 && m <= indices.size(1) && m <= out_k.size(1) && m <= out_v.size(1),
                "m exceeds buffer capacity");
    TORCH_CHECK((2 * dim * static_cast<int64_t>(sizeof(nv_bfloat16))) % sizeof(uint4) == 0,
                "2*dim*2B must be divisible by 16 for vectorized UVA reads");
    if (rows == 0 || m == 0) {
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    dim3 grid((m + kWarpsPerBlock - 1) / kWarpsPerBlock, rows);
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::uva_gather_kv_rows_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        indices.data_ptr<int32_t>(),
        reinterpret_cast<const nv_bfloat16*>(cpu_kv.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(out_k.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(out_v.data_ptr()),
        static_cast<int>(m),
        cpu_kv.size(1),
        static_cast<int>(dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void uva_gather_kv_rows_window(
    torch::Tensor indices,   // [rows, m_cap] int32 (device)
    torch::Tensor kv_ptrs,   // [n_layers] int64 (device): pinned-store data ptrs, 0 = skip
    torch::Tensor out_k,     // [n_layers, rows, m_cap, dim] bf16 (device)
    torch::Tensor out_v,
    int64_t m,
    int64_t total_tokens) {
    check_int32_tensor(indices, "indices");
    check_cuda_tensor(kv_ptrs, "kv_ptrs");
    check_cuda_tensor(out_k, "out_k");
    check_cuda_tensor(out_v, "out_v");
    TORCH_CHECK(kv_ptrs.scalar_type() == torch::kInt64, "kv_ptrs must be int64");
    TORCH_CHECK(out_k.scalar_type() == torch::kBFloat16 && out_v.scalar_type() == torch::kBFloat16,
                "out_k/out_v must be bf16");
    TORCH_CHECK(indices.dim() == 2 && out_k.dim() == 4 && out_v.dim() == 4 && kv_ptrs.dim() == 1,
                "shape ranks mismatch");
    TORCH_CHECK(indices.is_contiguous() && out_k.is_contiguous() && out_v.is_contiguous()
                && kv_ptrs.is_contiguous(), "all tensors must be contiguous");
    const int64_t n_layers = out_k.size(0);
    const int64_t rows = indices.size(0);
    const int64_t dim = out_k.size(3);
    TORCH_CHECK(kv_ptrs.size(0) == n_layers && out_v.sizes() == out_k.sizes(), "window shape mismatch");
    TORCH_CHECK(out_k.size(1) == rows, "rows mismatch");
    TORCH_CHECK(m >= 0 && m <= indices.size(1) && m <= out_k.size(2), "m exceeds buffer capacity");
    TORCH_CHECK((2 * dim * static_cast<int64_t>(sizeof(nv_bfloat16))) % sizeof(uint4) == 0,
                "2*dim*2B must be divisible by 16 for vectorized UVA reads");
    if (rows == 0 || m == 0 || n_layers == 0) {
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    dim3 grid((m + kWarpsPerBlock - 1) / kWarpsPerBlock, rows, n_layers);
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::uva_gather_kv_rows_window_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        indices.data_ptr<int32_t>(),
        kv_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<nv_bfloat16*>(out_k.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(out_v.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(m),
        total_tokens,
        static_cast<int>(dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void uva_gather_kv_rows_window_persist(
    torch::Tensor indices,   // [rows, m_cap] int32 (device)
    torch::Tensor kv_ptrs,   // [n_layers] int64 (device)
    torch::Tensor out_k,     // [n_layers, rows, m_cap, dim] bf16 (device)
    torch::Tensor out_v,
    int64_t m,
    int64_t total_tokens,
    int64_t n_blocks,
    c10::optional<torch::Tensor> src_slot) {
    check_int32_tensor(indices, "indices");
    check_cuda_tensor(kv_ptrs, "kv_ptrs");
    check_cuda_tensor(out_k, "out_k");
    check_cuda_tensor(out_v, "out_v");
    TORCH_CHECK(kv_ptrs.scalar_type() == torch::kInt64, "kv_ptrs must be int64");
    TORCH_CHECK(out_k.scalar_type() == torch::kBFloat16 && out_v.scalar_type() == torch::kBFloat16,
                "out_k/out_v must be bf16");
    TORCH_CHECK(indices.dim() == 2 && out_k.dim() == 4 && out_v.dim() == 4 && kv_ptrs.dim() == 1,
                "shape ranks mismatch");
    TORCH_CHECK(indices.is_contiguous() && out_k.is_contiguous() && out_v.is_contiguous()
                && kv_ptrs.is_contiguous(), "all tensors must be contiguous");
    const int64_t n_layers = out_k.size(0);
    const int64_t rows = indices.size(0);
    const int64_t dim = out_k.size(3);
    TORCH_CHECK(kv_ptrs.size(0) == n_layers && out_v.sizes() == out_k.sizes(), "window shape mismatch");
    TORCH_CHECK(out_k.size(1) == rows, "rows mismatch");
    // Items are addressed as (layer * rows + row) * m + j, so the output's m stride must equal m.
    TORCH_CHECK(m >= 0 && m == indices.size(1) && m == out_k.size(2),
                "persist gather requires m == indices/out_k capacity");
    TORCH_CHECK(dim == 128, "persist gather assumes head_dim 128 (one uint4 per lane per token)");
    TORCH_CHECK(n_blocks > 0, "n_blocks must be positive");
    if (rows == 0 || m == 0 || n_layers == 0) {
        return;
    }
    const int32_t* slot_ptr = nullptr;
    if (src_slot.has_value()) {
        check_int32_tensor(*src_slot, "src_slot");
        TORCH_CHECK(src_slot->is_contiguous() && src_slot->sizes() == indices.sizes(), "src_slot must match indices");
        slot_ptr = src_slot->data_ptr<int32_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    // Pass 0 fetches each distinct token once over PCIe; pass 1 (dedup only) fills duplicate
    // slots from their leader on the GPU. Same stream, so pass 1 sees pass 0's writes.
    for (int mode = 0; mode < (slot_ptr ? 2 : 1); ++mode) {
    cometkv::uva_gather_kv_rows_window_persist_kernel<4><<<static_cast<int>(n_blocks), 256, 0, stream>>>(
        indices.data_ptr<int32_t>(),
        kv_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<nv_bfloat16*>(out_k.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(out_v.data_ptr()),
        slot_ptr,
        mode,
        static_cast<int>(n_layers),
        static_cast<int>(rows),
        static_cast<int>(m),
        total_tokens,
        static_cast<int>(dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void exact_topk_indices_into(
    torch::Tensor scores, torch::Tensor indices, torch::Tensor histogram,
    torch::Tensor candidates, torch::Tensor state, int64_t k, int64_t start, int64_t end) {
    check_cuda_tensor(scores, "scores");
    const c10::cuda::CUDAGuard guard(scores.device());
    TORCH_CHECK(scores.dim() == 2 && scores.scalar_type() == torch::kFloat32,
                "scores must be fp32 [rows, tokens]");
    const int64_t rows = scores.size(0), tokens = scores.size(1);
    for (const auto& item : std::vector<std::pair<torch::Tensor, const char*>>{
             {indices, "indices"}, {histogram, "histogram"},
             {candidates, "candidates"}, {state, "state"}}) {
        check_int32_tensor(item.first, item.second);
        TORCH_CHECK(item.first.device() == scores.device(), item.second, " must be on the score device");
    }
    TORCH_CHECK(start >= 0 && start <= end && end <= tokens, "invalid candidate range");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows, "indices must be [rows, capacity]");
    TORCH_CHECK(k >= 0 && k <= end - start && k <= indices.size(1) && k <= cometkv::kSelectMaxK, "invalid k (max 10240)");
    const int64_t chunks = (end - start + cometkv::kSelectChunk - 1) / cometkv::kSelectChunk;
    TORCH_CHECK(histogram.dim() == 3 && histogram.size(0) == rows && histogram.size(1) >= chunks
                && histogram.size(2) == cometkv::kSelectBinsStride,
                "histogram must be [rows, chunk_capacity, 288]");
    TORCH_CHECK(candidates.sizes() == scores.sizes(), "candidates must match scores shape");
    TORCH_CHECK(state.sizes().vec() == std::vector<int64_t>({rows, cometkv::kSelectStateSize}),
                "state must be [rows, 7]");
    if (!rows || !k) return;
    const float* input = scores.data_ptr<float>();
    int* output = indices.data_ptr<int32_t>();
    int* hist = histogram.data_ptr<int32_t>();
    int* work = candidates.data_ptr<int32_t>();
    int* params = state.data_ptr<int32_t>();
    const int stride = indices.size(1), hist_stride = histogram.size(1);
    const dim3 grid(rows, chunks);
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::topk_histogram_kernel<0><<<grid, 256, 0, stream>>>(input, hist, params, tokens, start, end, hist_stride);
    cometkv::topk_choose_prefix_kernel<0><<<rows, 256, 0, stream>>>(hist, params, chunks, hist_stride, k);
    cometkv::topk_histogram_kernel<1><<<grid, 256, 0, stream>>>(input, hist, params, tokens, start, end, hist_stride);
    cometkv::topk_choose_prefix_kernel<1><<<rows, 256, 0, stream>>>(hist, params, chunks, hist_stride, k);
    cometkv::topk_compact_kernel<<<grid, 256, 0, stream>>>(input, output, work, params, tokens, stride, start, end);
    #define COMETKV_REFINE(ITEMS) \
        cometkv::topk_refine_kernel<ITEMS><<<rows, 256, 0, stream>>>(input, output, work, params, tokens, stride, k, start)
    if (k <= 256) { COMETKV_REFINE(1); }
    else if (k <= 512) { COMETKV_REFINE(2); }
    else if (k <= 1024) { COMETKV_REFINE(4); }
    else if (k <= 2048) { COMETKV_REFINE(8); }
    else if (k <= 4096) { COMETKV_REFINE(16); }
    else if (k <= 6144) { COMETKV_REFINE(24); }
    else if (k <= 8192) { COMETKV_REFINE(32); }
    else { COMETKV_REFINE(40); }
    #undef COMETKV_REFINE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ---------------------------------------------------------------------------
// Module B: Tensor Core 1-bit -> BF16 raw dot product & fused signature scorer
// ---------------------------------------------------------------------------
void tc_bf16_raw_dot_into(
    torch::Tensor q_bf16,      // [rows, G, K_DIM] bf16
    torch::Tensor sign_bits,   // [rows, L, K_DIM/32] uint32 or int32
    torch::Tensor out) {       // [rows, G, L] fp32
    check_cuda_tensor(q_bf16, "q_bf16");
    check_cuda_tensor(sign_bits, "sign_bits");
    check_cuda_tensor(out, "out");
    const c10::cuda::CUDAGuard guard(q_bf16.device());
    TORCH_CHECK(q_bf16.scalar_type() == torch::kBFloat16, "q_bf16 must be bf16");
    TORCH_CHECK(sign_bits.scalar_type() == torch::kUInt32 || sign_bits.scalar_type() == torch::kInt32,
                "sign_bits must be uint32 or int32");
    TORCH_CHECK(out.scalar_type() == torch::kFloat32, "out must be fp32");
    TORCH_CHECK(q_bf16.dim() == 3 && sign_bits.dim() == 3 && out.dim() == 3, "tensors must be 3D");
    const int64_t rows = q_bf16.size(0);
    const int64_t G = q_bf16.size(1);
    const int64_t K_DIM = q_bf16.size(2);
    const int64_t L = sign_bits.size(1);
    TORCH_CHECK(K_DIM == 128 || K_DIM == 256, "K_DIM must be 128 or 256");
    TORCH_CHECK(sign_bits.size(0) == rows && sign_bits.size(2) == K_DIM / 32, "sign_bits shape mismatch");
    TORCH_CHECK(out.size(0) == rows && out.size(1) == G && out.size(2) == L, "out shape mismatch");
    if (rows == 0 || G == 0 || L == 0) return;

    constexpr int kWarps = 8;
    constexpr int kTilesPerWarp = 8;
    constexpr int kTokensPerBlock = kWarps * kTilesPerWarp * 16;
    const int tile_blocks = static_cast<int>((L + kTokensPerBlock - 1) / kTokensPerBlock);
    const int n_tiles = static_cast<int>((G + 7) / 8);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(tile_blocks), static_cast<unsigned>(n_tiles));
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* q_ptr = reinterpret_cast<const nv_bfloat16*>(q_bf16.data_ptr());
    const auto* k_ptr = reinterpret_cast<const uint32_t*>(sign_bits.data_ptr());
    float* o_ptr = out.data_ptr<float>();

    if (K_DIM == 128) {
        cometkv::tc_bf16_raw_dot_kernel<128, kWarps, kTilesPerWarp><<<grid, kWarps * 32, 0, stream>>>(
            q_ptr, k_ptr, o_ptr, static_cast<int>(rows), static_cast<int>(G), static_cast<int>(L));
    } else {
        cometkv::tc_bf16_raw_dot_kernel<256, kWarps, kTilesPerWarp><<<grid, kWarps * 32, 0, stream>>>(
            q_ptr, k_ptr, o_ptr, static_cast<int>(rows), static_cast<int>(G), static_cast<int>(L));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void tc_bf16_signature_score_into(
    torch::Tensor q_bf16,                            // [rows, G, K_DIM] bf16
    torch::Tensor sign_bits,                         // [rows, tokens, K_DIM/32] uint32/int32
    torch::Tensor meta,                              // [rows, tokens, 2] uint8
    torch::Tensor r_lo,                              // [rows, blocks] fp32
    torch::Tensor r_step,                            // [rows, blocks] fp32
    torch::Tensor b_lo,                              // [rows, blocks] fp32
    torch::Tensor b_step,                            // [rows, blocks] fp32
    torch::Tensor block_offset,                      // [rows, G, blocks] fp32
    torch::Tensor scores,                            // [rows, tokens] fp32
    c10::optional<torch::Tensor> head_logits,        // [rows, G, tokens] fp32
    c10::optional<torch::Tensor> pool_sum_l,         // [rows] fp32 (legacy atomic fallback)
    c10::optional<torch::Tensor> pool_sum_l2,        // [rows] fp32
    c10::optional<torch::Tensor> pool_max_ord,       // [rows] int32
    c10::optional<torch::Tensor> pool_count,         // [rows] int32
    c10::optional<torch::Tensor> pool_stats,         // [rows, 4] fp32
    c10::optional<torch::Tensor> prefilter_thresh,   // [rows] fp32
    c10::optional<torch::Tensor> prefilter_ids,      // [rows, pf_cap] int32
    c10::optional<torch::Tensor> prefilter_count,    // [rows] int32
    int64_t start_tok,
    int64_t end_tok,
    int64_t prompt_length,
    int64_t block_size,
    int64_t overlap,
    double rsqrt_dim,
    int64_t agg_mode,
    c10::optional<torch::Tensor> block_stats_buf = c10::nullopt, // [rows, max_tb, 5] fp32
    c10::optional<torch::Tensor> out_z_all = c10::nullopt,       // [rows] fp32
    c10::optional<torch::Tensor> out_sigma2 = c10::nullopt,      // [rows] fp32
    c10::optional<torch::Tensor> out_l_max = c10::nullopt) {     // [rows] fp32
    check_cuda_tensor(q_bf16, "q_bf16");
    check_cuda_tensor(sign_bits, "sign_bits");
    check_cuda_tensor(meta, "meta");
    check_cuda_tensor(r_lo, "r_lo");
    check_cuda_tensor(r_step, "r_step");
    check_cuda_tensor(b_lo, "b_lo");
    check_cuda_tensor(b_step, "b_step");
    check_cuda_tensor(block_offset, "block_offset");
    check_cuda_tensor(scores, "scores");
    const c10::cuda::CUDAGuard guard(sign_bits.device());

    TORCH_CHECK(q_bf16.scalar_type() == torch::kBFloat16, "q_bf16 must be bf16");
    TORCH_CHECK(sign_bits.scalar_type() == torch::kUInt32 || sign_bits.scalar_type() == torch::kInt32,
                "sign_bits must be uint32 or int32");
    TORCH_CHECK(meta.scalar_type() == torch::kUInt8, "meta must be uint8");
    TORCH_CHECK(scores.scalar_type() == torch::kFloat32, "scores must be fp32");
    TORCH_CHECK(agg_mode >= 0 && agg_mode <= 2, "agg_mode must be 0 (group_mean), 1 (per_head_max), 2 (per_head_lse)");

    const int64_t rows = q_bf16.size(0);
    const int64_t G = q_bf16.size(1);
    const int64_t K_DIM = q_bf16.size(2);
    const int64_t tokens = sign_bits.size(1);
    const int64_t blocks = r_lo.size(1);
    TORCH_CHECK(K_DIM == 128 || K_DIM == 256, "K_DIM must be 128 or 256");
    TORCH_CHECK(sign_bits.size(0) == rows && sign_bits.size(2) == K_DIM / 32, "sign_bits shape mismatch");
    TORCH_CHECK(meta.dim() == 3 && meta.size(0) == rows && meta.size(1) == tokens && meta.size(2) == 2,
                "meta must be [rows, tokens, 2]");
    TORCH_CHECK(block_offset.sizes().vec() == std::vector<int64_t>({rows, G, blocks}), "block_offset shape mismatch");
    TORCH_CHECK(scores.sizes().vec() == std::vector<int64_t>({rows, tokens}), "scores shape mismatch");
    TORCH_CHECK(start_tok >= 0 && start_tok <= end_tok && end_tok <= tokens, "invalid [start_tok, end_tok)");
    if (rows == 0 || end_tok <= start_tok) return;

    const int tile_blocks = static_cast<int>(
        ((end_tok - start_tok) + cometkv::kTcScoreTokensPerBlock - 1) / cometkv::kTcScoreTokensPerBlock);

    float* hl_ptr = nullptr;
    const bool write_hl = head_logits.has_value();
    if (write_hl) {
        check_cuda_tensor(*head_logits, "head_logits");
        TORCH_CHECK(head_logits->scalar_type() == torch::kFloat32, "head_logits must be fp32");
        TORCH_CHECK(head_logits->sizes().vec() == std::vector<int64_t>({rows, G, tokens}), "head_logits shape mismatch");
        hl_ptr = head_logits->data_ptr<float>();
    }

    float* bs_ptr = nullptr;
    float* z_all_ptr = nullptr;
    float* sigma2_ptr = nullptr;
    float* l_max_ptr = nullptr;
    float* stats_ptr = nullptr;
    if (block_stats_buf.has_value() && pool_stats.has_value()) {
        check_cuda_tensor(*block_stats_buf, "block_stats_buf");
        check_cuda_tensor(*pool_stats, "pool_stats");
        TORCH_CHECK(block_stats_buf->numel() >= rows * tile_blocks * 5, "block_stats_buf too small");
        bs_ptr = block_stats_buf->data_ptr<float>();
        stats_ptr = pool_stats->data_ptr<float>();
        if (out_z_all.has_value()) {
            check_cuda_tensor(*out_z_all, "out_z_all");
            z_all_ptr = out_z_all->data_ptr<float>();
        }
        if (out_sigma2.has_value()) {
            check_cuda_tensor(*out_sigma2, "out_sigma2");
            sigma2_ptr = out_sigma2->data_ptr<float>();
        }
        if (out_l_max.has_value()) {
            check_cuda_tensor(*out_l_max, "out_l_max");
            l_max_ptr = out_l_max->data_ptr<float>();
        }
    }

    float* sum_l_ptr = nullptr;
    float* sum_l2_ptr = nullptr;
    int* max_ord_ptr = nullptr;
    int* count_ptr = nullptr;
    if (bs_ptr == nullptr && pool_sum_l.has_value()) {
        TORCH_CHECK(pool_sum_l2.has_value() && pool_max_ord.has_value() && pool_count.has_value() && pool_stats.has_value(),
                    "all pool stats buffers must be provided together");
        TORCH_CHECK(pool_sum_l->scalar_type() == torch::kFloat32 && pool_sum_l2->scalar_type() == torch::kFloat32,
                    "pool_sum_l/pool_sum_l2 must be fp32");
        sum_l_ptr = pool_sum_l->data_ptr<float>();
        sum_l2_ptr = pool_sum_l2->data_ptr<float>();
        max_ord_ptr = pool_max_ord->data_ptr<int32_t>();
        count_ptr = pool_count->data_ptr<int32_t>();
        stats_ptr = pool_stats->data_ptr<float>();
    }

    const float* pf_thr_ptr = nullptr;
    int32_t* pf_ids_ptr = nullptr;
    int32_t* pf_cnt_ptr = nullptr;
    int pf_cap = 0;
    const bool use_pf = prefilter_ids.has_value() && prefilter_count.has_value();
    if (use_pf) {
        check_int32_tensor(*prefilter_ids, "prefilter_ids");
        check_int32_tensor(*prefilter_count, "prefilter_count");
        TORCH_CHECK(prefilter_ids->dim() == 2 && prefilter_ids->size(0) == rows, "prefilter_ids must be [rows, pf_cap]");
        pf_cap = static_cast<int>(prefilter_ids->size(1));
        pf_ids_ptr = prefilter_ids->data_ptr<int32_t>();
        pf_cnt_ptr = prefilter_count->data_ptr<int32_t>();
        if (prefilter_thresh.has_value()) {
            check_cuda_tensor(*prefilter_thresh, "prefilter_thresh");
            pf_thr_ptr = prefilter_thresh->data_ptr<float>();
        }
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    if (sum_l_ptr != nullptr || pf_cnt_ptr != nullptr) {
        const int rblocks = static_cast<int>((rows + 63) / 64);
        cometkv::reset_tc_score_state_kernel<<<rblocks, 64, 0, stream>>>(
            sum_l_ptr, sum_l2_ptr, max_ord_ptr, count_ptr, pf_cnt_ptr, static_cast<int>(rows));
    }

    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(tile_blocks));

    const auto* q_ptr = reinterpret_cast<const nv_bfloat16*>(q_bf16.data_ptr());
    const auto* sb_ptr = reinterpret_cast<const uint32_t*>(sign_bits.data_ptr());
    const auto* m_ptr = meta.data_ptr<uint8_t>();
    const bool single_block = (end_tok <= prompt_length);

    #define COMETKV_TC_ARGS \
        q_ptr, sb_ptr, m_ptr, \
        r_lo.data_ptr<float>(), r_step.data_ptr<float>(), \
        b_lo.data_ptr<float>(), b_step.data_ptr<float>(), \
        block_offset.data_ptr<float>(), scores.data_ptr<float>(), hl_ptr, \
        bs_ptr, sum_l_ptr, sum_l2_ptr, max_ord_ptr, count_ptr, \
        pf_thr_ptr, pf_ids_ptr, pf_cnt_ptr, pf_cap, \
        static_cast<int>(rows), static_cast<int>(tokens), static_cast<int>(G), \
        static_cast<int>(blocks), tile_blocks, static_cast<int>(start_tok), static_cast<int>(end_tok), \
        static_cast<int>(prompt_length), static_cast<int>(block_size), \
        static_cast<int>(overlap), static_cast<float>(rsqrt_dim)

    #define COMETKV_TC_LAUNCH(KD, AM, WHL, UPF) \
        do { \
            if (G <= 8) { \
                if (single_block) { \
                    cometkv::tc_bf16_signature_score_g8_kernel<KD, AM, WHL, UPF, true> \
                        <<<grid, cometkv::kTcScoreWarps * 32, 0, stream>>>(COMETKV_TC_ARGS); \
                } else { \
                    cometkv::tc_bf16_signature_score_g8_kernel<KD, AM, WHL, UPF, false> \
                        <<<grid, cometkv::kTcScoreWarps * 32, 0, stream>>>(COMETKV_TC_ARGS); \
                } \
            } else { \
                cometkv::tc_bf16_signature_score_generic_kernel<KD, AM, WHL, UPF> \
                    <<<grid, cometkv::kTcScoreWarps * 32, 0, stream>>>(COMETKV_TC_ARGS); \
            } \
        } while (0)

    #define COMETKV_TC_DISPATCH_PF(KD, AM, WHL) \
        do { if (use_pf) { COMETKV_TC_LAUNCH(KD, AM, WHL, true); } \
             else        { COMETKV_TC_LAUNCH(KD, AM, WHL, false); } } while (0)

    #define COMETKV_TC_DISPATCH_HL(KD, AM) \
        do { if (write_hl) { COMETKV_TC_DISPATCH_PF(KD, AM, true); } \
             else          { COMETKV_TC_DISPATCH_PF(KD, AM, false); } } while (0)

    #define COMETKV_TC_DISPATCH_AGG(KD) \
        do { if (agg_mode == 0)      { COMETKV_TC_DISPATCH_HL(KD, 0); } \
             else if (agg_mode == 1) { COMETKV_TC_DISPATCH_HL(KD, 1); } \
             else                    { COMETKV_TC_DISPATCH_HL(KD, 2); } } while (0)

    if (K_DIM == 128) {
        COMETKV_TC_DISPATCH_AGG(128);
    } else {
        COMETKV_TC_DISPATCH_AGG(256);
    }
    #undef COMETKV_TC_DISPATCH_AGG
    #undef COMETKV_TC_DISPATCH_HL
    #undef COMETKV_TC_DISPATCH_PF
    #undef COMETKV_TC_LAUNCH
    #undef COMETKV_TC_ARGS

    if (bs_ptr != nullptr && stats_ptr != nullptr) {
        cometkv::finalize_tc_block_stats_kernel<<<static_cast<unsigned>(rows), 128, 0, stream>>>(
            bs_ptr, stats_ptr, z_all_ptr, sigma2_ptr, l_max_ptr, tile_blocks);
    } else if (stats_ptr != nullptr) {
        const int rblocks = static_cast<int>((rows + 63) / 64);
        cometkv::finalize_tc_pool_stats_kernel<<<rblocks, 64, 0, stream>>>(
            sum_l_ptr, sum_l2_ptr, max_ord_ptr, count_ptr, stats_ptr, static_cast<int>(rows));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void exact_topk_prefilter_into(
    torch::Tensor scores,
    torch::Tensor indices,
    torch::Tensor histogram,
    torch::Tensor candidates,
    torch::Tensor state,
    torch::Tensor prefilter_ids,
    torch::Tensor prefilter_count,
    c10::optional<torch::Tensor> pool_stats,
    c10::optional<torch::Tensor> prefilter_thresh,
    int64_t k,
    int64_t start,
    int64_t end,
    double margin_sigma,
    c10::optional<torch::Tensor> k_per_row = c10::nullopt) {
    check_cuda_tensor(scores, "scores");
    const c10::cuda::CUDAGuard guard(scores.device());
    TORCH_CHECK(scores.dim() == 2 && scores.scalar_type() == torch::kFloat32, "scores must be fp32 [rows, tokens]");
    const int64_t rows = scores.size(0), tokens = scores.size(1);
    for (const auto& item : std::vector<std::pair<torch::Tensor, const char*>>{
             {indices, "indices"}, {histogram, "histogram"},
             {candidates, "candidates"}, {state, "state"},
             {prefilter_ids, "prefilter_ids"}, {prefilter_count, "prefilter_count"}}) {
        check_int32_tensor(item.first, item.second);
        TORCH_CHECK(item.first.device() == scores.device(), item.second, " must be on score device");
    }
    TORCH_CHECK(start >= 0 && start <= end && end <= tokens, "invalid candidate range");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows, "indices must be [rows, capacity]");
    TORCH_CHECK(k >= 0 && k <= end - start && k <= indices.size(1) && k <= cometkv::kSelectMaxK, "invalid k");
    const int64_t pf_cap = prefilter_ids.size(1);
    TORCH_CHECK(prefilter_ids.dim() == 2 && prefilter_ids.size(0) == rows, "prefilter_ids shape mismatch");
    TORCH_CHECK(prefilter_count.dim() == 1 && prefilter_count.size(0) == rows, "prefilter_count shape mismatch");
    const int32_t* k_row_ptr = nullptr;
    if (k_per_row.has_value()) {
        check_int32_tensor(*k_per_row, "k_per_row");
        TORCH_CHECK(k_per_row->size(0) == rows, "k_per_row must be [rows]");
        k_row_ptr = k_per_row->data_ptr<int32_t>();
    }
    if (!rows || !k) return;

    const int64_t full_chunks = (end - start + cometkv::kSelectChunk - 1) / cometkv::kSelectChunk;
    const int64_t pf_chunks = (pf_cap + cometkv::kSelectChunk - 1) / cometkv::kSelectChunk;
    const int64_t launch_chunks = std::max<int64_t>(1, std::min<int64_t>(full_chunks, std::min<int64_t>(histogram.size(1), std::max<int64_t>(pf_chunks, 16))));
    const int hist_stride = static_cast<int>(histogram.size(1));
    const int stride = static_cast<int>(indices.size(1));

    const float* stats_ptr = pool_stats.has_value() ? pool_stats->data_ptr<float>() : nullptr;
    float* thresh_ptr = prefilter_thresh.has_value() ? prefilter_thresh->data_ptr<float>() : nullptr;

    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(launch_chunks));
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* input = scores.data_ptr<float>();
    int* output = indices.data_ptr<int32_t>();
    int* hist = histogram.data_ptr<int32_t>();
    int* work = candidates.data_ptr<int32_t>();
    int* params = state.data_ptr<int32_t>();
    const int32_t* pf_ids = prefilter_ids.data_ptr<int32_t>();
    const int32_t* pf_cnt = prefilter_count.data_ptr<int32_t>();

    cometkv::topk_pf_histogram_kernel<0><<<grid, 256, 0, stream>>>(
        input, hist, params, pf_ids, pf_cnt, static_cast<int>(pf_cap), k_row_ptr,
        static_cast<int>(tokens), static_cast<int>(start), static_cast<int>(end),
        static_cast<int>(k), hist_stride);
    cometkv::topk_pf_choose_prefix_kernel<0><<<rows, 256, 0, stream>>>(
        hist, params, k_row_ptr, static_cast<int>(launch_chunks), hist_stride, static_cast<int>(k));
    cometkv::topk_pf_histogram_kernel<1><<<grid, 256, 0, stream>>>(
        input, hist, params, pf_ids, pf_cnt, static_cast<int>(pf_cap), k_row_ptr,
        static_cast<int>(tokens), static_cast<int>(start), static_cast<int>(end),
        static_cast<int>(k), hist_stride);
    cometkv::topk_pf_choose_prefix_kernel<1><<<rows, 256, 0, stream>>>(
        hist, params, k_row_ptr, static_cast<int>(launch_chunks), hist_stride, static_cast<int>(k));
    cometkv::topk_pf_compact_kernel<<<grid, 256, 0, stream>>>(
        input, output, work, params, pf_ids, pf_cnt, static_cast<int>(pf_cap), k_row_ptr,
        static_cast<int>(tokens), stride, static_cast<int>(start), static_cast<int>(end),
        static_cast<int>(k));

    #define COMETKV_PF_REFINE(ITEMS) \
        cometkv::topk_pf_refine_kernel<ITEMS><<<rows, 256, 0, stream>>>( \
            input, output, work, params, pf_ids, pf_cnt, static_cast<int>(pf_cap), k_row_ptr, \
            stats_ptr, thresh_ptr, static_cast<float>(margin_sigma), \
            static_cast<int>(tokens), stride, static_cast<int>(k), static_cast<int>(start))
    if (k <= 256) { COMETKV_PF_REFINE(1); }
    else if (k <= 512) { COMETKV_PF_REFINE(2); }
    else if (k <= 1024) { COMETKV_PF_REFINE(4); }
    else if (k <= 2048) { COMETKV_PF_REFINE(8); }
    else if (k <= 4096) { COMETKV_PF_REFINE(16); }
    else if (k <= 6144) { COMETKV_PF_REFINE(24); }
    else if (k <= 8192) { COMETKV_PF_REFINE(32); }
    else { COMETKV_PF_REFINE(40); }
    #undef COMETKV_PF_REFINE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ---------------------------------------------------------------------------
// Module D.1: Systematic PPS Without-Replacement Sampler
// ---------------------------------------------------------------------------
void systematic_pps_sample_into(
    torch::Tensor weights,           // [rows, tokens] fp32 nonnegative
    torch::Tensor m_per_row,         // [rows] int32
    torch::Tensor u_rand,            // [rows] fp32 in [0, 1)
    torch::Tensor out_indices,       // [rows, m_max] int32
    torch::Tensor out_probs,         // [rows, m_max] fp32
    int64_t start,
    int64_t end,
    torch::Tensor chunk_sums,        // [rows, n_chunks_cap] fp64
    torch::Tensor chunk_maxs,        // [rows, n_chunks_cap] fp32
    torch::Tensor chunk_nnz,         // [rows, n_chunks_cap] int32
    torch::Tensor chunk_cdf,         // [rows, n_chunks_cap] fp64
    torch::Tensor state_alpha,       // [rows] fp64
    torch::Tensor state_norm,        // [rows] fp64
    torch::Tensor state_flags,       // [rows] int32
    torch::Tensor state_prev_capped, // [rows] int32
    torch::Tensor row_capped_cnt,    // [rows] int32
    torch::Tensor row_uncapped_sum,  // [rows] fp64
    c10::optional<torch::Tensor> out_corr = c10::nullopt,
    bool skip_chunk_stats = false) {
    check_cuda_tensor(weights, "weights");
    check_int32_tensor(m_per_row, "m_per_row");
    check_cuda_tensor(u_rand, "u_rand");
    check_int32_tensor(out_indices, "out_indices");
    check_cuda_tensor(out_probs, "out_probs");
    const c10::cuda::CUDAGuard guard(weights.device());

    const int64_t rows = weights.size(0);
    const int64_t tokens = weights.size(1);
    const int64_t m_max = out_indices.size(1);
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "weights must be fp32");
    TORCH_CHECK(u_rand.scalar_type() == torch::kFloat32 && u_rand.size(0) == rows, "u_rand must be fp32 [rows]");
    TORCH_CHECK(m_per_row.size(0) == rows, "m_per_row must be [rows]");
    TORCH_CHECK(out_indices.dim() == 2 && out_indices.size(0) == rows, "out_indices must be [rows, m_max]");
    TORCH_CHECK(out_probs.sizes() == out_indices.sizes() && out_probs.scalar_type() == torch::kFloat32,
                "out_probs must match out_indices in fp32");
    TORCH_CHECK(start >= 0 && start <= end && end <= tokens, "invalid [start, end)");
    float* corr_ptr = nullptr;
    if (out_corr.has_value()) {
        check_cuda_tensor(*out_corr, "out_corr");
        TORCH_CHECK(out_corr->sizes() == out_indices.sizes() && out_corr->scalar_type() == torch::kFloat32,
                    "out_corr must match out_indices in fp32");
        corr_ptr = out_corr->data_ptr<float>();
    }
    if (rows == 0 || m_max == 0) return;
    if (end <= start) {
        out_indices.fill_(-1);
        out_probs.zero_();
        if (out_corr.has_value()) out_corr->fill_(-INFINITY);
        return;
    }

    const int64_t n_chunks = (end - start + cometkv::kPpsChunk - 1) / cometkv::kPpsChunk;
    const int64_t chunk_blocks = (n_chunks + cometkv::kPpsWarpsPerBlock - 1) / cometkv::kPpsWarpsPerBlock;
    TORCH_CHECK(chunk_sums.size(0) == rows && chunk_sums.size(1) >= n_chunks, "chunk_sums too small");
    TORCH_CHECK(chunk_cdf.size(0) == rows && chunk_cdf.size(1) >= n_chunks, "chunk_cdf too small");

    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 cgrid(static_cast<unsigned>(rows), static_cast<unsigned>(chunk_blocks));
    const int rblocks = static_cast<int>((rows + 63) / 64);

    if (!skip_chunk_stats) {
        cometkv::pps_chunk_stats_kernel<<<cgrid, cometkv::kPpsThreads, 0, stream>>>(
            weights.data_ptr<float>(),
            chunk_sums.data_ptr<double>(),
            chunk_maxs.data_ptr<float>(),
            chunk_nnz.data_ptr<int32_t>(),
            static_cast<int>(tokens),
            static_cast<int>(start),
            static_cast<int>(end),
            static_cast<int>(n_chunks));
    }

    cometkv::pps_init_and_uncapped_cdf_kernel<<<static_cast<unsigned>(rows), cometkv::kPpsThreads, 0, stream>>>(
        chunk_sums.data_ptr<double>(),
        chunk_maxs.data_ptr<float>(),
        chunk_nnz.data_ptr<int32_t>(),
        m_per_row.data_ptr<int32_t>(),
        chunk_cdf.data_ptr<double>(),
        state_alpha.data_ptr<double>(),
        state_flags.data_ptr<int32_t>(),
        state_prev_capped.data_ptr<int32_t>(),
        row_capped_cnt.data_ptr<int32_t>(),
        row_uncapped_sum.data_ptr<double>(),
        static_cast<int>(n_chunks));

    // Single-launch fused water-filling + capped CDF (instant 1-instruction no-op for uncapped rows!)
    cometkv::pps_waterfill_and_capped_cdf_kernel<<<static_cast<unsigned>(rows), cometkv::kPpsThreads, 0, stream>>>(
        weights.data_ptr<float>(),
        m_per_row.data_ptr<int32_t>(),
        state_alpha.data_ptr<double>(),
        state_flags.data_ptr<int32_t>(),
        state_norm.data_ptr<double>(),
        chunk_sums.data_ptr<double>(),
        chunk_cdf.data_ptr<double>(),
        static_cast<int>(tokens),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(n_chunks));

    const int draw_threads = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(32, ((m_max + 31) / 32) * 32)));
    cometkv::pps_systematic_draw_kernel<<<static_cast<unsigned>(rows), draw_threads, 0, stream>>>(
        weights.data_ptr<float>(),
        chunk_cdf.data_ptr<double>(),
        state_alpha.data_ptr<double>(),
        state_norm.data_ptr<double>(),
        state_flags.data_ptr<int32_t>(),
        m_per_row.data_ptr<int32_t>(),
        u_rand.data_ptr<float>(),
        out_indices.data_ptr<int32_t>(),
        out_probs.data_ptr<float>(),
        corr_ptr,
        static_cast<int>(tokens),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(n_chunks),
        static_cast<int>(m_max));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void build_tempered_proposal_and_chunks_into(
    torch::Tensor logits,                        // [rows, G, tokens] fp32
    torch::Tensor lambda_star,                   // [rows] fp32
    c10::optional<torch::Tensor> head_indices,   // [rows, head_stride] int32
    c10::optional<torch::Tensor> head_flags,     // [rows, tokens] uint8
    torch::Tensor prop_out,                      // [rows, prop_stride] fp32
    torch::Tensor chunk_sums,                    // [rows, n_chunks_cap] fp64
    torch::Tensor chunk_maxs,                    // [rows, n_chunks_cap] fp32
    torch::Tensor chunk_nnz,                     // [rows, n_chunks_cap] int32
    torch::Tensor blk_max,                       // [rows, G, n_blks_cap] fp32
    torch::Tensor blk_z,                         // [rows, G, n_blks_cap] fp32
    torch::Tensor head_max,                      // [rows, G] fp32
    torch::Tensor head_inv_z,                    // [rows, G] fp32
    int64_t head_len,
    int64_t start,
    int64_t end,
    double eps,
    bool exclude_head) {
    check_cuda_tensor(logits, "logits");
    check_cuda_tensor(lambda_star, "lambda_star");
    check_cuda_tensor(prop_out, "prop_out");
    const c10::cuda::CUDAGuard guard(logits.device());
    TORCH_CHECK(logits.dim() == 3 && logits.scalar_type() == torch::kFloat32, "logits must be [rows, G, tokens] fp32");
    const int64_t rows = logits.size(0);
    const int64_t G = logits.size(1);
    const int64_t tokens = logits.size(2);
    const int64_t prop_stride = prop_out.size(1);
    TORCH_CHECK(start >= 0 && start <= end && end <= tokens, "invalid [start, end)");
    if (rows == 0 || end <= start) return;

    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* flags_ptr = nullptr;
    if (exclude_head && head_len > 0 && head_indices.has_value() && head_flags.has_value()) {
        check_int32_tensor(*head_indices, "head_indices");
        check_cuda_tensor(*head_flags, "head_flags");
        flags_ptr = head_flags->data_ptr<uint8_t>();
        C10_CUDA_CHECK(cudaMemsetAsync(flags_ptr, 0, static_cast<size_t>(rows) * tokens, stream));
        const int hblocks = static_cast<int>((head_len + 255) / 256);
        cometkv::mark_head_flags_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(hblocks)), 256, 0, stream>>>(
            head_indices->data_ptr<int32_t>(),
            flags_ptr,
            static_cast<int>(head_len),
            static_cast<int>(head_indices->size(1)),
            static_cast<int>(tokens),
            static_cast<int>(start),
            static_cast<int>(end));
    }

    const int64_t n_blks = (end - start + cometkv::kPropStatTokens - 1) / cometkv::kPropStatTokens;
    TORCH_CHECK(blk_max.numel() >= rows * G * n_blks && blk_z.numel() >= rows * G * n_blks, "blk_max/z too small");
    cometkv::proposal_head_stats_kernel<<<dim3(static_cast<unsigned>(rows * G), static_cast<unsigned>(n_blks)), 256, 0, stream>>>(
        logits.data_ptr<float>(),
        lambda_star.data_ptr<float>(),
        flags_ptr,
        blk_max.data_ptr<float>(),
        blk_z.data_ptr<float>(),
        static_cast<int>(G),
        static_cast<int>(tokens),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(n_blks));

    cometkv::proposal_head_reduce_kernel<<<static_cast<unsigned>(rows * G), 256, 0, stream>>>(
        blk_max.data_ptr<float>(),
        blk_z.data_ptr<float>(),
        head_max.data_ptr<float>(),
        head_inv_z.data_ptr<float>(),
        static_cast<int>(n_blks));

    const int64_t n_chunks = (end - start + cometkv::kPpsChunk - 1) / cometkv::kPpsChunk;
    const int64_t chunk_blocks = (n_chunks + cometkv::kPpsWarpsPerBlock - 1) / cometkv::kPpsWarpsPerBlock;
    cometkv::proposal_write_and_pps_chunks_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(chunk_blocks)), cometkv::kPpsThreads, 0, stream>>>(
        logits.data_ptr<float>(),
        lambda_star.data_ptr<float>(),
        head_max.data_ptr<float>(),
        head_inv_z.data_ptr<float>(),
        flags_ptr,
        prop_out.data_ptr<float>(),
        chunk_sums.data_ptr<double>(),
        chunk_maxs.data_ptr<float>(),
        chunk_nnz.data_ptr<int32_t>(),
        static_cast<int>(G),
        static_cast<int>(tokens),
        static_cast<int>(prop_stride),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(n_chunks),
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void ht_ema_nu2_update_into(
    torch::Tensor nu2_state,                         // [rows] fp32 in/out
    torch::Tensor surr_logits,                       // [rows, surr_G, tokens] fp32
    torch::Tensor exact_tail,                        // [rows, G, m_max] fp32
    c10::optional<torch::Tensor> q_mu0,              // [rows, surr_G] fp32 or nullopt
    torch::Tensor sample_indices,                    // [rows, m_max] int32
    torch::Tensor sample_probs,                      // [rows, m_max] fp32
    c10::optional<torch::Tensor> m_per_row,          // [rows] int32 or nullopt
    c10::optional<torch::Tensor> tail_pool_per_row,  // [rows] fp32 or nullopt
    torch::Tensor sigma2,                            // [rows] fp32
    int64_t start,
    int64_t end,
    double tail_pool_scalar,
    double alpha) {
    check_cuda_tensor(nu2_state, "nu2_state");
    check_cuda_tensor(surr_logits, "surr_logits");
    check_cuda_tensor(exact_tail, "exact_tail");
    check_int32_tensor(sample_indices, "sample_indices");
    check_cuda_tensor(sample_probs, "sample_probs");
    check_cuda_tensor(sigma2, "sigma2");
    const c10::cuda::CUDAGuard guard(nu2_state.device());
    const int64_t rows = nu2_state.size(0);
    const int64_t surr_G = surr_logits.size(1);
    const int64_t tokens = surr_logits.size(2);
    const int64_t G = exact_tail.size(1);
    const int64_t m_max = exact_tail.size(2);
    if (rows == 0 || m_max == 0 || end <= start) return;

    const float* shift_ptr = nullptr;
    int64_t shift_G = 0;
    if (q_mu0.has_value()) {
        check_cuda_tensor(*q_mu0, "q_mu0");
        shift_ptr = q_mu0->data_ptr<float>();
        shift_G = (q_mu0->dim() >= 2) ? q_mu0->size(1) : 1;
    }
    const int32_t* m_ptr = nullptr;
    if (m_per_row.has_value()) {
        check_int32_tensor(*m_per_row, "m_per_row");
        m_ptr = m_per_row->data_ptr<int32_t>();
    }
    const float* tpool_ptr = nullptr;
    if (tail_pool_per_row.has_value()) {
        check_cuda_tensor(*tail_pool_per_row, "tail_pool_per_row");
        tpool_ptr = tail_pool_per_row->data_ptr<float>();
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::ht_ema_nu2_update_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        nu2_state.data_ptr<float>(),
        surr_logits.data_ptr<float>(),
        exact_tail.data_ptr<float>(),
        shift_ptr,
        sample_indices.data_ptr<int32_t>(),
        sample_probs.data_ptr<float>(),
        m_ptr,
        tpool_ptr,
        sigma2.data_ptr<float>(),
        static_cast<int>(G),
        static_cast<int>(surr_G),
        static_cast<int>(shift_G),
        static_cast<int>(tokens),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(m_max),
        static_cast<float>(tail_pool_scalar),
        static_cast<float>(alpha));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ---------------------------------------------------------------------------
// Module D.2: Fused CUDA Z_all + Ratio Control Variate log(gamma)
// ---------------------------------------------------------------------------
void compute_z_all_into(
    torch::Tensor scores,       // [rows, tokens] fp32
    torch::Tensor l_max,        // [rows] fp32
    torch::Tensor out_z_all,    // [rows] fp32
    int64_t start,
    int64_t end,
    c10::optional<torch::Tensor> lambda_star = c10::nullopt) {
    check_cuda_tensor(scores, "scores");
    check_cuda_tensor(l_max, "l_max");
    check_cuda_tensor(out_z_all, "out_z_all");
    const c10::cuda::CUDAGuard guard(scores.device());
    const int64_t rows = scores.size(0);
    const int64_t tokens = scores.size(1);
    TORCH_CHECK(start >= 0 && start <= end && end <= tokens, "invalid [start, end)");
    if (rows == 0) return;
    const float* lam_ptr = nullptr;
    if (lambda_star.has_value()) {
        check_cuda_tensor(*lambda_star, "lambda_star");
        lam_ptr = lambda_star->data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    const int rblocks = static_cast<int>((rows + 63) / 64);
    cometkv::reset_z_all_kernel<<<rblocks, 64, 0, stream>>>(out_z_all.data_ptr<float>(), static_cast<int>(rows));
    if (end <= start) return;
    const int64_t n_chunks = std::min<int64_t>(64, (end - start + 1023) / 1024);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(n_chunks));
    cometkv::ratio_cv_z_all_kernel<<<grid, 256, 0, stream>>>(
        scores.data_ptr<float>(), l_max.data_ptr<float>(), lam_ptr, out_z_all.data_ptr<float>(),
        static_cast<int>(tokens), static_cast<int>(start), static_cast<int>(end));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void fused_ratio_cv_log_gamma_into(
    torch::Tensor scores,                     // [rows, tokens] fp32
    torch::Tensor l_max,                      // [rows] fp32
    torch::Tensor z_all,                      // [rows] fp32 (workspace or precomputed)
    torch::Tensor sample_indices,             // [rows, m_max] int32
    torch::Tensor sample_probs,               // [rows, m_max] fp32
    c10::optional<torch::Tensor> m_per_row,   // [rows] int32 or nullopt
    torch::Tensor head_indices,               // [rows, head_stride] int32
    torch::Tensor out_log_gamma,              // [rows] fp32
    int64_t head_len,
    int64_t start,
    int64_t end,
    double clip_lo,
    double clip_hi,
    bool recompute_z_all,
    c10::optional<torch::Tensor> lambda_star = c10::nullopt) {
    check_cuda_tensor(scores, "scores");
    check_cuda_tensor(l_max, "l_max");
    check_cuda_tensor(z_all, "z_all");
    check_int32_tensor(sample_indices, "sample_indices");
    check_cuda_tensor(sample_probs, "sample_probs");
    check_int32_tensor(head_indices, "head_indices");
    check_cuda_tensor(out_log_gamma, "out_log_gamma");
    const c10::cuda::CUDAGuard guard(scores.device());
    const int64_t rows = scores.size(0);
    const int64_t tokens = scores.size(1);
    const int64_t m_max = sample_indices.size(1);
    const int64_t head_stride = head_indices.size(1);
    if (rows == 0 || m_max == 0 || end <= start) {
        if (rows > 0) out_log_gamma.zero_();
        return;
    }
    const float* lam_ptr = nullptr;
    if (lambda_star.has_value()) {
        check_cuda_tensor(*lambda_star, "lambda_star");
        lam_ptr = lambda_star->data_ptr<float>();
    }
    if (recompute_z_all) {
        compute_z_all_into(scores, l_max, z_all, start, end, lambda_star);
    }
    const int32_t* m_ptr = nullptr;
    if (m_per_row.has_value()) {
        check_int32_tensor(*m_per_row, "m_per_row");
        m_ptr = m_per_row->data_ptr<int32_t>();
    }
    constexpr size_t shared_limit = 44 * 1024;
    int hash_capacity = 0;
    if (head_len > 0) {
        hash_capacity = 32;
        while (hash_capacity < 2 * head_len) hash_capacity *= 2;
        if (static_cast<size_t>(hash_capacity) * sizeof(int32_t) > shared_limit) {
            hash_capacity = 0;
        }
    }
    const size_t smem = static_cast<size_t>(hash_capacity) * sizeof(int32_t);
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::ratio_cv_finalize_kernel<<<static_cast<unsigned>(rows), 256, smem, stream>>>(
        scores.data_ptr<float>(),
        l_max.data_ptr<float>(),
        z_all.data_ptr<float>(),
        lam_ptr,
        sample_indices.data_ptr<int32_t>(),
        sample_probs.data_ptr<float>(),
        m_ptr,
        head_indices.data_ptr<int32_t>(),
        static_cast<int>(head_len),
        static_cast<int>(head_stride),
        hash_capacity,
        static_cast<int>(tokens),
        static_cast<int>(start),
        static_cast<int>(end),
        static_cast<int>(m_max),
        static_cast<float>(clip_lo),
        static_cast<float>(clip_hi),
        out_log_gamma.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ---------------------------------------------------------------------------
// Module E: Ultra-fast per-row head trimmer (keeps top H_h* sorted ascending)
// ---------------------------------------------------------------------------
void trim_head_by_split_into(
    torch::Tensor scores,           // [rows, tokens] fp32
    torch::Tensor selected_indices, // [rows, sel_stride] int32 in/out
    torch::Tensor head_lens,        // [rows] int32
    int64_t k) {
    check_cuda_tensor(scores, "scores");
    check_int32_tensor(selected_indices, "selected_indices");
    check_int32_tensor(head_lens, "head_lens");
    const c10::cuda::CUDAGuard guard(scores.device());
    const int64_t rows = scores.size(0);
    const int64_t tokens = scores.size(1);
    const int64_t sel_stride = selected_indices.size(1);
    TORCH_CHECK(k >= 0 && k <= sel_stride && k <= 10240, "invalid k for trim_head_by_split_into");
    if (rows == 0 || k == 0) return;

    auto stream = at::cuda::getCurrentCUDAStream();
    #define COMETKV_TRIM(ITEMS) \
        cometkv::trim_head_by_split_kernel<ITEMS><<<static_cast<unsigned>(rows), 256, 0, stream>>>( \
            scores.data_ptr<float>(), selected_indices.data_ptr<int32_t>(), head_lens.data_ptr<int32_t>(), \
            static_cast<int>(tokens), static_cast<int>(sel_stride), static_cast<int>(k))
    if (k <= 256) { COMETKV_TRIM(1); }
    else if (k <= 512) { COMETKV_TRIM(2); }
    else if (k <= 1024) { COMETKV_TRIM(4); }
    else if (k <= 2048) { COMETKV_TRIM(8); }
    else if (k <= 4096) { COMETKV_TRIM(16); }
    else if (k <= 6144) { COMETKV_TRIM(24); }
    else if (k <= 8192) { COMETKV_TRIM(32); }
    else { COMETKV_TRIM(40); }
    #undef COMETKV_TRIM
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void choose_adaptive_split_and_trim_into(
    torch::Tensor scores,            // [rows, tokens] fp32
    torch::Tensor selected_indices,  // [rows, sel_stride] int32 in/out
    torch::Tensor z_all_temp,        // [rows] fp32
    torch::Tensor l_max,             // [rows] fp32
    torch::Tensor lambda_star,       // [rows] fp32
    torch::Tensor nu2,               // [rows] fp32
    torch::Tensor cands,             // [n_cands] int32 sorted ascending (<= 16)
    torch::Tensor out_head_lens,     // [rows] int32
    torch::Tensor out_tail_lens,     // [rows] int32
    int64_t k,
    double kappa,
    double sharp_tau,
    double risk_tol,
    int64_t m_cap = 0,
    c10::optional<torch::Tensor> mt_true_ema = c10::nullopt,
    c10::optional<torch::Tensor> prev_tail_lens = c10::nullopt) {
    check_cuda_tensor(scores, "scores");
    check_int32_tensor(selected_indices, "selected_indices");
    check_cuda_tensor(z_all_temp, "z_all_temp");
    check_cuda_tensor(l_max, "l_max");
    check_cuda_tensor(lambda_star, "lambda_star");
    check_cuda_tensor(nu2, "nu2");
    check_int32_tensor(cands, "cands");
    check_int32_tensor(out_head_lens, "out_head_lens");
    check_int32_tensor(out_tail_lens, "out_tail_lens");
    const c10::cuda::CUDAGuard guard(scores.device());
    const int64_t rows = scores.size(0);
    const int64_t tokens = scores.size(1);
    const int64_t sel_stride = selected_indices.size(1);
    const int64_t n_cands = cands.size(0);
    TORCH_CHECK(k >= 0 && k <= sel_stride && k <= 10240, "invalid k for choose_adaptive_split_and_trim_into");
    TORCH_CHECK(n_cands > 0 && n_cands <= 16, "cands must have 1..16 elements");
    if (rows == 0 || k == 0) {
        if (rows > 0) { out_head_lens.zero_(); out_tail_lens.zero_(); }
        return;
    }
    const float* mt_ptr = nullptr;
    if (mt_true_ema.has_value()) {
        check_cuda_tensor(*mt_true_ema, "mt_true_ema");
        mt_ptr = mt_true_ema->data_ptr<float>();
    }
    const int32_t* prev_m_ptr = nullptr;
    if (prev_tail_lens.has_value()) {
        check_int32_tensor(*prev_tail_lens, "prev_tail_lens");
        prev_m_ptr = prev_tail_lens->data_ptr<int32_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    #define COMETKV_SPLIT_TRIM(ITEMS) \
        cometkv::choose_adaptive_split_and_trim_kernel<ITEMS><<<static_cast<unsigned>(rows), 256, 0, stream>>>( \
            scores.data_ptr<float>(), selected_indices.data_ptr<int32_t>(), \
            z_all_temp.data_ptr<float>(), l_max.data_ptr<float>(), \
            lambda_star.data_ptr<float>(), nu2.data_ptr<float>(), \
            cands.data_ptr<int32_t>(), static_cast<int>(n_cands), \
            out_head_lens.data_ptr<int32_t>(), out_tail_lens.data_ptr<int32_t>(), \
            static_cast<int>(tokens), static_cast<int>(sel_stride), static_cast<int>(k), \
            static_cast<int>(m_cap), \
            static_cast<float>(kappa), static_cast<float>(sharp_tau), static_cast<float>(risk_tol), \
            mt_ptr, prev_m_ptr)
    if (k <= 256) { COMETKV_SPLIT_TRIM(1); }
    else if (k <= 512) { COMETKV_SPLIT_TRIM(2); }
    else if (k <= 1024) { COMETKV_SPLIT_TRIM(4); }
    else if (k <= 2048) { COMETKV_SPLIT_TRIM(8); }
    else if (k <= 4096) { COMETKV_SPLIT_TRIM(16); }
    else if (k <= 6144) { COMETKV_SPLIT_TRIM(24); }
    else if (k <= 8192) { COMETKV_SPLIT_TRIM(32); }
    else { COMETKV_SPLIT_TRIM(40); }
    #undef COMETKV_SPLIT_TRIM
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ---------------------------------------------------------------------------
// Module E: Per-row recent KV packer at static_len + head_lens[row]
// ---------------------------------------------------------------------------
void ht_ols_accumulate_into(
    c10::optional<torch::Tensor> surr_scores, // [rows, tokens] fp32 (required when is_first)
    torch::Tensor win_surr_tail,              // [rows, m_max] fp32
    torch::Tensor exact_tail,                 // [rows, G, m_max] fp32
    torch::Tensor sample_indices,             // [rows, m_max] int32
    torch::Tensor sample_probs,               // [rows, m_max] fp32
    c10::optional<torch::Tensor> m_per_row,   // [rows] int32
    torch::Tensor win_cov_acc,                // [rows] fp32
    torch::Tensor win_var_acc,                // [rows] fp32
    torch::Tensor win_cnt_buf,                // [rows] int32
    torch::Tensor ols_cov_ema,                // [rows] fp32
    torch::Tensor ols_var_ema,                // [rows] fp32
    torch::Tensor ols_lambda_state,           // [rows] fp32
    int64_t start,
    int64_t end,
    bool is_first,
    bool is_last,
    double alpha,
    double lambda_min,
    c10::optional<torch::Tensor> pool_stats = c10::nullopt,
    c10::optional<torch::Tensor> head_indices = c10::nullopt,
    int64_t head_len = 0,
    bool use_exact_denom = false) {
    check_cuda_tensor(win_surr_tail, "win_surr_tail");
    check_cuda_tensor(exact_tail, "exact_tail");
    check_int32_tensor(sample_indices, "sample_indices");
    check_cuda_tensor(sample_probs, "sample_probs");
    check_cuda_tensor(win_cov_acc, "win_cov_acc");
    check_cuda_tensor(win_var_acc, "win_var_acc");
    check_int32_tensor(win_cnt_buf, "win_cnt_buf");
    check_cuda_tensor(ols_cov_ema, "ols_cov_ema");
    check_cuda_tensor(ols_var_ema, "ols_var_ema");
    check_cuda_tensor(ols_lambda_state, "ols_lambda_state");
    const c10::cuda::CUDAGuard guard(exact_tail.device());
    const int64_t rows = exact_tail.size(0);
    const int64_t G = exact_tail.size(1);
    const int64_t m_max = exact_tail.size(2);
    const float* surr_sc_ptr = nullptr;
    int64_t tokens = 0;
    if (surr_scores.has_value()) {
        check_cuda_tensor(*surr_scores, "surr_scores");
        surr_sc_ptr = surr_scores->data_ptr<float>();
        tokens = surr_scores->size(1);
    }
    const int32_t* m_ptr = nullptr;
    if (m_per_row.has_value()) {
        check_int32_tensor(*m_per_row, "m_per_row");
        m_ptr = m_per_row->data_ptr<int32_t>();
    }
    const float* pstats_ptr = nullptr;
    if (pool_stats.has_value()) {
        check_cuda_tensor(*pool_stats, "pool_stats");
        TORCH_CHECK(pool_stats->scalar_type() == torch::kFloat32 && pool_stats->size(0) == rows && pool_stats->size(1) >= 4,
                    "pool_stats must be fp32 [rows, 4]");
        pstats_ptr = pool_stats->data_ptr<float>();
    }
    const int32_t* head_ptr = nullptr;
    int64_t head_stride = 0;
    if (head_indices.has_value()) {
        check_int32_tensor(*head_indices, "head_indices");
        TORCH_CHECK(head_indices->dim() == 2 && head_indices->size(0) == rows, "head_indices must be [rows, cap]");
        head_ptr = head_indices->data_ptr<int32_t>();
        head_stride = head_indices->size(1);
        if (head_len < 0) head_len = head_stride;
        TORCH_CHECK(head_len <= head_stride, "head_len exceeds head_indices capacity");
    }
    if (rows == 0 || m_max == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::ht_ols_accumulate_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        surr_sc_ptr,
        win_surr_tail.data_ptr<float>(),
        exact_tail.data_ptr<float>(),
        sample_indices.data_ptr<int32_t>(),
        sample_probs.data_ptr<float>(),
        m_ptr,
        win_cov_acc.data_ptr<float>(),
        win_var_acc.data_ptr<float>(),
        win_cnt_buf.data_ptr<int32_t>(),
        ols_cov_ema.data_ptr<float>(),
        ols_var_ema.data_ptr<float>(),
        ols_lambda_state.data_ptr<float>(),
        pstats_ptr,
        head_ptr,
        static_cast<int>(G),
        static_cast<int>(tokens),
        static_cast<int>(m_max),
        static_cast<int>(head_len),
        static_cast<int>(head_stride),
        static_cast<int>(start),
        static_cast<int>(end),
        is_first ? 1 : 0,
        is_last ? 1 : 0,
        use_exact_denom ? 1 : 0,
        static_cast<float>(alpha),
        static_cast<float>(lambda_min));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void pack_recent_at_offsets(
    torch::Tensor recent_keys,       // [rows, recent_cap, dim] bf16/fp16
    torch::Tensor recent_values,     // [rows, recent_cap, dim] bf16/fp16
    torch::Tensor out_keys,          // [rows, W, dim] bf16/fp16
    torch::Tensor out_values,        // [rows, W, dim] bf16/fp16
    torch::Tensor head_lens,         // [rows] int32
    c10::optional<torch::Tensor> cache_seqlens,  // [rows] int32
    int64_t static_len,
    int64_t recent_len,
    int64_t recent_cap,
    c10::optional<torch::Tensor> base_seqlens = c10::nullopt, // [batch_size] int32
    c10::optional<torch::Tensor> tail_lens = c10::nullopt,    // [rows] int32
    int64_t kv_head = 0) {
    check_cuda_tensor(recent_keys, "recent_keys");
    check_cuda_tensor(recent_values, "recent_values");
    check_cuda_tensor(out_keys, "out_keys");
    check_cuda_tensor(out_values, "out_values");
    check_int32_tensor(head_lens, "head_lens");
    const c10::cuda::CUDAGuard guard(out_keys.device());
    TORCH_CHECK(recent_keys.element_size() == 2 && out_keys.element_size() == 2, "must be 16-bit KV");
    const int64_t rows = out_keys.size(0);
    const int64_t W = out_keys.size(1);
    const int64_t dim = out_keys.size(2);
    TORCH_CHECK(head_lens.size(0) == rows, "head_lens mismatch");
    int32_t* seqlens_ptr = nullptr;
    if (cache_seqlens.has_value()) {
        check_int32_tensor(*cache_seqlens, "cache_seqlens");
        TORCH_CHECK(cache_seqlens->size(0) == rows, "cache_seqlens must be [rows]");
        seqlens_ptr = cache_seqlens->data_ptr<int32_t>();
    }
    const int32_t* base_seq_ptr = nullptr;
    const int32_t* tail_len_ptr = nullptr;
    if (base_seqlens.has_value() && tail_lens.has_value()) {
        check_int32_tensor(*base_seqlens, "base_seqlens");
        check_int32_tensor(*tail_lens, "tail_lens");
        base_seq_ptr = base_seqlens->data_ptr<int32_t>();
        tail_len_ptr = tail_lens->data_ptr<int32_t>();
    }
    if (rows == 0 || recent_cap == 0) return;
    const int y_blocks = static_cast<int>((recent_cap + 15) / 16);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(y_blocks));
    auto stream = at::cuda::getCurrentCUDAStream();
    cometkv::pack_recent_at_offsets_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(recent_keys.data_ptr()),
        reinterpret_cast<const uint16_t*>(recent_values.data_ptr()),
        reinterpret_cast<uint16_t*>(out_keys.data_ptr()),
        reinterpret_cast<uint16_t*>(out_values.data_ptr()),
        head_lens.data_ptr<int32_t>(),
        seqlens_ptr,
        base_seq_ptr,
        tail_len_ptr,
        static_cast<int>(kv_head),
        static_cast<int>(rows),
        static_cast<int>(W),
        static_cast<int>(static_len),
        static_cast<int>(recent_len),
        static_cast<int>(recent_cap),
        static_cast<int>(dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exact_topk_indices_into", &exact_topk_indices_into,
          "Exact largest-k selection into int32 indices (ascending token order, lower token ID wins ties)");
    m.def("grouped_signature_score_into", &grouped_signature_score_into,
          "Block-compensated GQA scoring; optionally log-mean of per-head softmax probabilities (CUDA)",
          py::arg("query_proj"), py::arg("query_total"), py::arg("keys"),
          py::arg("range_starts"), py::arg("range_ends"), py::arg("norm_lo"),
          py::arg("norm_step"), py::arg("center_bias"), py::arg("head_logits"),
          py::arg("chunk_lse"), py::arg("head_lse"), py::arg("scores"),
          py::arg("sig_bits_used"), py::arg("active_candidates"), py::arg("prompt_length"),
          py::arg("indexed_length"), py::arg("block_size"), py::arg("overlap"),
          py::arg("residual_scale"), py::arg("bias_scale"), py::arg("normalize_heads"),
          py::arg("use_lookup") = false);
    m.def("asym_signature_score_into", &asym_signature_score_into,
          "Asymmetric signature scoring into a caller-owned [rows, tokens] fp32 buffer (CUDA)",
          py::arg("query_proj"), py::arg("query_proj_total"), py::arg("keys"),
          py::arg("range_starts"), py::arg("range_ends"), py::arg("scores"),
          py::arg("sig_bits_used"), py::arg("active_candidates"),
          py::arg("norm_lo") = py::none(), py::arg("norm_step") = py::none());
    m.def("sampled_tail_attention_merge", &sampled_tail_attention_merge,
          "Fused importance-corrected micro-attention over sampled tail tokens, LSE-merged "
          "in place into the main flash output; optional indices exclude current-head samples",
          py::arg("queries"), py::arg("tail_keys"), py::arg("tail_values"), py::arg("corr"),
          py::arg("out_main"), py::arg("lse_main"), py::arg("scale"), py::arg("clip"),
          py::arg("sample_indices") = py::none(), py::arg("head_indices") = py::none(),
          py::arg("head_len") = -1,
          py::arg("log_gamma") = py::none(), py::arg("out_exact_logits") = py::none(),
          py::arg("out_tail_mass") = py::none());
    m.def("tc_bf16_raw_dot_into", &tc_bf16_raw_dot_into,
          "1-bit sign_bits x BF16 Q transposed mma.m16n8k16 Tensor Core dot product (CUDA)",
          py::arg("q_bf16"), py::arg("sign_bits"), py::arg("out"));
    m.def("tc_bf16_signature_score_into", &tc_bf16_signature_score_into,
          "Fused 1-bit->BF16 Tensor Core scorer with longitudinal r_tilde/b_i dequant, GQA agg, "
          "full-pool stats + online Z_all reduction, and optional epilogue coarse threshold prefilter (CUDA)",
          py::arg("q_bf16"), py::arg("sign_bits"), py::arg("meta"),
          py::arg("r_lo"), py::arg("r_step"), py::arg("b_lo"), py::arg("b_step"),
          py::arg("block_offset"), py::arg("scores"),
          py::arg("head_logits") = py::none(),
          py::arg("pool_sum_l") = py::none(), py::arg("pool_sum_l2") = py::none(),
          py::arg("pool_max_ord") = py::none(), py::arg("pool_count") = py::none(),
          py::arg("pool_stats") = py::none(),
          py::arg("prefilter_thresh") = py::none(), py::arg("prefilter_ids") = py::none(),
          py::arg("prefilter_count") = py::none(),
          py::arg("start_tok"), py::arg("end_tok"), py::arg("prompt_length"),
          py::arg("block_size"), py::arg("overlap"), py::arg("rsqrt_dim"), py::arg("agg_mode"),
          py::arg("block_stats_buf") = py::none(), py::arg("out_z_all") = py::none(),
          py::arg("out_sigma2") = py::none(), py::arg("out_l_max") = py::none());
    m.def("exact_topk_prefilter_into", &exact_topk_prefilter_into,
          "Device-adaptive epilogue-prefiltered exact Top-K with optional per-row k_per_row (CUDA)",
          py::arg("scores"), py::arg("indices"), py::arg("histogram"), py::arg("candidates"),
          py::arg("state"), py::arg("prefilter_ids"), py::arg("prefilter_count"),
          py::arg("pool_stats") = py::none(), py::arg("prefilter_thresh") = py::none(),
          py::arg("k"), py::arg("start"), py::arg("end"), py::arg("margin_sigma") = 1.5,
          py::arg("k_per_row") = py::none());
    m.def("systematic_pps_sample_into", &systematic_pps_sample_into,
          "Systematic PPS without-replacement GPU sampler with exact water-filling cap (CUDA)",
          py::arg("weights"), py::arg("m_per_row"), py::arg("u_rand"),
          py::arg("out_indices"), py::arg("out_probs"), py::arg("start"), py::arg("end"),
          py::arg("chunk_sums"), py::arg("chunk_maxs"), py::arg("chunk_nnz"), py::arg("chunk_cdf"),
          py::arg("state_alpha"), py::arg("state_norm"), py::arg("state_flags"),
          py::arg("state_prev_capped"), py::arg("row_capped_cnt"), py::arg("row_uncapped_sum"),
          py::arg("out_corr") = py::none(), py::arg("skip_chunk_stats") = false);
    m.def("build_tempered_proposal_and_chunks_into", &build_tempered_proposal_and_chunks_into,
          "Fused tempered/MIS proposal construction + 64-token PPS chunk stats (CUDA)",
          py::arg("logits"), py::arg("lambda_star"),
          py::arg("head_indices") = py::none(), py::arg("head_flags") = py::none(),
          py::arg("prop_out"), py::arg("chunk_sums"), py::arg("chunk_maxs"), py::arg("chunk_nnz"),
          py::arg("blk_max"), py::arg("blk_z"), py::arg("head_max"), py::arg("head_inv_z"),
          py::arg("head_len"), py::arg("start"), py::arg("end"), py::arg("eps"), py::arg("exclude_head"));
    m.def("ht_ema_nu2_update_into", &ht_ema_nu2_update_into,
          "Fused unbiased HT-EMA noise variance update with exact key-mean shift compensation (CUDA)",
          py::arg("nu2_state"), py::arg("surr_logits"), py::arg("exact_tail"),
          py::arg("q_mu0") = py::none(), py::arg("sample_indices"), py::arg("sample_probs"),
          py::arg("m_per_row") = py::none(), py::arg("tail_pool_per_row") = py::none(),
          py::arg("sigma2"), py::arg("start"), py::arg("end"),
          py::arg("tail_pool_scalar"), py::arg("alpha"));
    m.def("ht_ols_accumulate_into", &ht_ols_accumulate_into,
          "Unbiased tail window HT-OLS regression slope lambda_OLS* accumulator & EMA updater (CUDA)",
          py::arg("surr_scores") = py::none(), py::arg("win_surr_tail"), py::arg("exact_tail"),
          py::arg("sample_indices"), py::arg("sample_probs"), py::arg("m_per_row") = py::none(),
          py::arg("win_cov_acc"), py::arg("win_var_acc"), py::arg("win_cnt_buf"),
          py::arg("ols_cov_ema"), py::arg("ols_var_ema"), py::arg("ols_lambda_state"),
          py::arg("start"), py::arg("end"), py::arg("is_first"), py::arg("is_last"),
          py::arg("alpha"), py::arg("lambda_min"),
          py::arg("pool_stats") = py::none(), py::arg("head_indices") = py::none(),
          py::arg("head_len") = 0, py::arg("use_exact_denom") = false);
    m.def("choose_adaptive_split_and_trim_into", &choose_adaptive_split_and_trim_into,
          "Fused Module E tempered / true-MT 1D split + top-H ascending trimmer (CUDA)",
          py::arg("scores"), py::arg("selected_indices"), py::arg("z_all_temp"), py::arg("l_max"),
          py::arg("lambda_star"), py::arg("nu2"), py::arg("cands"),
          py::arg("out_head_lens"), py::arg("out_tail_lens"),
          py::arg("k"), py::arg("kappa"), py::arg("sharp_tau"), py::arg("risk_tol"),
          py::arg("m_cap") = 0, py::arg("mt_true_ema") = py::none(), py::arg("prev_tail_lens") = py::none());
    m.def("trim_head_by_split_into", &trim_head_by_split_into,
          "Keep top H_h* tokens by score sorted ascending by token ID and fill trailing with -1 (CUDA)",
          py::arg("scores"), py::arg("selected_indices"), py::arg("head_lens"), py::arg("k"));
    m.def("pack_recent_at_offsets", &pack_recent_at_offsets,
          "Pack per-row recent KV at static_len + head_lens[row] and update per-row cache_seqlens (CUDA)",
          py::arg("recent_keys"), py::arg("recent_values"), py::arg("out_keys"), py::arg("out_values"),
          py::arg("head_lens"), py::arg("cache_seqlens") = py::none(),
          py::arg("static_len"), py::arg("recent_len"), py::arg("recent_cap"),
          py::arg("base_seqlens") = py::none(), py::arg("tail_lens") = py::none(),
          py::arg("kv_head") = 0);
    m.def("compute_z_all_into", &compute_z_all_into,
          "Fused single-pass (optionally tempered) surrogate mass Z_all = sum exp(lam*(score - l_max)) (CUDA)",
          py::arg("scores"), py::arg("l_max"), py::arg("out_z_all"), py::arg("start"), py::arg("end"),
          py::arg("lambda_star") = py::none());
    m.def("fused_ratio_cv_log_gamma_into", &fused_ratio_cv_log_gamma_into,
          "Fused zero-temp Ratio Control Variate log(gamma) with optional tempering (CUDA)",
          py::arg("scores"), py::arg("l_max"), py::arg("z_all"),
          py::arg("sample_indices"), py::arg("sample_probs"), py::arg("m_per_row") = py::none(),
          py::arg("head_indices"), py::arg("out_log_gamma"),
          py::arg("head_len"), py::arg("start"), py::arg("end"),
          py::arg("clip_lo"), py::arg("clip_hi"), py::arg("recompute_z_all") = true,
          py::arg("lambda_star") = py::none());
    m.def("uva_gather_kv_rows", &uva_gather_kv_rows,
          "Cache-bypass UVA gather of sampled tail K/V rows from the pinned host KV store (CUDA)",
          py::arg("indices"), py::arg("cpu_kv"), py::arg("out_k"), py::arg("out_v"), py::arg("m"));
    m.def("uva_gather_kv_rows_window", &uva_gather_kv_rows_window,
          "Batched multi-layer cache-bypass UVA tail gather (one launch per resample window)",
          py::arg("indices"), py::arg("kv_ptrs"), py::arg("out_k"), py::arg("out_v"),
          py::arg("m"), py::arg("total_tokens"));
    m.def("uva_gather_kv_rows_window_persist", &uva_gather_kv_rows_window_persist,
          "Low-occupancy persistent variant of uva_gather_kv_rows_window (small grid, unrolled reads)",
          py::arg("indices"), py::arg("kv_ptrs"), py::arg("out_k"), py::arg("out_v"),
          py::arg("m"), py::arg("total_tokens"), py::arg("n_blocks"), py::arg("src_slot") = py::none());
}
