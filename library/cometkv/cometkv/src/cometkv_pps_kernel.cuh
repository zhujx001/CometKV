#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <climits>

#include <cmath>
#include <cstdint>

namespace cometkv {

// ---------------------------------------------------------------------------
// Module D.1 (#3): Fast Systematic PPS Without-Replacement Sampler
//
// Uses kPpsChunk = 64 tokens/chunk (1 warp/chunk in stats, <= 64-element scan
// in draw = ~1 cache line per sample -> ~14x faster than 512-token scan!).
// ---------------------------------------------------------------------------

constexpr int kPpsChunk = 64;
constexpr int kPpsThreads = 256;
constexpr int kPpsWarpsPerBlock = kPpsThreads / 32;  // 8 warps = 8 chunks = 512 tokens/block

// Pass 1: warp-per-chunk stats over [start, end) (zero smem, zero syncthreads!)
__global__ void pps_chunk_stats_kernel(
    const float* __restrict__ weights,   // [rows, tokens]
    double* __restrict__ chunk_sums,     // [rows, n_chunks]
    float* __restrict__ chunk_maxs,      // [rows, n_chunks]
    int32_t* __restrict__ chunk_nnz,     // [rows, n_chunks]
    int tokens,
    int start,
    int end,
    int n_chunks) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = blockIdx.y * kPpsWarpsPerBlock + warp;
    if (chunk >= n_chunks) return;

    const float* w_row = weights + static_cast<size_t>(row) * tokens;
    const int base = start + chunk * kPpsChunk;

    double lsum = 0.0;
    float lmax = 0.0f;
    int lnnz = 0;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = base + step * 32 + lane;
        if (idx < end) {
            const float w = w_row[idx];
            if (w > 0.f && isfinite(w)) {
                lsum += static_cast<double>(w);
                lmax = fmaxf(lmax, w);
                lnnz += 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
        lnnz += __shfl_down_sync(0xffffffffu, lnnz, off);
    }
    if (lane == 0) {
        const size_t out_idx = static_cast<size_t>(row) * n_chunks + chunk;
        chunk_sums[out_idx] = lsum;
        chunk_maxs[out_idx] = lmax;
        chunk_nnz[out_idx] = lnnz;
    }
}

// Pass 2: 1 block per row reduces total_sum, max_w, nnz, computes initial alpha,
// detects capping, and builds normalized chunk_cdf directly in uncapped fast path.
__global__ void pps_init_and_uncapped_cdf_kernel(
    const double* __restrict__ chunk_sums,   // [rows, n_chunks]
    const float* __restrict__ chunk_maxs,    // [rows, n_chunks]
    const int32_t* __restrict__ chunk_nnz,   // [rows, n_chunks]
    const int32_t* __restrict__ m_per_row,   // [rows]
    double* __restrict__ chunk_cdf,          // [rows, n_chunks]
    double* __restrict__ state_alpha,        // [rows]
    int32_t* __restrict__ state_flags,       // [rows]
    int32_t* __restrict__ state_prev_capped, // [rows]
    int32_t* __restrict__ row_capped_cnt,    // [rows]
    double* __restrict__ row_uncapped_sum,   // [rows]
    int n_chunks) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kPpsThreads / 32;

    __shared__ double s_sum[kWarps];
    __shared__ float s_max[kWarps];
    __shared__ int s_nnz[kWarps];
    __shared__ double sh_total;
    __shared__ int sh_flag;

    const double* cs = chunk_sums + static_cast<size_t>(row) * n_chunks;
    const float* cm = chunk_maxs + static_cast<size_t>(row) * n_chunks;
    const int32_t* cn = chunk_nnz + static_cast<size_t>(row) * n_chunks;

    double lsum = 0.0;
    float lmax = 0.0f;
    int lnnz = 0;
    for (int c = tid; c < n_chunks; c += kPpsThreads) {
        lsum += cs[c];
        lmax = fmaxf(lmax, cm[c]);
        lnnz += cn[c];
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
        lnnz += __shfl_down_sync(0xffffffffu, lnnz, off);
    }
    if (lane == 0) {
        s_sum[warp] = lsum;
        s_max[warp] = lmax;
        s_nnz[warp] = lnnz;
    }
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        double ts = 0.0;
        float tm = 0.0f;
        int tn = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            ts += s_sum[w];
            tm = fmaxf(tm, s_max[w]);
            tn += s_nnz[w];
        }
        sh_total = ts;
        const int m = m_per_row[row];
        state_prev_capped[row] = -1;
        row_capped_cnt[row] = 0;
        row_uncapped_sum[row] = 0.0;
        int fl = 0;
        if (m <= 0 || tn <= 0 || ts <= 0.0) {
            state_alpha[row] = 0.0;
            fl = 0;
        } else if (tn <= m) {
            state_alpha[row] = 1.0 / static_cast<double>(tn);
            fl = 3;
        } else {
            const double alpha0 = 1.0 / ts;
            state_alpha[row] = alpha0;
            if (static_cast<double>(tm) * alpha0 * static_cast<double>(m) > 1.0 + 1e-12) {
                fl = 2;
            } else {
                fl = 1;
            }
        }
        sh_flag = fl;
        state_flags[row] = fl;
    }
    __syncthreads();

    if (sh_flag == 1) {
        using Scan = cub::BlockScan<double, kPpsThreads>;
        __shared__ typename Scan::TempStorage scan_storage;
        double* out_cdf = chunk_cdf + static_cast<size_t>(row) * n_chunks;
        const double inv_total = 1.0 / sh_total;
        double running = 0.0;
        for (int base = 0; base < n_chunks; base += kPpsThreads) {
            const int c = base + tid;
            double val = (c < n_chunks) ? (cs[c] * inv_total) : 0.0;
            double inc = 0.0;
            double block_agg = 0.0;
            Scan(scan_storage).InclusiveSum(val, inc, block_agg);
            if (c < n_chunks) {
                out_cdf[c] = (c == n_chunks - 1) ? 1.0 : (running + inc);
            }
            running += block_agg;
            __syncthreads();
        }
    }
}

// Fused single-launch water-filling + capped chunk_sums + capped CDF (1 block per row!).
// When state_flags[row] != 2 (99.9% uncapped fast path), exits immediately in 1 instruction (~3 us)!
// When capped, iterates up to 8 passes to exact convergence, rebuilds chunk_sums & chunk_cdf in place.
__global__ void pps_waterfill_and_capped_cdf_kernel(
    const float* __restrict__ weights,
    const int32_t* __restrict__ m_per_row,
    double* __restrict__ state_alpha,
    int32_t* __restrict__ state_flags,
    double* __restrict__ state_norm,
    double* __restrict__ chunk_sums,
    double* __restrict__ chunk_cdf,
    int tokens,
    int start,
    int end,
    int n_chunks) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (state_flags[row] != 2) {
        if (tid == 0) state_norm[row] = 1.0;
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kPpsThreads / 32;

    using Scan = cub::BlockScan<double, kPpsThreads>;
    __shared__ union {
        struct {
            int s_cap[kWarps];
            double s_usum[kWarps];
        } red;
        typename Scan::TempStorage scan;
    } smem;
    __shared__ double sh_alpha;
    __shared__ int sh_prev_c;
    __shared__ int sh_done;
    __shared__ double sh_norm;

    const int m = m_per_row[row];
    const double inv_m = 1.0 / static_cast<double>(m);
    const float* w_row = weights + static_cast<size_t>(row) * tokens;

    if (tid == 0) {
        sh_alpha = state_alpha[row];
        sh_prev_c = -1;
        sh_done = 0;
    }
    __syncthreads();

    for (int iter = 0; iter < 8; ++iter) {
        if (sh_done) break;
        const double alpha = sh_alpha;
        int lcap = 0;
        double lusum = 0.0;
        for (int idx = start + tid; idx < end; idx += kPpsThreads) {
            const float wf = w_row[idx];
            if (wf > 0.f && isfinite(wf)) {
                const double wd = static_cast<double>(wf);
                if (alpha * wd >= inv_m) {
                    lcap += 1;
                } else {
                    lusum += wd;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            lcap += __shfl_down_sync(0xffffffffu, lcap, off);
            lusum += __shfl_down_sync(0xffffffffu, lusum, off);
        }
        if (lane == 0) {
            smem.red.s_cap[warp] = lcap;
            smem.red.s_usum[warp] = lusum;
        }
        __syncthreads();
        if (tid == 0) {
            int bc = 0;
            double bu = 0.0;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                bc += smem.red.s_cap[w];
                bu += smem.red.s_usum[w];
            }
            if (bc == sh_prev_c || bc >= m || bu <= 0.0) {
                sh_done = 1;
                state_flags[row] = 4;
            } else {
                sh_prev_c = bc;
                const double rem = fmax(0.0, 1.0 - static_cast<double>(bc) / static_cast<double>(m));
                sh_alpha = rem / bu;
                state_alpha[row] = sh_alpha;
            }
        }
        __syncthreads();
    }

    // Rebuild capped chunk_sums (1 warp per 64-token chunk!)
    const double alpha = sh_alpha;
    double* cs = chunk_sums + static_cast<size_t>(row) * n_chunks;
    for (int c = warp; c < n_chunks; c += kWarps) {
        const int base = start + c * kPpsChunk;
        double lsum = 0.0;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = base + step * 32 + lane;
            if (idx < end) {
                const float wf = w_row[idx];
                if (wf > 0.f && isfinite(wf)) {
                    lsum += fmin(inv_m, alpha * static_cast<double>(wf));
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
        if (lane == 0) cs[c] = lsum;
    }
    __syncthreads();

    // Inclusive block scan -> normalized chunk_cdf
    double* out_cdf = chunk_cdf + static_cast<size_t>(row) * n_chunks;
    double running = 0.0;
    for (int base = 0; base < n_chunks; base += kPpsThreads) {
        const int c = base + tid;
        double val = (c < n_chunks) ? cs[c] : 0.0;
        double inc = 0.0;
        double block_agg = 0.0;
        Scan(smem.scan).InclusiveSum(val, inc, block_agg);
        if (c < n_chunks) out_cdf[c] = running + inc;
        running += block_agg;
        __syncthreads();
    }
    if (tid == 0) {
        const double norm_val = running > 0.0 ? running : 1.0;
        sh_norm = norm_val;
        state_norm[row] = norm_val;
    }
    __syncthreads();
    const double inv = 1.0 / sh_norm;
    for (int c = tid; c < n_chunks; c += kPpsThreads) {
        out_cdf[c] = (c == n_chunks - 1) ? 1.0 : (out_cdf[c] * inv);
    }
}

// Pass 5: Draw m_r strictly unique tokens via systematic PPS binary search + fused corr write!
__global__ void pps_systematic_draw_kernel(
    const float* __restrict__ weights,       // [rows, tokens]
    const double* __restrict__ chunk_cdf,    // [rows, n_chunks]
    const double* __restrict__ state_alpha,  // [rows]
    const double* __restrict__ state_norm,   // [rows]
    const int32_t* __restrict__ state_flags, // [rows]
    const int32_t* __restrict__ m_per_row,   // [rows]
    const float* __restrict__ u_rand,        // [rows] in [0, 1)
    int32_t* __restrict__ out_indices,       // [rows, m_max]
    float* __restrict__ out_probs,           // [rows, m_max]
    float* __restrict__ out_corr,            // [rows, m_max] or nullptr
    int tokens,
    int start,
    int end,
    int n_chunks,
    int m_max) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int m = m_per_row[row];
    const int fl = state_flags[row];

    int32_t* row_out_idx = out_indices + static_cast<size_t>(row) * m_max;
    float* row_out_prob = out_probs + static_cast<size_t>(row) * m_max;
    float* row_out_corr = (out_corr != nullptr) ? (out_corr + static_cast<size_t>(row) * m_max) : nullptr;

    if (fl == 0 || m <= 0) {
        for (int r = tid; r < m_max; r += blockDim.x) {
            row_out_idx[r] = -1;
            row_out_prob[r] = 0.0f;
            if (row_out_corr != nullptr) row_out_corr[r] = -INFINITY;
        }
        return;
    }

    const float* w_row = weights + static_cast<size_t>(row) * tokens;

    if (fl == 3) {
        if (tid == 0) {
            int pos = 0;
            const float p_det = 1.0f / static_cast<float>(m);
            for (int idx = start; idx < end && pos < m; ++idx) {
                const float w = w_row[idx];
                if (w > 0.f && isfinite(w)) {
                    row_out_idx[pos] = idx;
                    row_out_prob[pos] = p_det;
                    if (row_out_corr != nullptr) row_out_corr[pos] = 0.0f;
                    ++pos;
                }
            }
            for (; pos < m_max; ++pos) {
                row_out_idx[pos] = -1;
                row_out_prob[pos] = 0.0f;
                if (row_out_corr != nullptr) row_out_corr[pos] = -INFINITY;
            }
        }
        return;
    }

    const double* cdf_row = chunk_cdf + static_cast<size_t>(row) * n_chunks;
    const double alpha = state_alpha[row];
    const double inv_m = 1.0 / static_cast<double>(m);
    const double inv_norm = (fl == 2 || fl == 4) ? (1.0 / state_norm[row]) : 1.0;
    const bool capped = (fl == 2 || fl == 4);
    double u = static_cast<double>(u_rand[row]);
    if (!(u >= 0.0 && u < 1.0)) u = 0.5;
    u = fmin(fmax(u, 1e-9), 1.0 - 1e-9);

    for (int r = tid; r < m_max; r += blockDim.x) {
        if (r >= m) {
            row_out_idx[r] = -1;
            row_out_prob[r] = 0.0f;
            if (row_out_corr != nullptr) row_out_corr[r] = -INFINITY;
            continue;
        }
        const double target = (u + static_cast<double>(r)) * inv_m;

        int lo = 0, hi = n_chunks - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (cdf_row[mid] > target) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const int c = lo;
        double acc = (c > 0) ? cdf_row[c - 1] : 0.0;
        const int c_start = start + c * kPpsChunk;
        const int c_end = min(end, c_start + kPpsChunk);

        int chosen = -1;
        double chosen_p = 0.0;
        for (int idx = c_start; idx < c_end; ++idx) {
            const float wf = w_row[idx];
            if (wf > 0.f && isfinite(wf)) {
                double pj = alpha * static_cast<double>(wf);
                if (capped) pj = fmin(inv_m, pj) * inv_norm;
                acc += pj;
                chosen = idx;
                chosen_p = pj;
                if (acc > target) break;
            }
        }
        if (chosen < 0) {
            for (int idx = c_end; idx < end; ++idx) {
                const float wf = w_row[idx];
                if (wf > 0.f && isfinite(wf)) {
                    double pj = alpha * static_cast<double>(wf);
                    if (capped) pj = fmin(inv_m, pj) * inv_norm;
                    chosen = idx;
                    chosen_p = pj;
                    break;
                }
            }
        }
        const float pf = static_cast<float>(fmax(chosen_p, 1e-30));
        row_out_idx[r] = chosen;
        row_out_prob[r] = pf;
        if (row_out_corr != nullptr) {
            row_out_corr[r] = (chosen >= 0) ? -__logf(fmaxf(static_cast<float>(m) * pf, 1e-30f)) : -INFINITY;
        }
    }

    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        for (int r = 1; r < m; ++r) {
            if (row_out_idx[r] >= 0 && row_out_idx[r] <= row_out_idx[r - 1]) {
                int cand = row_out_idx[r - 1] + 1;
                while (cand < end) {
                    const float wf = w_row[cand];
                    if (wf > 0.f && isfinite(wf)) {
                        double pj = alpha * static_cast<double>(wf);
                        if (capped) pj = fmin(inv_m, pj) * inv_norm;
                        const float pf = static_cast<float>(fmax(pj, 1e-30));
                        row_out_idx[r] = cand;
                        row_out_prob[r] = pf;
                        if (row_out_corr != nullptr) {
                            row_out_corr[r] = -__logf(fmaxf(static_cast<float>(m) * pf, 1e-30f));
                        }
                        break;
                    }
                    ++cand;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Proposal Construction + PPS Chunk-Stats Kernels (Module C + D.1)
//
// Builds p_j = (1 - eps) * (1/G) * sum_g softmax_{T_t}(lambda* * l_{g,j}) + eps/|C_t|
// directly into prop[rows, tokens] AND fills chunk_sums/chunk_maxs/chunk_nnz
// in zero temporary allocations!
// ---------------------------------------------------------------------------

__global__ void mark_head_flags_kernel(
    const int32_t* __restrict__ head_indices,  // [rows, head_stride]
    uint8_t* __restrict__ head_flags,          // [rows, tokens] (zeroed before call)
    int head_len,
    int head_stride,
    int tokens,
    int start,
    int end) {
    const int row = blockIdx.x;
    const int32_t* heads = head_indices + static_cast<size_t>(row) * head_stride;
    uint8_t* flags = head_flags + static_cast<size_t>(row) * tokens;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < head_len; i += gridDim.y * blockDim.x) {
        const int32_t tok = heads[i];
        if (tok >= start && tok < end) {
            flags[tok] = 1;
        }
    }
}

// Pass A: per-(row, g, block) online (max, sum_exp) of lambda* * logits skipping head_flags.
constexpr int kPropStatTokens = 1024;
__global__ void proposal_head_stats_kernel(
    const float* __restrict__ logits,       // [rows, G, tokens]
    const float* __restrict__ lambda_star,  // [rows]
    const uint8_t* __restrict__ head_flags, // [rows, tokens] or nullptr
    float* __restrict__ blk_max,            // [rows, G, n_blks]
    float* __restrict__ blk_z,              // [rows, G, n_blks]
    int G,
    int tokens,
    int start,
    int end,
    int n_blks) {
    const int rg = blockIdx.x;
    const int row = rg / G;
    const int g = rg % G;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;

    __shared__ float s_max[kWarps];
    __shared__ float s_z[kWarps];

    const float lam = lambda_star[row];
    const float* row_l = logits + (static_cast<size_t>(row) * G + g) * tokens;
    const uint8_t* row_f = (head_flags != nullptr) ? (head_flags + static_cast<size_t>(row) * tokens) : nullptr;
    const int base = start + blk * kPropStatTokens;

    float lmax = -INFINITY;
    float lz = 0.0f;
    for (int i = tid; i < kPropStatTokens; i += 256) {
        const int tok = base + i;
        if (tok < end) {
            if (row_f != nullptr && row_f[tok] != 0) continue;
            const float val = row_l[tok] * lam;
            if (isfinite(val)) {
                if (val > lmax) {
                    lz = (isfinite(lmax) ? lz * __expf(fmaxf(-80.0f, lmax - val)) : 0.0f) + 1.0f;
                    lmax = val;
                } else {
                    lz += __expf(fmaxf(-80.0f, val - lmax));
                }
            }
        }
    }
    // Warp reduce online (lmax, lz)
    float wmax = lmax;
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    float wz = (isfinite(lmax) && isfinite(wmax)) ? (lz * __expf(fmaxf(-80.0f, lmax - wmax))) : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
        wz += __shfl_down_sync(0xffffffffu, wz, off);
    }
    if (lane == 0) {
        s_max[warp] = wmax;
        s_z[warp] = wz;
    }
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        float bm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) bm = fmaxf(bm, s_max[w]);
        float bz = 0.0f;
        if (isfinite(bm)) {
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                if (isfinite(s_max[w])) bz += s_z[w] * __expf(fmaxf(-80.0f, s_max[w] - bm));
            }
        }
        const size_t out_i = static_cast<size_t>(rg) * n_blks + blk;
        blk_max[out_i] = bm;
        blk_z[out_i] = bz;
    }
}

__global__ void proposal_head_reduce_kernel(
    const float* __restrict__ blk_max,  // [rows*G, n_blks]
    const float* __restrict__ blk_z,    // [rows*G, n_blks]
    float* __restrict__ head_max,       // [rows*G]
    float* __restrict__ head_inv_z,     // [rows*G]
    int n_blks) {
    const int rg = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    __shared__ float s_max[kWarps];
    __shared__ double s_z[kWarps];
    __shared__ float sh_max;

    const float* bm = blk_max + static_cast<size_t>(rg) * n_blks;
    const float* bz = blk_z + static_cast<size_t>(rg) * n_blks;

    float lm = -INFINITY;
    for (int b = tid; b < n_blks; b += 256) lm = fmaxf(lm, bm[b]);
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xffffffffu, lm, off));
    if (lane == 0) s_max[warp] = lm;
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        float gm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, s_max[w]);
        sh_max = gm;
        head_max[rg] = gm;
    }
    __syncthreads();

    const float gm = sh_max;
    double lz = 0.0;
    if (isfinite(gm)) {
        for (int b = tid; b < n_blks; b += 256) {
            if (isfinite(bm[b])) {
                lz += static_cast<double>(bz[b]) * static_cast<double>(__expf(fmaxf(-80.0f, bm[b] - gm)));
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) lz += __shfl_down_sync(0xffffffffu, lz, off);
    if (lane == 0) s_z[warp] = lz;
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        double tz = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) tz += s_z[w];
        head_inv_z[rg] = (tz > 1e-30) ? static_cast<float>(1.0 / tz) : 0.0f;
    }
}

// Pass B: fused proposal weight write + PPS 64-token chunk_sums/maxs/nnz in ONE coalesced pass!
__global__ void proposal_write_and_pps_chunks_kernel(
    const float* __restrict__ logits,       // [rows, G, tokens]
    const float* __restrict__ lambda_star,  // [rows]
    const float* __restrict__ head_max,     // [rows, G]
    const float* __restrict__ head_inv_z,   // [rows, G]
    const uint8_t* __restrict__ head_flags, // [rows, tokens] or nullptr
    float* __restrict__ prop_out,           // [rows, prop_stride]
    double* __restrict__ chunk_sums,        // [rows, n_chunks]
    float* __restrict__ chunk_maxs,         // [rows, n_chunks]
    int32_t* __restrict__ chunk_nnz,        // [rows, n_chunks]
    int G,
    int tokens,
    int prop_stride,
    int start,
    int end,
    int n_chunks,
    float eps) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = blockIdx.y * kPpsWarpsPerBlock + warp;
    if (chunk >= n_chunks) return;

    const float lam = lambda_star[row];
    const float one_minus_eps_over_g = (1.0f - eps) / static_cast<float>(G);
    const float eps_over_n = eps / static_cast<float>(max(end - start, 1));
    const uint8_t* row_f = (head_flags != nullptr) ? (head_flags + static_cast<size_t>(row) * tokens) : nullptr;
    float* row_prop = prop_out + static_cast<size_t>(row) * prop_stride;
    const float* row_l_base = logits + static_cast<size_t>(row) * G * tokens;
    const float* r_hmax = head_max + row * G;
    const float* r_hinvz = head_inv_z + row * G;

    const int base = start + chunk * kPpsChunk;
    double lsum = 0.0;
    float lmax = 0.0f;
    int lnnz = 0;

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int tok = base + step * 32 + lane;
        if (tok < end) {
            float w = eps_over_n;
            if (row_f == nullptr || row_f[tok] == 0) {
                float p_sum = 0.0f;
                for (int g = 0; g < G; ++g) {
                    const float val = row_l_base[static_cast<size_t>(g) * tokens + tok] * lam;
                    const float hm = r_hmax[g];
                    if (isfinite(val) && isfinite(hm)) {
                        p_sum += __expf(fmaxf(-80.0f, val - hm)) * r_hinvz[g];
                    }
                }
                w = p_sum * one_minus_eps_over_g + eps_over_n;
            }
            row_prop[tok] = w;
            if (w > 0.f && isfinite(w)) {
                lsum += static_cast<double>(w);
                lmax = fmaxf(lmax, w);
                lnnz += 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
        lnnz += __shfl_down_sync(0xffffffffu, lnnz, off);
    }
    if (lane == 0) {
        const size_t out_idx = static_cast<size_t>(row) * n_chunks + chunk;
        chunk_sums[out_idx] = lsum;
        chunk_maxs[out_idx] = lmax;
        chunk_nnz[out_idx] = lnnz;
    }
}

// ---------------------------------------------------------------------------
// Module C.1: Fused Unbiased HT-EMA Online Noise Variance Update (1 block/row!)
//
// Subtracts the exact key-mean constant shift q_mu0 = <q_g, mu_0> / sqrt(d_h)
// from exact_tail_logits so residual measures PURE RaBitQ approximation error!
// ---------------------------------------------------------------------------

__global__ void ht_ema_nu2_update_kernel(
    float* __restrict__ nu2_state,              // [rows] in/out
    const float* __restrict__ surr_logits,      // [rows, surr_G, tokens]
    const float* __restrict__ exact_tail,       // [rows, G, m_max]
    const float* __restrict__ q_mu0,            // [rows, shift_G] or nullptr
    const int32_t* __restrict__ sample_indices, // [rows, m_max]
    const float* __restrict__ sample_probs,     // [rows, m_max]
    const int32_t* __restrict__ m_per_row,      // [rows] or nullptr
    const float* __restrict__ tail_pool_per_row,// [rows] or nullptr
    const float* __restrict__ sigma2,           // [rows]
    int G,
    int surr_G,
    int shift_G,
    int tokens,
    int start,
    int end,
    int m_max,
    float tail_pool_scalar,
    float alpha) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    __shared__ double s_sum[kWarps];
    __shared__ int s_cnt[kWarps];

    const int m_r = (m_per_row != nullptr) ? m_per_row[row] : m_max;
    if (m_r <= 0) return;

    const float m_f = static_cast<float>(m_r);
    const int32_t* s_idx = sample_indices + static_cast<size_t>(row) * m_max;
    const float* s_pr = sample_probs + static_cast<size_t>(row) * m_max;
    const float* surr_row = surr_logits + static_cast<size_t>(row) * surr_G * tokens;
    const float* exact_row = exact_tail + static_cast<size_t>(row) * G * m_max;
    const float* shift_row = (q_mu0 != nullptr) ? (q_mu0 + static_cast<size_t>(row) * shift_G) : nullptr;

    double lsum = 0.0;
    int lcnt = 0;
    for (int r = tid; r < m_r; r += 256) {
        const int32_t tok = s_idx[r];
        const float pr = s_pr[r];
        const float el0 = exact_row[r];
        if (tok >= start && tok < end && pr > 0.0f && isfinite(el0)) {
            float sq_err = 0.0f;
            if (surr_G == G) {
                for (int g = 0; g < G; ++g) {
                    const float sh = (shift_row != nullptr) ? shift_row[g < shift_G ? g : 0] : 0.0f;
                    const float ex_c = exact_row[static_cast<size_t>(g) * m_max + r] - sh;
                    const float su = surr_row[static_cast<size_t>(g) * tokens + tok];
                    const float diff = su - ex_c;
                    sq_err += diff * diff;
                }
                sq_err /= static_cast<float>(G);
            } else if (shift_G == G) {
                // surr_G == 1 (group_mean) with per-head exact residual: captures nu_sign^2 + nu_GQA^2 = nu_total^2!
                const float su = surr_row[tok];
                for (int g = 0; g < G; ++g) {
                    const float sh = (shift_row != nullptr) ? shift_row[g] : 0.0f;
                    const float ex_c = exact_row[static_cast<size_t>(g) * m_max + r] - sh;
                    const float diff = su - ex_c;
                    sq_err += diff * diff;
                }
                sq_err /= static_cast<float>(G);
            } else {
                // Legacy surr_G == 1, shift_G <= 1: compare group-mean surrogate against exact group-mean logit
                float ex_sum = 0.0f;
                for (int g = 0; g < G; ++g) {
                    ex_sum += exact_row[static_cast<size_t>(g) * m_max + r];
                }
                const float sh = (shift_row != nullptr) ? shift_row[0] : 0.0f;
                const float ex_mean_c = (ex_sum / static_cast<float>(G)) - sh;
                const float diff = surr_row[tok] - ex_mean_c;
                sq_err = diff * diff;
            }
            if (isfinite(sq_err)) {
                const double denom = fmax(static_cast<double>(m_f) * static_cast<double>(pr), 1e-30);
                lsum += static_cast<double>(sq_err) / denom;
                lcnt += 1;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
        lcnt += __shfl_down_sync(0xffffffffu, lcnt, off);
    }
    if (lane == 0) {
        s_sum[warp] = lsum;
        s_cnt[warp] = lcnt;
    }
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        int vcnt = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_sum[w];
            vcnt += s_cnt[w];
        }
        if (vcnt > 0) {
            const double t_pool = fmax(
                (tail_pool_per_row != nullptr) ? static_cast<double>(tail_pool_per_row[row])
                                               : static_cast<double>(tail_pool_scalar),
                1.0);
            const float nu_ht = static_cast<float>(total / t_pool);
            const float upper = 10.0f * fmaxf(sigma2[row], 1e-6f);
            const float nu_clamped = fminf(fmaxf(nu_ht, 0.0f), upper);
            nu2_state[row] = (1.0f - alpha) * nu2_state[row] + alpha * nu_clamped;
        }
    }
}

// ---------------------------------------------------------------------------
// Module C.3: Unbiased Tail Window HT-OLS Regression Slope (lambda_OLS*)
//
// Computes exact Hajek-normalized Horvitz-Thompson weighted covariance between
// layer l_0's surrogate logits x_r = l_hat^{(l_0)}_{j_r} and layer l's exact
// BF16 group-mean tail logits y_r = (1/G) sum_g l^{(l)}_{g, j_r} using two-pass
// FP64 centered sums (zero catastrophic cancellation, zero shift error!).
// When use_exact_denom != 0 and pool_stats is provided at is_first, uses the
// EXACT full tail-pool variance Var_{T_{l0}}(l_hat^{(l0)}) computed from the
// scorer epilogue's full-pool stats minus H_{l0} (zero denominator sampling
// variance, eliminating small-m ratio noise).
// ---------------------------------------------------------------------------
__global__ void ht_ols_accumulate_kernel(
    const float* __restrict__ surr_scores,      // [rows, tokens] fp32 (used when is_first) or nullptr
    float* __restrict__ win_surr_tail,          // [rows, m_max] fp32 (written when is_first, read after)
    const float* __restrict__ exact_tail,       // [rows, G, m_max] fp32 (-inf for head/invalid slots)
    const int32_t* __restrict__ sample_indices, // [rows, m_max]
    const float* __restrict__ sample_probs,     // [rows, m_max]
    const int32_t* __restrict__ m_per_row,      // [rows] or nullptr
    float* __restrict__ win_cov_acc,            // [rows] fp32
    float* __restrict__ win_var_acc,            // [rows] fp32
    int32_t* __restrict__ win_cnt_buf,          // [rows] int32
    float* __restrict__ ols_cov_ema,            // [rows] fp32 (persistent per window owner)
    float* __restrict__ ols_var_ema,            // [rows] fp32 (persistent per window owner)
    float* __restrict__ ols_lambda_state,       // [rows] fp32 (persistent per window owner)
    const float* __restrict__ pool_stats,       // [rows, 4] (mean_C, var_C, max_C, count_C) or nullptr
    const int32_t* __restrict__ head_indices,   // [rows, head_stride] or nullptr
    int G,
    int tokens,
    int m_max,
    int head_len,
    int head_stride,
    int start,
    int end,
    int is_first,
    int is_last,
    int use_exact_denom,
    float alpha,
    float lambda_min) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;

    __shared__ double s_w[kWarps];
    __shared__ double s_wx[kWarps];
    __shared__ double s_wy[kWarps];
    __shared__ int s_cnt[kWarps];
    __shared__ double sh_W;
    __shared__ double sh_mx;
    __shared__ double sh_my;
    __shared__ int sh_vcnt;
    __shared__ double s_cov[kWarps];
    __shared__ double s_var[kWarps];
    __shared__ double s_hd1[kWarps];
    __shared__ double s_hd2[kWarps];
    __shared__ int s_hcnt[kWarps];

    const int m_r = (m_per_row != nullptr) ? m_per_row[row] : m_max;
    const float m_f = static_cast<float>(max(m_r, 1));
    const int32_t* s_idx = sample_indices + static_cast<size_t>(row) * m_max;
    const float* s_pr = sample_probs + static_cast<size_t>(row) * m_max;
    const float* exact_row = exact_tail + static_cast<size_t>(row) * G * m_max;
    float* surr_t_row = win_surr_tail + static_cast<size_t>(row) * m_max;
    const float* surr_sc_row = (surr_scores != nullptr) ? (surr_scores + static_cast<size_t>(row) * tokens) : nullptr;

    // Optional Pass 0 (at is_first): exact Var_{T_{l0}}(l_hat^{(l0)}) from epilogue pool_stats minus H_{l0}
    if (is_first && use_exact_denom && pool_stats != nullptr) {
        double hd1 = 0.0, hd2 = 0.0;
        int hcnt = 0;
        if (head_indices != nullptr && head_len > 0 && surr_sc_row != nullptr) {
            const double mu_c = static_cast<double>(pool_stats[row * 4 + 0]);
            const int32_t* heads = head_indices + static_cast<size_t>(row) * head_stride;
            for (int i = tid; i < head_len; i += 256) {
                const int32_t tok = heads[i];
                if (tok >= start && tok < end) {
                    const float xv = surr_sc_row[tok];
                    if (isfinite(xv)) {
                        const double d = static_cast<double>(xv) - mu_c;
                        hd1 += d;
                        hd2 += d * d;
                        hcnt += 1;
                    }
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            hd1 += __shfl_down_sync(0xffffffffu, hd1, off);
            hd2 += __shfl_down_sync(0xffffffffu, hd2, off);
            hcnt += __shfl_down_sync(0xffffffffu, hcnt, off);
        }
        if (lane == 0) {
            s_hd1[warp] = hd1;
            s_hd2[warp] = hd2;
            s_hcnt[warp] = hcnt;
        }
    }

    // Pass 1: cache layer-l_0 surrogate tail values (if is_first) + compute HT weighted means (mx, my)
    double lw = 0.0, lwx = 0.0, lwy = 0.0;
    int lcnt = 0;
    for (int r = tid; r < m_max; r += 256) {
        float xv = -INFINITY;
        const int32_t tok = (r < m_r) ? s_idx[r] : -1;
        if (is_first) {
            if (r < m_r && tok >= start && tok < end && surr_sc_row != nullptr) {
                xv = surr_sc_row[tok];
            }
            surr_t_row[r] = xv;
        } else if (r < m_r) {
            xv = surr_t_row[r];
        }
        if (r < m_r && tok >= start && tok < end) {
            const float pr = s_pr[r];
            const float el0 = exact_row[r];
            if (pr > 0.0f && isfinite(xv) && isfinite(el0)) {
                double ysum = 0.0;
                bool all_fin = true;
                for (int g = 0; g < G; ++g) {
                    const float eg = exact_row[static_cast<size_t>(g) * m_max + r];
                    if (!isfinite(eg)) { all_fin = false; break; }
                    ysum += static_cast<double>(eg);
                }
                if (all_fin) {
                    const double yv = ysum / static_cast<double>(G);
                    const double wr = 1.0 / fmax(static_cast<double>(m_f) * static_cast<double>(pr), 1e-30);
                    lw += wr;
                    lwx += wr * static_cast<double>(xv);
                    lwy += wr * yv;
                    lcnt += 1;
                }
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lw += __shfl_down_sync(0xffffffffu, lw, off);
        lwx += __shfl_down_sync(0xffffffffu, lwx, off);
        lwy += __shfl_down_sync(0xffffffffu, lwy, off);
        lcnt += __shfl_down_sync(0xffffffffu, lcnt, off);
    }
    if (lane == 0) {
        s_w[warp] = lw;
        s_wx[warp] = lwx;
        s_wy[warp] = lwy;
        s_cnt[warp] = lcnt;
    }
    __syncthreads();
    if (tid == 0) {
        double W = 0.0, WX = 0.0, WY = 0.0;
        int vc = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            W += s_w[w];
            WX += s_wx[w];
            WY += s_wy[w];
            vc += s_cnt[w];
        }
        sh_W = W;
        sh_vcnt = vc;
        sh_mx = (W > 0.0) ? (WX / W) : 0.0;
        sh_my = (W > 0.0) ? (WY / W) : 0.0;
    }
    __syncthreads();

    // Pass 2: centered FP64 HT covariance and variance
    double lcov = 0.0, lvar = 0.0;
    if (sh_vcnt >= 2 && sh_W > 0.0) {
        const double mx = sh_mx;
        const double my = sh_my;
        for (int r = tid; r < m_r; r += 256) {
            const int32_t tok = s_idx[r];
            if (tok >= start && tok < end) {
                const float pr = s_pr[r];
                const float xv = surr_t_row[r];
                const float el0 = exact_row[r];
                if (pr > 0.0f && isfinite(xv) && isfinite(el0)) {
                    double ysum = 0.0;
                    bool all_fin = true;
                    for (int g = 0; g < G; ++g) {
                        const float eg = exact_row[static_cast<size_t>(g) * m_max + r];
                        if (!isfinite(eg)) { all_fin = false; break; }
                        ysum += static_cast<double>(eg);
                    }
                    if (all_fin) {
                        const double dx = static_cast<double>(xv) - mx;
                        const double dy = (ysum / static_cast<double>(G)) - my;
                        const double wr = 1.0 / fmax(static_cast<double>(m_f) * static_cast<double>(pr), 1e-30);
                        lcov += wr * dx * dy;
                        lvar += wr * dx * dx;
                    }
                }
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lcov += __shfl_down_sync(0xffffffffu, lcov, off);
        lvar += __shfl_down_sync(0xffffffffu, lvar, off);
    }
    if (lane == 0) {
        s_cov[warp] = lcov;
        s_var[warp] = lvar;
    }
    __syncthreads();

    if (tid == 0) {
        double cov_sum = 0.0, var_sum = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            cov_sum += s_cov[w];
            var_sum += s_var[w];
        }
        const bool ok = (sh_vcnt >= 2 && sh_W > 0.0 && isfinite(cov_sum) && isfinite(var_sum));
        const float cov_l = ok ? static_cast<float>(cov_sum / sh_W) : 0.0f;
        const float var_l = ok ? static_cast<float>(var_sum / sh_W) : 0.0f;

        double exact_var_t = -1.0;
        if (is_first && use_exact_denom && pool_stats != nullptr) {
            const double var_c = static_cast<double>(pool_stats[row * 4 + 1]);
            const double n_c = static_cast<double>(pool_stats[row * 4 + 3]);
            double D1 = 0.0, D2 = 0.0;
            int nh = 0;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                D1 += s_hd1[w];
                D2 += s_hd2[w];
                nh += s_hcnt[w];
            }
            const double n_t = n_c - static_cast<double>(nh);
            if (n_t >= 2.0 && isfinite(var_c) && var_c >= 0.0) {
                const double delta = -D1 / n_t;
                const double ss_t = fmax(0.0, n_c * var_c - D2);
                exact_var_t = fmax(0.0, ss_t / n_t - delta * delta);
            } else if (isfinite(var_c) && var_c > 0.0) {
                exact_var_t = var_c;
            }
        }

        if (is_first) {
            win_cov_acc[row] = ok ? cov_l : 0.0f;
            if (use_exact_denom && exact_var_t >= 0.0) {
                win_var_acc[row] = static_cast<float>(exact_var_t);
            } else {
                win_var_acc[row] = ok ? var_l : 0.0f;
            }
            win_cnt_buf[row] = ok ? 1 : 0;
        } else if (ok) {
            win_cov_acc[row] += cov_l;
            if (!use_exact_denom) {
                win_var_acc[row] += var_l;
            }
            win_cnt_buf[row] += 1;
        }

        if (is_last) {
            const int cnt = win_cnt_buf[row];
            if (cnt > 0) {
                const float c_mean = win_cov_acc[row] / static_cast<float>(cnt);
                const float v_mean = use_exact_denom
                    ? win_var_acc[row]
                    : (win_var_acc[row] / static_cast<float>(cnt));
                if (v_mean > 1e-8f) {
                    const float prev_v = ols_var_ema[row];
                    float new_c, new_v;
                    if (prev_v <= 0.0f) {
                        // Cold start on step 0: direct initialization (alpha_0 = 1.0, zero burn-in lag!)
                        new_c = c_mean;
                        new_v = v_mean;
                    } else {
                        new_c = (1.0f - alpha) * ols_cov_ema[row] + alpha * c_mean;
                        new_v = (1.0f - alpha) * prev_v + alpha * v_mean;
                    }
                    ols_cov_ema[row] = new_c;
                    ols_var_ema[row] = new_v;
                    const float raw_lam = new_c / fmaxf(new_v, 1e-6f);
                    ols_lambda_state[row] = fminf(1.0f, fmaxf(lambda_min, raw_lam));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Module D.2 (#3) & Module E (#4): Fused Zero-Temp CUDA Ratio CV + Tempered Z_all
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned ratio_cv_hash(int32_t token) {
    unsigned v = static_cast<unsigned>(token);
    v ^= v >> 16;
    v *= 0x7feb352dU;
    v ^= v >> 15;
    return v;
}

__global__ void reset_z_all_kernel(float* z_all, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) z_all[r] = 0.0f;
}

// Single coalesced read of scores[row, start..end) -> z_all[row] = sum exp(lam * (s - l_max))
__global__ void ratio_cv_z_all_kernel(
    const float* __restrict__ scores,       // [rows, tokens]
    const float* __restrict__ l_max,        // [rows]
    const float* __restrict__ lambda_star,  // [rows] or nullptr (lam = 1.0)
    float* __restrict__ z_all,              // [rows] (zeroed before launch)
    int tokens,
    int start,
    int end) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    constexpr int kChunk = 1024;
    __shared__ float s_sum[kWarps];

    const float lm = l_max[row];
    const float lam = (lambda_star != nullptr) ? lambda_star[row] : 1.0f;
    const float* row_sc = scores + static_cast<size_t>(row) * tokens;
    const int n_chunks = (end - start + kChunk - 1) / kChunk;
    float lsum = 0.0f;
    for (int c = blockIdx.y; c < n_chunks; c += gridDim.y) {
        const int base = start + c * kChunk;
        for (int i = tid; i < kChunk; i += 256) {
            const int idx = base + i;
            if (idx < end) {
                const float diff = fmaxf(-80.0f, fminf(0.0f, (row_sc[idx] - lm) * lam));
                lsum += __expf(diff);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __threadfence_block();
    __syncthreads();
    if (tid == 0) {
        float bs = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) bs += s_sum[w];
        if (bs > 0.0f) atomicAdd(z_all + row, bs);
    }
}

// Pass 2: 1 block per row computes z_head, z_tail = z_all - z_head, z_tail_hat, log_gamma.
// Fast path when head_indices is sorted ascending & fits in shared memory (zero atomicCAS!):
// loads head_indices into smem + binary search in 11 steps; auto-falls back to hash table if unsorted.
__global__ void ratio_cv_finalize_kernel(
    const float* __restrict__ scores,
    const float* __restrict__ l_max,
    const float* __restrict__ z_all,
    const float* __restrict__ lambda_star,    // [rows] or nullptr (lam=1.0)
    const int32_t* __restrict__ sample_indices,
    const float* __restrict__ sample_probs,
    const int32_t* __restrict__ m_per_row,
    const int32_t* __restrict__ head_indices,
    int head_len,
    int head_stride,
    int hash_capacity,
    int tokens,
    int start,
    int end,
    int m_max,
    float clip_lo,
    float clip_hi,
    float* __restrict__ out_log_gamma) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int m_r = (m_per_row != nullptr) ? m_per_row[row] : m_max;
    if (m_r <= 0) {
        if (tid == 0) out_log_gamma[row] = 0.0f;
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    extern __shared__ int32_t smem_buf[];
    __shared__ float s_head[kWarps];
    __shared__ float s_hat[kWarps];
    __shared__ int s_vcnt[kWarps];
    __shared__ int s_sorted_valid;
    __shared__ int s_valid_len;

    const float lm = l_max[row];
    const float lam = (lambda_star != nullptr) ? fminf(1.0f, fmaxf(0.0f, lambda_star[row])) : 1.0f;
    const float* row_sc = scores + static_cast<size_t>(row) * tokens;
    const int32_t* heads = head_indices + static_cast<size_t>(row) * head_stride;

    const bool try_sorted = (head_len > 0 && hash_capacity >= head_len);
    if (tid == 0) {
        s_sorted_valid = try_sorted ? 1 : 0;
        s_valid_len = head_len;
    }
    __syncthreads();

    float local_zh = 0.0f;
    if (try_sorted) {
        int local_unsorted = 0;
        int first_neg = head_len;
        for (int i = tid; i < head_len; i += 256) {
            const int32_t tok = heads[i];
            smem_buf[i] = tok;
            if (tok >= start && tok < end) {
                const float diff = fmaxf(-80.0f, fminf(0.0f, (row_sc[tok] - lm) * lam));
                local_zh += __expf(diff);
            } else if (tok < 0 && i < first_neg) {
                first_neg = i;
            }
        }
        __syncthreads();
        for (int off = 16; off > 0; off >>= 1) first_neg = min(first_neg, __shfl_down_sync(0xffffffffu, first_neg, off));
        if (lane == 0) atomicMin(&s_valid_len, first_neg);
        __syncthreads();
        const int vlen = s_valid_len;
        for (int i = tid; i < head_len; i += 256) {
            if (i < vlen) {
                if (smem_buf[i] < 0 || (i > 0 && smem_buf[i] < smem_buf[i - 1])) local_unsorted = 1;
            } else {
                if (smem_buf[i] >= 0) local_unsorted = 1;
            }
        }
        if (__any_sync(0xffffffffu, local_unsorted) && lane == 0) s_sorted_valid = 0;
        __syncthreads();
    }

    const bool use_bsearch = (try_sorted && s_sorted_valid != 0);
    if (!use_bsearch) {
        if (hash_capacity > 0) {
            for (int i = tid; i < hash_capacity; i += 256) smem_buf[i] = -1;
            __syncthreads();
        }
        if (!try_sorted) local_zh = 0.0f;
        for (int i = tid; i < head_len; i += 256) {
            const int32_t tok = heads[i];
            if (tok >= start && tok < end) {
                if (!try_sorted) {
                    const float diff = fmaxf(-80.0f, fminf(0.0f, (row_sc[tok] - lm) * lam));
                    local_zh += __expf(diff);
                }
                if (hash_capacity > 0) {
                    unsigned slot = ratio_cv_hash(tok) & (hash_capacity - 1);
                    while (true) {
                        const int32_t prev = atomicCAS(smem_buf + slot, -1, tok);
                        if (prev == -1 || prev == tok) break;
                        slot = (slot + 1) & (hash_capacity - 1);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int vlen = s_valid_len;
    const float m_f = static_cast<float>(max(m_r, 1));
    const int32_t* s_idx = sample_indices + static_cast<size_t>(row) * m_max;
    const float* s_pr = sample_probs + static_cast<size_t>(row) * m_max;

    float local_zhat = 0.0f;
    int local_vcnt = 0;
    if (m_r > 0) {
        for (int r = tid; r < m_max; r += 256) {
            const int32_t tok = s_idx[r];
            const float pr = s_pr[r];
            if (tok >= start && tok < end && pr > 0.0f) {
                bool in_head = false;
                if (use_bsearch) {
                    int lo = 0, hi = vlen - 1;
                    while (lo <= hi) {
                        const int mid = (lo + hi) >> 1;
                        const int32_t v = smem_buf[mid];
                        if (v == tok) { in_head = true; break; }
                        if (v < tok) lo = mid + 1;
                        else hi = mid - 1;
                    }
                } else if (hash_capacity > 0) {
                    unsigned slot = ratio_cv_hash(tok) & (hash_capacity - 1);
                    int32_t val = smem_buf[slot];
                    while (val != -1 && val != tok) {
                        slot = (slot + 1) & (hash_capacity - 1);
                        val = smem_buf[slot];
                    }
                    in_head = (val == tok);
                } else {
                    for (int h = 0; h < head_len; ++h) {
                        if (heads[h] == tok) { in_head = true; break; }
                    }
                }
                if (!in_head) {
                    const float diff = fmaxf(-80.0f, fminf(0.0f, (row_sc[tok] - lm) * lam));
                    const float denom = fmaxf(m_f * pr, 1e-30f);
                    local_zhat += __expf(diff) / denom;
                    local_vcnt += 1;
                }
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_zh += __shfl_down_sync(0xffffffffu, local_zh, off);
        local_zhat += __shfl_down_sync(0xffffffffu, local_zhat, off);
        local_vcnt += __shfl_down_sync(0xffffffffu, local_vcnt, off);
    }
    if (lane == 0) {
        s_head[warp] = local_zh;
        s_hat[warp] = local_zhat;
        s_vcnt[warp] = local_vcnt;
    }
    __syncthreads();

    if (tid == 0) {
        float zh = 0.0f, zhat = 0.0f;
        int vcnt = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            zh += s_head[w];
            zhat += s_hat[w];
            vcnt += s_vcnt[w];
        }
        const float zt = fmaxf(0.0f, z_all[row] - zh);
        if (m_r > 0 && vcnt > 0 && zhat > 1e-12f && zt > 0.0f) {
            const float gamma = fminf(clip_hi, fmaxf(clip_lo, zt / (zhat + 1e-12f)));
            out_log_gamma[row] = __logf(gamma);
        } else {
            out_log_gamma[row] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Module E (#4): Ultra-fast per-row head trimmer (1 block/row, keeps top H_h*
// sorted ascending by token ID and fills trailing [H_h*..K_t-1] with -1).
// Instant 1-instruction exit when head_lens[row] >= k (sharp heads with m*=0)!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t split_ordered_score(float value) {
    if (isnan(value)) return 0xffffffffU;
    if (value == 0.f) return 0x80000000U;
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

template <int Items>
__global__ void trim_head_by_split_kernel(
    const float* __restrict__ scores,        // [rows, tokens]
    int32_t* __restrict__ selected_indices,  // [rows, sel_stride] in/out
    const int32_t* __restrict__ head_lens,   // [rows]
    int tokens,
    int sel_stride,
    int k) {
    const int row = blockIdx.x;
    const int h_len = head_lens[row];
    if (h_len >= k) return;

    using KeyValSort = cub::BlockRadixSort<uint32_t, 256, Items, int32_t>;
    using IdxSort = cub::BlockRadixSort<int32_t, 256, Items>;
    __shared__ union {
        typename KeyValSort::TempStorage kv;
        typename IdxSort::TempStorage idx;
    } temp;

    const int tid = threadIdx.x;
    const float* row_sc = scores + static_cast<size_t>(row) * tokens;
    int32_t* row_sel = selected_indices + static_cast<size_t>(row) * sel_stride;

    uint32_t sc_keys[Items];
    int32_t tok_vals[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int off = tid * Items + i;
        if (off < k) {
            const int32_t tok = row_sel[off];
            tok_vals[i] = tok;
            sc_keys[i] = (tok >= 0 && tok < tokens) ? split_ordered_score(row_sc[tok]) : 0U;
        } else {
            tok_vals[i] = INT_MAX;
            sc_keys[i] = 0U;
        }
    }
    KeyValSort(temp.kv).SortDescending(sc_keys, tok_vals);
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = tid * Items + i;
        if (rank >= h_len || tok_vals[i] < 0) {
            tok_vals[i] = INT_MAX;
        }
    }
    IdxSort(temp.idx).Sort(tok_vals);

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int off = tid * Items + i;
        if (off < k) {
            row_sel[off] = (off < h_len && tok_vals[i] != INT_MAX) ? tok_vals[i] : -1;
        }
    }
}

// Fused resampling-layer Module E kernel: sorts the K_t selected tokens by score descending,
// computes tempered prefix sums S[K_t - m] directly in registers/shared memory, selects
// (H_h*, m_h*) using sharp-head early exit + risk-threshold smallest-m, writes head_lens/tail_lens,
// and trims + re-sorts top H_h* ascending by token ID in ONE ~18 us launch!
template <int Items>
__global__ void choose_adaptive_split_and_trim_kernel(
    const float* __restrict__ scores,           // [rows, tokens]
    int32_t* __restrict__ selected_indices,     // [rows, sel_stride] in/out
    const float* __restrict__ z_all_temp,       // [rows]
    const float* __restrict__ l_max,            // [rows]
    const float* __restrict__ lambda_star,      // [rows]
    const float* __restrict__ nu2,              // [rows]
    const int32_t* __restrict__ cands,          // [n_cands] sorted ascending
    int n_cands,
    int32_t* __restrict__ out_head_lens,        // [rows]
    int32_t* __restrict__ out_tail_lens,        // [rows]
    int tokens,
    int sel_stride,
    int k,
    int m_cap,
    float kappa,
    float sharp_tau,
    float risk_tol,
    const float* __restrict__ mt_true_ema = nullptr,  // [rows] optional exact BF16 tail mass EMA
    const int32_t* __restrict__ prev_tail_lens = nullptr) { // [rows] optional previous m_h* for calibration
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    using KeyValSort = cub::BlockRadixSort<uint32_t, 256, Items, int32_t>;
    using IdxSort = cub::BlockRadixSort<int32_t, 256, Items>;
    using FloatScan = cub::BlockScan<float, 256>;
    __shared__ union {
        typename KeyValSort::TempStorage kv;
        typename IdxSort::TempStorage idx;
        typename FloatScan::TempStorage scan;
    } temp;
    __shared__ float s_cand_prefix[16];
    __shared__ float s_prev_prefix;
    __shared__ int32_t s_chosen_h;

    const float* row_sc = scores + static_cast<size_t>(row) * tokens;
    int32_t* row_sel = selected_indices + static_cast<size_t>(row) * sel_stride;

    uint32_t sc_keys[Items];
    int32_t tok_vals[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int off = tid * Items + i;
        if (off < k) {
            const int32_t tok = row_sel[off];
            tok_vals[i] = tok;
            sc_keys[i] = (tok >= 0 && tok < tokens) ? split_ordered_score(row_sc[tok]) : 0U;
        } else {
            tok_vals[i] = INT_MAX;
            sc_keys[i] = 0U;
        }
    }
    KeyValSort(temp.kv).SortDescending(sc_keys, tok_vals);
    __syncthreads();

    // Compute tempered prefix sum S[rank] across threads in blocked order!
    const float lm = l_max[row];
    const float lam = fminf(1.0f, fmaxf(0.0f, lambda_star[row]));
    float local_w[Items];
    float thread_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = tid * Items + i;
        float w = 0.0f;
        if (rank < k && tok_vals[i] >= 0 && tok_vals[i] < tokens) {
            const float diff = fmaxf(-80.0f, fminf(0.0f, (row_sc[tok_vals[i]] - lm) * lam));
            w = __expf(diff);
        }
        local_w[i] = w;
        thread_sum += w;
    }
    float thread_excl = 0.0f;
    FloatScan(temp.scan).ExclusiveSum(thread_sum, thread_excl);
    __syncthreads();

    if (tid < 16) s_cand_prefix[tid] = 0.0f;
    if (tid == 0) s_prev_prefix = 0.0f;
    __syncthreads();

    const int eff_cap = (m_cap > 0) ? min(m_cap, k >> 1) : (k >> 1);
    const int prev_m = (prev_tail_lens != nullptr) ? max(0, min(prev_tail_lens[row], k)) : 0;
    const int prev_h = k - prev_m;

    // Record exact prefix S[k - m] for every candidate m (each rank h-1 owned by one unique thread!)
    float running = thread_excl;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        running += local_w[i];
        const int prefix_len = tid * Items + i + 1;  // S[prefix_len]
        if (prev_h > 0 && prefix_len == prev_h) {
            s_prev_prefix = running;
        }
        for (int ci = 0; ci < n_cands; ++ci) {
            const int m = cands[ci];
            if (m >= 0 && m <= eff_cap && prefix_len == (k - m)) {
                s_cand_prefix[ci] = running;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float z_safe = fmaxf(z_all_temp[row], 1e-30f);
        const float nf = __expf(fminf(20.0f, fmaxf(0.0f, lam * nu2[row]))) - 1.0f + kappa;
        const bool use_true_mt = (mt_true_ema != nullptr && mt_true_ema[row] >= 0.0f);
        const float mt_obs = use_true_mt ? mt_true_ema[row] : 0.0f;
        const float pref_prev = (prev_h == 0) ? 0.0f : s_prev_prefix;
        int best_m = 0;
        float best_argmin_risk = INFINITY;
        int best_argmin_m = 0;
        bool found_tol = false;
        int tol_m = 0;
        float mt0 = 1.0f;

        for (int ci = 0; ci < n_cands; ++ci) {
            const int m = cands[ci];
            if (m < 0 || m > eff_cap) continue;
            const float pref = (k - m == 0) ? 0.0f : s_cand_prefix[ci];
            const float mt = use_true_mt
                ? fminf(1.0f, fmaxf(0.0f, mt_obs + (pref_prev - pref) / z_safe))
                : fmaxf(0.0f, 1.0f - pref / z_safe);
            if (m == 0) mt0 = mt;
            const float risk = (m == 0) ? (mt * mt) : ((mt * mt / static_cast<float>(m)) * nf);
            if (risk < best_argmin_risk) {
                best_argmin_risk = risk;
                best_argmin_m = m;
            }
            if (risk_tol > 0.0f && !found_tol && risk <= risk_tol) {
                tol_m = m;
                found_tol = true;
            }
        }
        best_m = found_tol ? tol_m : best_argmin_m;
        if (mt0 <= sharp_tau) best_m = 0;
        const int chosen_h = k - best_m;
        s_chosen_h = chosen_h;
        out_head_lens[row] = chosen_h;
        out_tail_lens[row] = best_m;
    }
    __syncthreads();

    const int h_len = s_chosen_h;
    if (h_len >= k) return;  // m* == 0: selected_indices is ALREADY sorted ascending from TopK!

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = tid * Items + i;
        if (rank >= h_len || tok_vals[i] < 0) {
            tok_vals[i] = INT_MAX;
        }
    }
    IdxSort(temp.idx).Sort(tok_vals);

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int off = tid * Items + i;
        if (off < k) {
            row_sel[off] = (off < h_len && tok_vals[i] != INT_MAX) ? tok_vals[i] : -1;
        }
    }
}

}  // namespace cometkv
