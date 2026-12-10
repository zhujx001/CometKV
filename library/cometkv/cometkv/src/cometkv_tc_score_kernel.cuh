#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>

namespace cometkv {

// ---------------------------------------------------------------------------
// Module B (#6 + #5b): Transposed 1-bit -> BF16 Tensor Core Scoring Kernel
//
// Sign bit encoding (Module A.1):
//   bit_u = 1[(P k'_i)_u < 0] in {0, 1}
//   0 -> +1.0 (BF16 0x3F80), 1 -> -1.0 (BF16 0xBF80)
//
// High-throughput design (matches tc_bf16_raw_dot ~20 us at 98K!):
//   - Dedicated G <= 8 kernel (no G > 8 register bloat!)
//   - kWarps = 8, kTilesPerWarp = 8 -> 1024 tokens/block (96 blocks/row at 98K)
//   - SINGLE_BLOCK fast path (end_tok <= prompt_length): preloads r_lo/r_step/
//     b_lo/b_step/block_offset into registers (zero div, zero per-token table loads)
//   - Coalesced 16-lane meta loads + single-wave SFU exp + warp broadcast
//   - Shared-memory staged prefilter (1 global atomicAdd per 1024-token block)
//   - Zero-atomic block stats + online Z_all (eliminates ratio_cv_z_all_kernel!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t unpack_2bits_to_bf16x2(uint32_t bits) {
    uint32_t s0 = (bits & 1u) << 15;          // low bf16 sign bit -> bit 15
    uint32_t s1 = (bits & 2u) << 30;          // high bf16 sign bit -> bit 31
    return (s0 | s1) | 0x3F803F80u;           // 0x3F80 = +1.0, 0xBF80 = -1.0
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ int float_to_ordered_int(float val) {
    int bits = __float_as_int(val);
    return (bits >= 0) ? bits : (bits ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int ordered) {
    int bits = (ordered >= 0) ? ordered : (ordered ^ 0x7fffffff);
    return __int_as_float(bits);
}

__device__ __forceinline__ void atomicMaxFloatOrdered(int* addr, float val) {
    atomicMax(addr, float_to_ordered_int(val));
}

template <int K_DIM>
__device__ __forceinline__ void load_b_frags_from_smem(
    const uint16_t* __restrict__ q_smem,
    uint32_t b_frag[K_DIM / 16][2],
    int groupID,
    int tid_in_grp) {
    const uint16_t* q_head = q_smem + groupID * K_DIM;
    const int k_lo_off = tid_in_grp * 2;
    const int k_hi_off = tid_in_grp * 2 + 8;
    #pragma unroll
    for (int ks = 0; ks < K_DIM / 16; ++ks) {
        const int k_base = ks * 16;
        const uint32_t lo0 = q_head[k_base + k_lo_off];
        const uint32_t lo1 = q_head[k_base + k_lo_off + 1];
        b_frag[ks][0] = lo0 | (lo1 << 16);
        const uint32_t hi0 = q_head[k_base + k_hi_off];
        const uint32_t hi1 = q_head[k_base + k_hi_off + 1];
        b_frag[ks][1] = hi0 | (hi1 << 16);
    }
}

template <int K_DIM>
__device__ __forceinline__ void tc_1bit_bf16_mma_tile(
    const uint32_t* __restrict__ row_sign_bits,
    int base_tok,
    int end_tok,
    const uint32_t b_frag[K_DIM / 16][2],
    float& d0, float& d1, float& d2, float& d3,
    int lane, int groupID, int tid_in_grp) {
    constexpr int kWords = K_DIM / 32;
    const int load_tok = base_tok + (lane >> 1);
    const int half_id = lane & 1;
    const bool load_valid = load_tok < end_tok;
    const int src_top0 = (groupID << 1);
    const int src_bot0 = ((groupID + 8) << 1);
    const int src_top1 = src_top0 + 1;
    const int src_bot1 = src_bot0 + 1;
    const int sh = tid_in_grp * 2;

    if constexpr (K_DIM == 128) {
        uint2 u2 = make_uint2(0u, 0u);
        if (load_valid) {
            const uint2* ptr = reinterpret_cast<const uint2*>(
                row_sign_bits + static_cast<size_t>(load_tok) * kWords);
            u2 = ptr[half_id];
        }
        uint32_t w0_top = __shfl_sync(0xffffffffu, u2.x, src_top0);
        uint32_t w0_bot = __shfl_sync(0xffffffffu, u2.x, src_bot0);
        uint32_t w1_top = __shfl_sync(0xffffffffu, u2.y, src_top0);
        uint32_t w1_bot = __shfl_sync(0xffffffffu, u2.y, src_bot0);
        uint32_t w2_top = __shfl_sync(0xffffffffu, u2.x, src_top1);
        uint32_t w2_bot = __shfl_sync(0xffffffffu, u2.x, src_bot1);
        uint32_t w3_top = __shfl_sync(0xffffffffu, u2.y, src_top1);
        uint32_t w3_bot = __shfl_sync(0xffffffffu, u2.y, src_bot1);

        const uint32_t wt[4] = {w0_top, w1_top, w2_top, w3_top};
        const uint32_t wb[4] = {w0_bot, w1_bot, w2_bot, w3_bot};

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t vt = wt[w];
            const uint32_t vb = wb[w];
            uint32_t a0 = unpack_2bits_to_bf16x2(vt >> sh);
            uint32_t a1 = unpack_2bits_to_bf16x2(vb >> sh);
            uint32_t a2 = unpack_2bits_to_bf16x2(vt >> (sh + 8));
            uint32_t a3 = unpack_2bits_to_bf16x2(vb >> (sh + 8));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[2 * w][0], b_frag[2 * w][1]);

            a0 = unpack_2bits_to_bf16x2(vt >> (sh + 16));
            a1 = unpack_2bits_to_bf16x2(vb >> (sh + 16));
            a2 = unpack_2bits_to_bf16x2(vt >> (sh + 24));
            a3 = unpack_2bits_to_bf16x2(vb >> (sh + 24));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[2 * w + 1][0], b_frag[2 * w + 1][1]);
        }
    } else if constexpr (K_DIM == 256) {
        uint4 u4 = make_uint4(0u, 0u, 0u, 0u);
        if (load_valid) {
            const uint4* ptr = reinterpret_cast<const uint4*>(
                row_sign_bits + static_cast<size_t>(load_tok) * kWords);
            u4 = ptr[half_id];
        }
        const uint32_t lane_words[4] = {u4.x, u4.y, u4.z, u4.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t vt = __shfl_sync(0xffffffffu, lane_words[w], src_top0);
            const uint32_t vb = __shfl_sync(0xffffffffu, lane_words[w], src_bot0);
            uint32_t a0 = unpack_2bits_to_bf16x2(vt >> sh);
            uint32_t a1 = unpack_2bits_to_bf16x2(vb >> sh);
            uint32_t a2 = unpack_2bits_to_bf16x2(vt >> (sh + 8));
            uint32_t a3 = unpack_2bits_to_bf16x2(vb >> (sh + 8));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[2 * w][0], b_frag[2 * w][1]);

            a0 = unpack_2bits_to_bf16x2(vt >> (sh + 16));
            a1 = unpack_2bits_to_bf16x2(vb >> (sh + 16));
            a2 = unpack_2bits_to_bf16x2(vt >> (sh + 24));
            a3 = unpack_2bits_to_bf16x2(vb >> (sh + 24));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[2 * w + 1][0], b_frag[2 * w + 1][1]);
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t vt = __shfl_sync(0xffffffffu, lane_words[w], src_top1);
            const uint32_t vb = __shfl_sync(0xffffffffu, lane_words[w], src_bot1);
            const int ks = 8 + 2 * w;
            uint32_t a0 = unpack_2bits_to_bf16x2(vt >> sh);
            uint32_t a1 = unpack_2bits_to_bf16x2(vb >> sh);
            uint32_t a2 = unpack_2bits_to_bf16x2(vt >> (sh + 8));
            uint32_t a3 = unpack_2bits_to_bf16x2(vb >> (sh + 8));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[ks][0], b_frag[ks][1]);

            a0 = unpack_2bits_to_bf16x2(vt >> (sh + 16));
            a1 = unpack_2bits_to_bf16x2(vb >> (sh + 16));
            a2 = unpack_2bits_to_bf16x2(vt >> (sh + 24));
            a3 = unpack_2bits_to_bf16x2(vb >> (sh + 24));
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[ks + 1][0], b_frag[ks + 1][1]);
        }
    }
}

// Raw 1-bit x BF16 Tensor Core dot product kernel (Unit Test 1)
template <int K_DIM, int kWarps = 8, int kTilesPerWarp = 8>
__global__ void tc_bf16_raw_dot_kernel(
    const nv_bfloat16* __restrict__ q_bf16,
    const uint32_t* __restrict__ sign_bits,
    float* __restrict__ out,
    int rows,
    int G,
    int L) {
    constexpr int kTokensPerBlock = kWarps * kTilesPerWarp * 16;
    const int row = blockIdx.x;
    const int tile_block = blockIdx.y;
    const int n_tile = blockIdx.z;
    const int g_base = n_tile * 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;

    if (row >= rows || g_base >= G) return;

    __shared__ uint16_t q_smem[8 * K_DIM];
    const uint16_t* q_row = reinterpret_cast<const uint16_t*>(
        q_bf16 + static_cast<size_t>(row) * G * K_DIM);
    for (int i = tid; i < 8 * K_DIM; i += kWarps * 32) {
        const int lh = i / K_DIM;
        const int kd = i % K_DIM;
        const int gh = g_base + lh;
        q_smem[i] = (gh < G) ? q_row[gh * K_DIM + kd] : static_cast<uint16_t>(0);
    }
    __syncthreads();

    uint32_t b_frag[K_DIM / 16][2];
    load_b_frags_from_smem<K_DIM>(q_smem, b_frag, groupID, tid_in_grp);

    const uint32_t* row_sign_bits = sign_bits + static_cast<size_t>(row) * L * (K_DIM / 32);
    const int block_tok_start = tile_block * kTokensPerBlock;
    const int g0 = g_base + tid_in_grp * 2;
    const int g1 = g0 + 1;

    for (int mt = 0; mt < kTilesPerWarp; ++mt) {
        const int base_tok = block_tok_start + (warp * kTilesPerWarp + mt) * 16;
        if (base_tok >= L) break;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        tc_1bit_bf16_mma_tile<K_DIM>(
            row_sign_bits, base_tok, L, b_frag, d0, d1, d2, d3, lane, groupID, tid_in_grp);

        const int tok_top = base_tok + groupID;
        const int tok_bot = base_tok + groupID + 8;
        if (tok_top < L) {
            if (g0 < G) out[(static_cast<size_t>(row) * G + g0) * L + tok_top] = d0;
            if (g1 < G) out[(static_cast<size_t>(row) * G + g1) * L + tok_top] = d1;
        }
        if (tok_bot < L) {
            if (g0 < G) out[(static_cast<size_t>(row) * G + g0) * L + tok_bot] = d2;
            if (g1 < G) out[(static_cast<size_t>(row) * G + g1) * L + tok_bot] = d3;
        }
    }
}

// ---------------------------------------------------------------------------
// Dedicated Fast-Path G <= 8 Fused Scorer (kWarps=8, kTilesPerWarp=8 -> 1024 tok/blk)
// ---------------------------------------------------------------------------
constexpr int kTcScoreWarps = 8;
constexpr int kTcScoreTilesPerWarp = 8;
constexpr int kTcScoreTokensPerBlock = kTcScoreWarps * kTcScoreTilesPerWarp * 16;  // 1024

template <int K_DIM, int AGG_MODE, bool WRITE_HEAD_LOGITS, bool USE_PREFILTER, bool SINGLE_BLOCK>
__global__ void tc_bf16_signature_score_g8_kernel(
    const nv_bfloat16* __restrict__ q_bf16,       // [rows, G, K_DIM]
    const uint32_t* __restrict__ sign_bits,       // [rows, tokens, K_DIM / 32]
    const uint8_t* __restrict__ meta,             // [rows, tokens, 2]
    const float* __restrict__ r_lo,               // [rows, blocks]
    const float* __restrict__ r_step,             // [rows, blocks]
    const float* __restrict__ b_lo,               // [rows, blocks]
    const float* __restrict__ b_step,             // [rows, blocks]
    const float* __restrict__ block_offset,       // [rows, G, blocks]
    float* __restrict__ scores,                   // [rows, tokens]
    float* __restrict__ head_logits,              // [rows, G, tokens] or nullptr
    float* __restrict__ block_stats,              // [rows, tile_blocks, 5] or nullptr
    float* __restrict__ pool_sum_l,               // legacy atomic fallback or nullptr
    float* __restrict__ pool_sum_l2,
    int* __restrict__ pool_max_ord,
    int* __restrict__ pool_count,
    const float* __restrict__ prefilter_thresh,   // [rows] or nullptr
    int32_t* __restrict__ prefilter_ids,          // [rows, pf_cap] or nullptr
    int32_t* __restrict__ prefilter_count,        // [rows] or nullptr
    int pf_cap,
    int rows,
    int tokens,
    int G,
    int blocks,
    int tile_blocks,
    int start_tok,
    int end_tok,
    int prompt_length,
    int block_size,
    int overlap,
    float rsqrt_dim) {
    constexpr int kWarps = kTcScoreWarps;
    constexpr int kTokensPerBlock = kTcScoreTokensPerBlock;
    const int row = blockIdx.x;
    const int tile_block = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;

    if (row >= rows) return;
    const int block_tok_start = start_tok + tile_block * kTokensPerBlock;
    if (block_tok_start >= end_tok) return;

    const float log_G = (AGG_MODE == 2) ? __logf(static_cast<float>(G)) : 0.f;
    const float pf_thr = (USE_PREFILTER && prefilter_thresh != nullptr) ? prefilter_thresh[row] : -INFINITY;

    __shared__ uint16_t q_smem[8 * K_DIM];
    __shared__ float warp_scores[kWarps][32];
    __shared__ float red_sum[kWarps];
    __shared__ float red_sum2[kWarps];
    __shared__ float red_max[kWarps];
    __shared__ float red_z[kWarps];
    __shared__ int red_cnt[kWarps];
    __shared__ int32_t s_pf_ids[USE_PREFILTER ? kTokensPerBlock : 1];
    __shared__ int s_pf_cnt;
    __shared__ int s_pf_gbase;

    if constexpr (USE_PREFILTER) {
        if (tid == 0) s_pf_cnt = 0;
    }

    const uint16_t* q_row = reinterpret_cast<const uint16_t*>(
        q_bf16 + static_cast<size_t>(row) * G * K_DIM);
    for (int i = tid; i < 8 * K_DIM; i += kWarps * 32) {
        const int lh = i / K_DIM;
        const int kd = i % K_DIM;
        q_smem[i] = (lh < G) ? q_row[lh * K_DIM + kd] : static_cast<uint16_t>(0);
    }
    __syncthreads();

    uint32_t b_frag[K_DIM / 16][2];
    load_b_frags_from_smem<K_DIM>(q_smem, b_frag, groupID, tid_in_grp);

    const uint32_t* row_sign_bits = sign_bits + static_cast<size_t>(row) * tokens * (K_DIM / 32);
    const uint16_t* row_meta_u16 = reinterpret_cast<const uint16_t*>(
        meta + static_cast<size_t>(row) * tokens * 2);
    const float* row_r_lo = r_lo + static_cast<size_t>(row) * blocks;
    const float* row_r_step = r_step + static_cast<size_t>(row) * blocks;
    const float* row_b_lo = b_lo + static_cast<size_t>(row) * blocks;
    const float* row_b_step = b_step + static_cast<size_t>(row) * blocks;
    const float* row_boff = block_offset + static_cast<size_t>(row) * G * blocks;
    float* row_scores = scores + static_cast<size_t>(row) * tokens;

    const int g0 = tid_in_grp * 2;
    const int g1 = g0 + 1;

    // Preload block-0 constants into registers in SINGLE_BLOCK path!
    float r_lo0 = 0.f, r_step0 = 0.f, b_lo0 = 0.f, b_step0 = 0.f, boff0_g0 = 0.f, boff0_g1 = 0.f;
    if constexpr (SINGLE_BLOCK) {
        r_lo0 = row_r_lo[0];
        r_step0 = row_r_step[0];
        b_lo0 = row_b_lo[0];
        b_step0 = row_b_step[0];
        if (g0 < G) boff0_g0 = row_boff[g0 * blocks];
        if (g1 < G) boff0_g1 = row_boff[g1 * blocks];
    }

    const bool want_stats = (block_stats != nullptr) || (pool_sum_l != nullptr);
    float l_sum = 0.0f;
    float l_sum2 = 0.0f;
    float l_max = -INFINITY;
    float l_z = 0.0f;
    int l_cnt = 0;

    // Process 4 pairs of 16-token tiles (= 8 tiles = 128 tokens per warp = 1024 tokens per block).
    // Each pair writes 32 consecutive floats coalesced across all 32 lanes!
    for (int pair = 0; pair < kTcScoreTilesPerWarp / 2; ++pair) {
        const int pair_tok_base = block_tok_start + (warp * (kTcScoreTilesPerWarp / 2) + pair) * 32;
        if (pair_tok_base >= end_tok) break;

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int base_tok = pair_tok_base + sub * 16;
            if (base_tok >= end_tok) {
                if (tid_in_grp == 0) {
                    warp_scores[warp][sub * 16 + groupID] = -INFINITY;
                    warp_scores[warp][sub * 16 + groupID + 8] = -INFINITY;
                }
                continue;
            }
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            tc_1bit_bf16_mma_tile<K_DIM>(
                row_sign_bits, base_tok, end_tok, b_frag, d0, d1, d2, d3, lane, groupID, tid_in_grp);

            int ep_lane = 0;
            float r_lane = 0.f, b_lane = 0.f;
            if (lane < 16 && (base_tok + lane) < end_tok) {
                const int t_l = base_tok + lane;
                const uint16_t mpack = row_meta_u16[t_l];
                const float r_code = static_cast<float>(mpack & 0xFF);
                const float b_code = static_cast<float>((mpack >> 8) & 0xFF);
                if constexpr (SINGLE_BLOCK) {
                    r_lane = __expf(r_lo0 + r_code * r_step0);
                    b_lane = b_lo0 + b_code * b_step0;
                } else {
                    ep_lane = t_l < prompt_length ? 0 : 1 + (t_l - prompt_length + overlap) / block_size;
                    if (ep_lane >= blocks) ep_lane = blocks - 1;
                    r_lane = __expf(row_r_lo[ep_lane] + r_code * row_r_step[ep_lane]);
                    b_lane = row_b_lo[ep_lane] + b_code * row_b_step[ep_lane];
                }
            }

            #pragma unroll
            for (int half_m = 0; half_m < 2; ++half_m) {
                const int m_off = groupID + half_m * 8;
                const int tok = base_tok + m_off;
                const bool tok_valid = (tok < end_tok);
                const float r_val = __shfl_sync(0xffffffffu, r_lane, m_off);
                const float b_val = __shfl_sync(0xffffffffu, b_lane, m_off);
                const int ep = SINGLE_BLOCK ? 0 : __shfl_sync(0xffffffffu, ep_lane, m_off);

                float l0 = -INFINITY;
                float l1 = -INFINITY;
                if (tok_valid) {
                    const float dot0 = (half_m == 0) ? d0 : d2;
                    const float dot1 = (half_m == 0) ? d1 : d3;
                    if (g0 < G) {
                        const float bo0 = SINGLE_BLOCK ? boff0_g0 : row_boff[g0 * blocks + ep];
                        l0 = (dot0 * r_val + b_val + bo0) * rsqrt_dim;
                        if constexpr (WRITE_HEAD_LOGITS) {
                            head_logits[(static_cast<size_t>(row) * G + g0) * tokens + tok] = l0;
                        }
                    }
                    if (g1 < G) {
                        const float bo1 = SINGLE_BLOCK ? boff0_g1 : row_boff[g1 * blocks + ep];
                        l1 = (dot1 * r_val + b_val + bo1) * rsqrt_dim;
                        if constexpr (WRITE_HEAD_LOGITS) {
                            head_logits[(static_cast<size_t>(row) * G + g1) * tokens + tok] = l1;
                        }
                    }
                }

                float agg = l0;
                if constexpr (AGG_MODE == 1) {
                    float mx = fmaxf(l0, l1);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    agg = mx;
                } else if constexpr (AGG_MODE == 2) {
                    float mx = fmaxf(l0, l1);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const bool mfin = isfinite(mx);
                    float ex = (tok_valid && mfin && g0 < G ? __expf(l0 - mx) : 0.f)
                             + (tok_valid && mfin && g1 < G ? __expf(l1 - mx) : 0.f);
                    ex += __shfl_xor_sync(0xffffffffu, ex, 1);
                    ex += __shfl_xor_sync(0xffffffffu, ex, 2);
                    agg = mfin ? (mx + __logf(fmaxf(ex, 1e-30f)) - log_G) : -INFINITY;
                }
                if (tid_in_grp == 0) {
                    warp_scores[warp][sub * 16 + m_off] = tok_valid ? agg : -INFINITY;
                }
            }
        }
        __syncwarp();

        // Coalesced 32-lane 128B store + online stats + shared-memory prefilter stage!
        const int tok = pair_tok_base + lane;
        const bool valid = tok < end_tok;
        const float sc = valid ? warp_scores[warp][lane] : -INFINITY;
        if (valid) {
            row_scores[tok] = sc;
            if (want_stats) {
                l_sum += sc;
                l_sum2 += sc * sc;
                if (sc > l_max) {
                    l_z = (isfinite(l_max) ? l_z * __expf(fmaxf(-80.0f, l_max - sc)) : 0.0f) + 1.0f;
                    l_max = sc;
                } else {
                    l_z += __expf(fmaxf(-80.0f, sc - l_max));
                }
                l_cnt += 1;
            }
        }
        if constexpr (USE_PREFILTER) {
            const bool pass = valid && (sc >= pf_thr);
            const unsigned mask = __ballot_sync(0xffffffffu, pass);
            if (mask) {
                const int cnt = __popc(mask);
                int sbase = 0;
                if (lane == 0) sbase = atomicAdd(&s_pf_cnt, cnt);
                sbase = __shfl_sync(0xffffffffu, sbase, 0);
                if (pass) {
                    s_pf_ids[sbase + __popc(mask & ((1u << lane) - 1u))] = tok;
                }
            }
        }
    }

    if (want_stats) {
        float w_max = l_max;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
        }
        float w_z = (l_cnt > 0 && isfinite(w_max)) ? (l_z * __expf(fmaxf(-80.0f, l_max - w_max))) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_sum += __shfl_down_sync(0xffffffffu, l_sum, off);
            l_sum2 += __shfl_down_sync(0xffffffffu, l_sum2, off);
            w_z += __shfl_down_sync(0xffffffffu, w_z, off);
            l_cnt += __shfl_down_sync(0xffffffffu, l_cnt, off);
        }
        if (lane == 0) {
            red_sum[warp] = l_sum;
            red_sum2[warp] = l_sum2;
            red_max[warp] = w_max;
            red_z[warp] = w_z;
            red_cnt[warp] = l_cnt;
        }
    }

    if (want_stats || USE_PREFILTER) {
        __syncthreads();
    }

    if constexpr (USE_PREFILTER) {
        if (tid == 0) {
            const int cnt = s_pf_cnt;
            s_pf_gbase = (cnt > 0) ? atomicAdd(prefilter_count + row, cnt) : 0;
        }
        __syncthreads();
        const int cnt = s_pf_cnt;
        const int gbase = s_pf_gbase;
        for (int i = tid; i < cnt; i += kWarps * 32) {
            const int dst = gbase + i;
            if (dst < pf_cap) {
                prefilter_ids[static_cast<size_t>(row) * pf_cap + dst] = s_pf_ids[i];
            }
        }
    }

    if (want_stats && tid == 0) {
        float bs = 0.0f, bs2 = 0.0f, bm = -INFINITY;
        int bc = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            bs += red_sum[w];
            bs2 += red_sum2[w];
            bm = fmaxf(bm, red_max[w]);
            bc += red_cnt[w];
        }
        float bz = 0.0f;
        if (bc > 0 && isfinite(bm)) {
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                if (red_cnt[w] > 0 && isfinite(red_max[w])) {
                    bz += red_z[w] * __expf(fmaxf(-80.0f, red_max[w] - bm));
                }
            }
        }
        if (block_stats != nullptr) {
            float* dst = block_stats + (static_cast<size_t>(row) * tile_blocks + tile_block) * 5;
            dst[0] = bs;
            dst[1] = bs2;
            dst[2] = bm;
            dst[3] = bz;
            dst[4] = static_cast<float>(bc);
        } else if (pool_sum_l != nullptr && bc > 0) {
            atomicAdd(pool_sum_l + row, bs);
            atomicAdd(pool_sum_l2 + row, bs2);
            atomicMaxFloatOrdered(pool_max_ord + row, bm);
            atomicAdd(pool_count + row, bc);
        }
    }
}

// Generic G > 8 kernel (kept separate so G <= 8 gets minimal registers and peak occupancy!)
template <int K_DIM, int AGG_MODE, bool WRITE_HEAD_LOGITS, bool USE_PREFILTER>
__global__ void tc_bf16_signature_score_generic_kernel(
    const nv_bfloat16* __restrict__ q_bf16,
    const uint32_t* __restrict__ sign_bits,
    const uint8_t* __restrict__ meta,
    const float* __restrict__ r_lo,
    const float* __restrict__ r_step,
    const float* __restrict__ b_lo,
    const float* __restrict__ b_step,
    const float* __restrict__ block_offset,
    float* __restrict__ scores,
    float* __restrict__ head_logits,
    float* __restrict__ block_stats,
    float* __restrict__ pool_sum_l,
    float* __restrict__ pool_sum_l2,
    int* __restrict__ pool_max_ord,
    int* __restrict__ pool_count,
    const float* __restrict__ prefilter_thresh,
    int32_t* __restrict__ prefilter_ids,
    int32_t* __restrict__ prefilter_count,
    int pf_cap,
    int rows,
    int tokens,
    int G,
    int blocks,
    int tile_blocks,
    int start_tok,
    int end_tok,
    int prompt_length,
    int block_size,
    int overlap,
    float rsqrt_dim) {
    constexpr int kWarps = kTcScoreWarps;
    constexpr int kTokensPerBlock = kTcScoreTokensPerBlock;
    const int row = blockIdx.x;
    const int tile_block = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;
    if (row >= rows) return;
    const int block_tok_start = start_tok + tile_block * kTokensPerBlock;
    if (block_tok_start >= end_tok) return;

    const int n_tiles = (G + 7) >> 3;
    const float log_G = (AGG_MODE == 2) ? __logf(static_cast<float>(G)) : 0.f;
    const float pf_thr = (USE_PREFILTER && prefilter_thresh != nullptr) ? prefilter_thresh[row] : -INFINITY;

    __shared__ uint16_t q_smem[8 * K_DIM];
    __shared__ float warp_scores[kWarps][16];
    __shared__ float red_sum[kWarps];
    __shared__ float red_sum2[kWarps];
    __shared__ float red_max[kWarps];
    __shared__ float red_z[kWarps];
    __shared__ int red_cnt[kWarps];

    const uint32_t* row_sign_bits = sign_bits + static_cast<size_t>(row) * tokens * (K_DIM / 32);
    const uint16_t* row_meta_u16 = reinterpret_cast<const uint16_t*>(
        meta + static_cast<size_t>(row) * tokens * 2);
    const float* row_r_lo = r_lo + static_cast<size_t>(row) * blocks;
    const float* row_r_step = r_step + static_cast<size_t>(row) * blocks;
    const float* row_b_lo = b_lo + static_cast<size_t>(row) * blocks;
    const float* row_b_step = b_step + static_cast<size_t>(row) * blocks;
    const float* row_boff = block_offset + static_cast<size_t>(row) * G * blocks;
    float* row_scores = scores + static_cast<size_t>(row) * tokens;

    float l_sum = 0.0f, l_sum2 = 0.0f, l_max = -INFINITY, l_z = 0.0f;
    int l_cnt = 0;

    for (int mt = 0; mt < kTcScoreTilesPerWarp; ++mt) {
        const int base_tok = block_tok_start + (warp * kTcScoreTilesPerWarp + mt) * 16;
        float top_max = -INFINITY, top_sumexp = 0.f;
        float bot_max = -INFINITY, bot_sumexp = 0.f;
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int g_base = nt * 8;
            const uint16_t* q_row = reinterpret_cast<const uint16_t*>(
                q_bf16 + static_cast<size_t>(row) * G * K_DIM);
            __syncthreads();
            for (int i = tid; i < 8 * K_DIM; i += kWarps * 32) {
                const int lh = i / K_DIM;
                const int kd = i % K_DIM;
                const int gh = g_base + lh;
                q_smem[i] = (gh < G) ? q_row[gh * K_DIM + kd] : static_cast<uint16_t>(0);
            }
            __syncthreads();
            if (base_tok >= end_tok) continue;
            uint32_t b_frag[K_DIM / 16][2];
            load_b_frags_from_smem<K_DIM>(q_smem, b_frag, groupID, tid_in_grp);
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            tc_1bit_bf16_mma_tile<K_DIM>(
                row_sign_bits, base_tok, end_tok, b_frag, d0, d1, d2, d3, lane, groupID, tid_in_grp);
            const int g0 = g_base + tid_in_grp * 2;
            const int g1 = g0 + 1;
            #pragma unroll
            for (int half_m = 0; half_m < 2; ++half_m) {
                const int m_off = groupID + half_m * 8;
                const int tok = base_tok + m_off;
                const bool tok_valid = (tok < end_tok);
                float l0 = -INFINITY, l1 = -INFINITY;
                if (tok_valid) {
                    const uint16_t mpack = row_meta_u16[tok];
                    int ep = tok < prompt_length ? 0 : 1 + (tok - prompt_length + overlap) / block_size;
                    if (ep >= blocks) ep = blocks - 1;
                    const float r_val = __expf(row_r_lo[ep] + static_cast<float>(mpack & 0xFF) * row_r_step[ep]);
                    const float b_val = row_b_lo[ep] + static_cast<float>((mpack >> 8) & 0xFF) * row_b_step[ep];
                    const float dot0 = (half_m == 0) ? d0 : d2;
                    const float dot1 = (half_m == 0) ? d1 : d3;
                    if (g0 < G) {
                        l0 = (dot0 * r_val + b_val + row_boff[g0 * blocks + ep]) * rsqrt_dim;
                        if constexpr (WRITE_HEAD_LOGITS) head_logits[(static_cast<size_t>(row) * G + g0) * tokens + tok] = l0;
                    }
                    if (g1 < G) {
                        l1 = (dot1 * r_val + b_val + row_boff[g1 * blocks + ep]) * rsqrt_dim;
                        if constexpr (WRITE_HEAD_LOGITS) head_logits[(static_cast<size_t>(row) * G + g1) * tokens + tok] = l1;
                    }
                }
                float mx = fmaxf(l0, l1);
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const bool mfin = isfinite(mx);
                float ex = 0.f;
                if constexpr (AGG_MODE == 2) {
                    ex = (tok_valid && mfin && g0 < G ? __expf(l0 - mx) : 0.f)
                       + (tok_valid && mfin && g1 < G ? __expf(l1 - mx) : 0.f);
                    ex += __shfl_xor_sync(0xffffffffu, ex, 1);
                    ex += __shfl_xor_sync(0xffffffffu, ex, 2);
                }
                if (tok_valid) {
                    float& cur_max = (half_m == 0) ? top_max : bot_max;
                    float& cur_se = (half_m == 0) ? top_sumexp : bot_sumexp;
                    if constexpr (AGG_MODE == 0) { if (nt == 0 && tid_in_grp == 0) cur_max = l0; }
                    else if constexpr (AGG_MODE == 1) { cur_max = fmaxf(cur_max, mx); }
                    else if constexpr (AGG_MODE == 2) {
                        float new_max = fmaxf(cur_max, mx);
                        if (isfinite(new_max)) {
                            cur_se = (isfinite(cur_max) ? cur_se * __expf(cur_max - new_max) : 0.f)
                                     + (mfin ? ex * __expf(mx - new_max) : 0.f);
                            cur_max = new_max;
                        }
                    }
                }
            }
        }
        if (base_tok < end_tok) {
            if (tid_in_grp == 0) {
                if constexpr (AGG_MODE == 2) {
                    warp_scores[warp][groupID] = top_max + __logf(fmaxf(top_sumexp, 1e-30f)) - log_G;
                    warp_scores[warp][groupID + 8] = bot_max + __logf(fmaxf(bot_sumexp, 1e-30f)) - log_G;
                } else {
                    warp_scores[warp][groupID] = top_max;
                    warp_scores[warp][groupID + 8] = bot_max;
                }
            }
            __syncwarp();
            const bool active_lane = (lane < 16) && (base_tok + lane < end_tok);
            float sc = -INFINITY;
            if (active_lane) {
                sc = warp_scores[warp][lane];
                row_scores[base_tok + lane] = sc;
                l_sum += sc;
                l_sum2 += sc * sc;
                if (sc > l_max) {
                    l_z = (isfinite(l_max) ? l_z * __expf(fmaxf(-80.0f, l_max - sc)) : 0.0f) + 1.0f;
                    l_max = sc;
                } else {
                    l_z += __expf(fmaxf(-80.0f, sc - l_max));
                }
                l_cnt += 1;
            }
            if constexpr (USE_PREFILTER) {
                const bool pass = active_lane && (sc >= pf_thr);
                const unsigned mask = __ballot_sync(0xffffffffu, pass);
                if (mask) {
                    int base = 0;
                    if (lane == 0) base = atomicAdd(prefilter_count + row, __popc(mask));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    const int pos = base + __popc(mask & ((1u << lane) - 1u));
                    if (pass && pos < pf_cap) prefilter_ids[static_cast<size_t>(row) * pf_cap + pos] = base_tok + lane;
                }
            }
        }
    }

    if (block_stats != nullptr || pool_sum_l != nullptr) {
        float w_max = l_max;
        for (int off = 16; off > 0; off >>= 1) w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
        float w_z = (l_cnt > 0 && isfinite(w_max)) ? (l_z * __expf(fmaxf(-80.0f, l_max - w_max))) : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            l_sum += __shfl_down_sync(0xffffffffu, l_sum, off);
            l_sum2 += __shfl_down_sync(0xffffffffu, l_sum2, off);
            w_z += __shfl_down_sync(0xffffffffu, w_z, off);
            l_cnt += __shfl_down_sync(0xffffffffu, l_cnt, off);
        }
        if (lane == 0) {
            red_sum[warp] = l_sum; red_sum2[warp] = l_sum2;
            red_max[warp] = w_max; red_z[warp] = w_z; red_cnt[warp] = l_cnt;
        }
        __syncthreads();
        if (tid == 0) {
            float bs = 0.0f, bs2 = 0.0f, bm = -INFINITY;
            int bc = 0;
            for (int w = 0; w < kWarps; ++w) { bs += red_sum[w]; bs2 += red_sum2[w]; bm = fmaxf(bm, red_max[w]); bc += red_cnt[w]; }
            float bz = 0.0f;
            if (bc > 0 && isfinite(bm)) {
                for (int w = 0; w < kWarps; ++w) {
                    if (red_cnt[w] > 0 && isfinite(red_max[w])) bz += red_z[w] * __expf(fmaxf(-80.0f, red_max[w] - bm));
                }
            }
            if (block_stats != nullptr) {
                float* dst = block_stats + (static_cast<size_t>(row) * tile_blocks + tile_block) * 5;
                dst[0] = bs; dst[1] = bs2; dst[2] = bm; dst[3] = bz; dst[4] = static_cast<float>(bc);
            } else if (bc > 0) {
                atomicAdd(pool_sum_l + row, bs);
                atomicAdd(pool_sum_l2 + row, bs2);
                atomicMaxFloatOrdered(pool_max_ord + row, bm);
                atomicAdd(pool_count + row, bc);
            }
        }
    }
}

// Fast block-stats reduction kernel: 1 block per row (128 threads, ~96 blocks at 98K -> ~2 us!)
// Writes pool_stats [rows, 4], optional out_z_all [rows], out_sigma2 [rows], out_l_max [rows].
__global__ void finalize_tc_block_stats_kernel(
    const float* __restrict__ block_stats,  // [rows, tile_blocks, 5]
    float* __restrict__ pool_stats,         // [rows, 4]
    float* __restrict__ out_z_all,          // [rows] or nullptr
    float* __restrict__ out_sigma2,         // [rows] or nullptr
    float* __restrict__ out_l_max,          // [rows] or nullptr
    int tile_blocks) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 4;  // 128 threads

    __shared__ double s_sum[kWarps];
    __shared__ double s_sum2[kWarps];
    __shared__ float s_max[kWarps];
    __shared__ double s_cnt[kWarps];
    __shared__ double s_z[kWarps];
    __shared__ float sh_row_max;

    const float* row_bs = block_stats + static_cast<size_t>(row) * tile_blocks * 5;
    double ls = 0.0, ls2 = 0.0, lc = 0.0;
    float lm = -INFINITY;
    for (int b = tid; b < tile_blocks; b += 128) {
        const float* e = row_bs + b * 5;
        const float bc = e[4];
        if (bc > 0.0f) {
            ls += static_cast<double>(e[0]);
            ls2 += static_cast<double>(e[1]);
            lm = fmaxf(lm, e[2]);
            lc += static_cast<double>(bc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ls += __shfl_down_sync(0xffffffffu, ls, off);
        ls2 += __shfl_down_sync(0xffffffffu, ls2, off);
        lm = fmaxf(lm, __shfl_down_sync(0xffffffffu, lm, off));
        lc += __shfl_down_sync(0xffffffffu, lc, off);
    }
    if (lane == 0) {
        s_sum[warp] = ls; s_sum2[warp] = ls2; s_max[warp] = lm; s_cnt[warp] = lc;
    }
    __syncthreads();
    if (tid == 0) {
        double ts = 0.0, ts2 = 0.0, tc = 0.0;
        float tm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) { ts += s_sum[w]; ts2 += s_sum2[w]; tm = fmaxf(tm, s_max[w]); tc += s_cnt[w]; }
        sh_row_max = tm;
        float var_f = 0.f;
        if (tc > 0.0) {
            const double inv = 1.0 / tc;
            const double mean = ts * inv;
            var_f = static_cast<float>(fmax(0.0, ts2 * inv - mean * mean));
            pool_stats[row * 4 + 0] = static_cast<float>(mean);
            pool_stats[row * 4 + 1] = var_f;
            pool_stats[row * 4 + 2] = tm;
            pool_stats[row * 4 + 3] = static_cast<float>(tc);
        } else {
            pool_stats[row * 4 + 0] = 0.f;
            pool_stats[row * 4 + 1] = 0.f;
            pool_stats[row * 4 + 2] = -INFINITY;
            pool_stats[row * 4 + 3] = 0.f;
        }
        if (out_sigma2 != nullptr) out_sigma2[row] = var_f;
        if (out_l_max != nullptr) out_l_max[row] = tm;
    }
    if (out_z_all == nullptr) return;
    __syncthreads();

    const float row_max = sh_row_max;
    double lz = 0.0;
    if (isfinite(row_max)) {
        for (int b = tid; b < tile_blocks; b += 128) {
            const float* e = row_bs + b * 5;
            if (e[4] > 0.0f && isfinite(e[2])) {
                lz += static_cast<double>(e[3]) * static_cast<double>(__expf(fmaxf(-80.0f, e[2] - row_max)));
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) lz += __shfl_down_sync(0xffffffffu, lz, off);
    if (lane == 0) s_z[warp] = lz;
    __syncthreads();
    if (tid == 0) {
        double tz = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) tz += s_z[w];
        out_z_all[row] = static_cast<float>(tz);
    }
}

__global__ void reset_tc_score_state_kernel(
    float* pool_sum_l,
    float* pool_sum_l2,
    int* pool_max_ord,
    int* pool_count,
    int32_t* prefilter_count,
    int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (pool_sum_l != nullptr) {
        pool_sum_l[r] = 0.0f;
        pool_sum_l2[r] = 0.0f;
        pool_max_ord[r] = float_to_ordered_int(-INFINITY);
        pool_count[r] = 0;
    }
    if (prefilter_count != nullptr) {
        prefilter_count[r] = 0;
    }
}

__global__ void finalize_tc_pool_stats_kernel(
    const float* pool_sum_l,
    const float* pool_sum_l2,
    const int* pool_max_ord,
    const int* pool_count,
    float* pool_stats,
    int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int cnt = pool_count[r];
    if (cnt > 0) {
        const double inv = 1.0 / static_cast<double>(cnt);
        const double mean = static_cast<double>(pool_sum_l[r]) * inv;
        const double var = fmax(0.0, static_cast<double>(pool_sum_l2[r]) * inv - mean * mean);
        pool_stats[r * 4 + 0] = static_cast<float>(mean);
        pool_stats[r * 4 + 1] = static_cast<float>(var);
        pool_stats[r * 4 + 2] = ordered_int_to_float(pool_max_ord[r]);
        pool_stats[r * 4 + 3] = static_cast<float>(cnt);
    } else {
        pool_stats[r * 4 + 0] = 0.f;
        pool_stats[r * 4 + 1] = 0.f;
        pool_stats[r * 4 + 2] = -INFINITY;
        pool_stats[r * 4 + 3] = 0.f;
    }
}

}  // namespace cometkv
