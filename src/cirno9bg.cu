// =============================================================================
// Cirno9bg — RTX 5090 (sm_120 Blackwell GB202) Inline-PTX Tensor-Core Engine
// Architecture: Mars v4 Native-S^2 Spinor PDE adapted to Backgammon (31,938 params)
//
// RTX 5090 (sm_120) Optimizations:
//   - Targeted for Blackwell GB202 (170 SMs, 128 KB L1/SMEM, 96 MB L2, 680 TC5)
//   - Warp-synchronous register-to-register mma.sync.aligned.m16n8k16 (sm_120
//     consumer Blackwell uses warp-synchronous mma.sync, NOT sm_100 tcgen05)
//   - 26-node Backgammon lattice fits in 1 single 32-lane warp:
//       * Layer-0 evaluates all 21 dice rolls in parallel across lanes 0..20
//       * Micro S^2 Attention uses zero-SMEM __shfl_sync across all 26 nodes
//       * Macro 6-region Attention runs 4 heads per 32-lane warp (8-lane groups)
//   - Reaction MLP (32x144 -> 16 -> 48 -> 16 -> 72) runs 100% register-to-register
//     with K-sliced fused PTX SiLU hidden loop & 3-group bank-free LLG epilogue
//   - Load-time log2(e) & Cayley 3x3 pre-folding; L1-cached __device__ tables
//     (zero __constant__ warp-divergent serialization); CUDA Graph capture
// =============================================================================
#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "cirno9bg_cpu_ref.h"
#include "cirno9bg_search.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace cirno9bg {
namespace gpu {

// Full Cirno9bg_V4_Synthesis compile-time constants (31,938 parameters)
constexpr int kH        = 24;
constexpr int kD        = 72;
constexpr int kDPad     = 80;  // 5 x 16 for unpredicated m16n8k16
constexpr int kN        = 26;
constexpr int kNPad     = 32;  // 2 x 16 = 1 full warp
constexpr int kRax      = 16;
constexpr int kDhid     = 48;
constexpr int kRaxM     = 12;
constexpr int kDhidM    = 32;
constexpr int kValFeat  = 592;
constexpr int kRro      = 18;
constexpr int kSmStride = 82;  // +2 halfs = 4B shift -> zero SMEM bank conflicts

// -----------------------------------------------------------------------------
// L1-Cached __device__ Geometry Tables (NOT __constant__ to avoid 32-way serial)
// -----------------------------------------------------------------------------
struct DeviceGeoTables {
    int   reg_len[kNumRegs];
    int   reg_sq[kNumRegs][16];
    int   reg_slot[kNumRegs][16];
    int   vc_idx[kN][kVcChans][2];
    float vc_wt[kN][kVcChans][2];
    int8_t dice_d1[21];
    int8_t dice_d2[21];
    int8_t dice_w[21];
};

__device__ DeviceGeoTables d_geo;

// -----------------------------------------------------------------------------
// Load-Time Pre-Folded Device Weights (All Static Ops Folded Once on Host!)
// -----------------------------------------------------------------------------
struct DeviceWeights {
    int K1, K2, Km;

    // Embedding [26][72] and [18][72]
    float pos_emb[kN * kD];
    float hopf_w[kHopfFeats * kD];

    // 2 Micro Stages
    struct StageW {
        float  Mqk_log2[kH][9];
        float  Vmat[kH][9];
        float  Efull_log2[kH][kN * kNPad]; // stride 32 for aligned warp loads
        float  wg_log2[kH][4];             // 0..3 gauge link bias * log2(e)
        float  com_a[kH], gam_a[kH];
        float  com_m[kH], gam_m[kH];
        // Pre-padded FP16 Reaction MLP matrices for m16n8k16 Tensor Cores
        // Stored column-major for B operand: [N_out][K_in] -> row-major [N_out, K_in]
        __half pin_mid[kRax * kDPad];      // [16, 80] (cols 72..79 zeroed)
        __half pin_s0[kRax * kDPad];       // [16, 80]
        __half W_up[kDhid * kRax];         // [48, 16]
        float  b_up[kDhid];
        __half W_dn[kRax * kDhid];         // [16, 48]
        float  b_dn[kRax];
        __half Q_out[kDPad * kRax];        // [80, 16] (rows 72..79 zeroed)
        float  b_out[kD];
    } st[2];

    // Kadanoff V-Cycle & Restriction (pre-expanded 3x3 Cayley rotations!)
    float Rmat_vc[kVcUntied][kH][9];
    float Rmat[kNumSlots][kH][9];
    float w_vc[kH][kVcChans];
    float com_vc[kH], gam_vc[kH];

    // 6-Region Front Macro-Spinor PDE
    float m_tbias[kNumRegs * kD];
    float m_Mqk_log2[kH][9];
    float m_Vmat[kH][9];
    float m_Emac_log2[kH][kNumRegs * 8]; // stride 8 for 8-lane quarter-warp
    float m_com_a[kH], m_gam_a[kH];
    float m_com_m[kH], m_gam_m[kH];
    float m_pin[kRaxM * 2 * kD];
    float m_pphi[kRaxM * kPhaseDim];
    float m_Wup[kDhidM * kRaxM];
    float m_bup[kDhidM];
    float m_Wdn[kRaxM * kDhidM];
    float m_bdn[kRaxM];
    float m_Qout[kD * kRaxM];
    float m_bout[kD];

    // v13 Shared High-Rank Readout (R_ro = 9)
    float V_ro[kRro * kValFeat];
    float W_fg[kRro * kPhaseDim];
    float W_fb[kRro * kPhaseDim];
    float W_plin[6 * kRro];
    float W_pres[6 * kRro];
    float W_pphi[6 * kPhaseDim];
    float b_p[6];
    float W_clin[4 * kRro];
    float W_cres[4 * kRro];
    float W_cphi[4 * kPhaseDim];
    float b_c[4];
};

// -----------------------------------------------------------------------------
// Inline PTX Primitives (sm_120 Blackwell / sm_89 Ada Compatible)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float ptx_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    // 1 Newton-Raphson step for full FP32 unitarity precision
    r = r * (1.5f - 0.5f * x * r * r);
    return r;
}

__device__ __forceinline__ float ptx_silu(float x) {
    return x * ptx_rcp(1.0f + ptx_ex2(-x * kLog2E));
}

__device__ __forceinline__ uint2 pack_f16x4(float a, float b, float c, float d = 0.0f) {
    uint2 out;
    __half2 h01 = __floats2half2_rn(a, b);
    __half2 h23 = __floats2half2_rn(c, d);
    out.x = *reinterpret_cast<uint32_t*>(&h01);
    out.y = *reinterpret_cast<uint32_t*>(&h23);
    return out;
}

__device__ __forceinline__ void unpack_f16x4(uint2 v, float& a, float& b, float& c) {
    __half2 h01 = *reinterpret_cast<__half2*>(&v.x);
    __half2 h23 = *reinterpret_cast<__half2*>(&v.y);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    a = f01.x; b = f01.y; c = f23.x;
}

// Exact Cayley-Mobius Native-S^2 LLG Integrator in inline PTX
__device__ __forceinline__ float3 d_s2_llg_ptx(float3 s, float3 B, float c_om, float gam) {
    constexpr float inv_u2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = fmaf(B.x, B.x, fmaf(B.y, B.y, B.z * B.z));
    const float alpha = c_om * ptx_rsqrt(fmaf(c_om * c_om * inv_u2, b2, 1.0f));
    const float rx = alpha * B.x, ry = alpha * B.y, rz = alpha * B.z;
    // Step A: Cayley SO(3) rotation sr = Rot(r) s
    const float d = 2.0f * ptx_rcp(fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, 1.0f))));
    const float a0 = ry * s.z - rz * s.y;
    const float a1 = rz * s.x - rx * s.z;
    const float a2 = rx * s.y - ry * s.x;
    const float b0 = ry * a2 - rz * a1;
    const float b1 = rz * a0 - rx * a2;
    const float b2v = rx * a1 - ry * a0;
    const float srx = fmaf(d, a0 + b0, s.x);
    const float sry = fmaf(d, a1 + b1, s.y);
    const float srz = fmaf(d, a2 + b2v, s.z);
    // Step B: Stereographic Mobius boost
    const float sig = 0.5f * gam * ptx_rsqrt(1.0f + b2);
    const float px = sig * B.x, py = sig * B.y, pz = sig * B.z;
    const float p2 = fmaf(px, px, fmaf(py, py, pz * pz));
    const float p0 = fmaf(0.25f, p2, 1.0f);
    const float ps = fmaf(px, srx, fmaf(py, sry, pz * srz));
    const float c1 = fmaf(p0, p0, -p2);
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = ptx_rcp(fmaf(p0, p0, p2) + 2.0f * p0 * ps);
    return make_float3(
        fmaf(c1, srx, c2 * px) * inv_den,
        fmaf(c1, sry, c2 * py) * inv_den,
        fmaf(c1, srz, c2 * pz) * inv_den
    );
}

// Warp-synchronous Tensor Core MMA: D[16x8] = A[16x16] * B[16x8]^T + C[16x8]
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 1: Layer-0 SWAR Backgammon Hopf PDE + S^2 Embedding
// Launch: grid = ((B + 3) / 4), block = 128 (4 warps = 4 boards per block!)
// Each warp evaluates all 21 dice rolls IN PARALLEL across lanes 0..20!
// -----------------------------------------------------------------------------
struct BoardPack {
    int8_t b[26];
    int8_t pad[6]; // 32-byte aligned
};

__device__ __forceinline__ uint32_t d_roll_reach(
    uint32_t occ, uint32_t bar, uint32_t opp_made, int d1, int d2, bool down, uint32_t& dbl_reach)
{
    constexpr uint32_t kBM = 0x01FFFFFEu;
    const uint32_t open = kBM & ~opp_made;
    auto step = [&](uint32_t src, int d) -> uint32_t {
        return down ? ((src >> d) & open) : ((src << d) & open);
    };
    auto entry = [&](int d) -> uint32_t {
        const int pt = down ? (25 - d) : d;
        return (1u << pt) & open;
    };
    dbl_reach = 0u;
    if (bar >= 2) {
        uint32_t r = entry(d1) | entry(d2);
        if (d1 == d2) {
            uint32_t e = entry(d1);
            if (e) {
                uint32_t s2 = step(occ | e, d1);
                r |= e | s2 | step(s2, d1);
            }
        }
        return r;
    } else if (bar == 1) {
        uint32_t e1 = entry(d1), e2 = entry(d2);
        if (d1 == d2) {
            if (!e1) return 0u;
            uint32_t s2 = step(occ | e1, d1);
            uint32_t s3 = step(s2, d1);
            return e1 | s2 | s3 | step(s3, d1);
        }
        uint32_t r = 0u;
        if (e1) r |= e1 | step(occ | e1, d2);
        if (e2) r |= e2 | step(occ | e2, d1);
        return r;
    } else {
        if (d1 == d2) {
            uint32_t s1 = step(occ, d1);
            uint32_t s2 = step(s1, d1);
            uint32_t s3 = step(s2, d1);
            dbl_reach = s1;
            return s1 | s2 | s3 | step(s3, d1);
        }
        uint32_t s1 = step(occ, d1);
        uint32_t s2 = step(occ, d2);
        dbl_reach = s1 & s2;
        return s1 | s2 | step(s1, d2) | step(s2, d1);
    }
}

__global__ void k_cirno_l0_embed_ptx(
    const BoardPack* __restrict__ boards,
    const DeviceWeights* __restrict__ W,
    int B,
    uint2* __restrict__ S0_out,        // [B, H, 26]
    uint2* __restrict__ Scur_out,      // [B, H, 26]
    uint64_t* __restrict__ gmask_out,  // [B, 26]
    float* __restrict__ phi_out,       // [B, 32]
    uint8_t* __restrict__ omask_out,   // [B, 8]
    uint32_t* __restrict__ blot_out)   // [B] bitmask of blot points 1..24
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_idx   = blockIdx.x * 4 + warp_id;
    if (b_idx >= B) return;

    __shared__ int8_t s_b[4][32];
    __shared__ float  s_df[4][kN][kHopfFeats];

    if (lane < kN) s_b[warp_id][lane] = boards[b_idx].b[lane];
    __syncwarp();

    // Warp-parallel board bitmasks via __ballot_sync!
    const int8_t val = (lane < kN) ? s_b[warp_id][lane] : 0;
    const bool is_pt = (lane >= 1 && lane <= 24);
    const int mc = (lane == 25) ? int(val) : (is_pt && val > 0 ? int(val) : 0);
    const int oc = (lane == 0)  ? int(val) : (is_pt && val < 0 ? int(-val) : 0);

    const uint32_t my_occ  = __ballot_sync(0xFFFFFFFFu, is_pt && mc >= 1);
    const uint32_t my_made = __ballot_sync(0xFFFFFFFFu, is_pt && mc >= 2);
    const uint32_t my_blot = __ballot_sync(0xFFFFFFFFu, is_pt && mc == 1);
    const uint32_t op_occ  = __ballot_sync(0xFFFFFFFFu, is_pt && oc >= 1);
    const uint32_t op_made = __ballot_sync(0xFFFFFFFFu, is_pt && oc >= 2);
    const uint32_t op_blot = __ballot_sync(0xFFFFFFFFu, is_pt && oc == 1);

    const int my_bar = int(s_b[warp_id][25]);
    const int op_bar = int(s_b[warp_id][0]);
    const int my_max_pt = (my_bar > 0) ? 25 : (my_occ ? (31 - __clz(my_occ)) : 0);
    const int op_min_pt = (op_bar > 0) ? 0  : (op_occ ? (__ffs(op_occ) - 1) : 25);

    // Parallel 21-roll hit/cover/escape evaluation across lanes 0..20!
    uint32_t op_reach = 0u, op_dbl = 0u, my_reach = 0u, my_dbl = 0u;
    int rw = 0;
    int op_any_hit_lane = 0, my_any_hit_lane = 0;
    int my_esc_lane = 0, op_esc_lane = 0;
    if (lane < 21) {
        const int d1 = d_geo.dice_d1[lane], d2 = d_geo.dice_d2[lane];
        rw = d_geo.dice_w[lane];
        op_reach = d_roll_reach(op_occ, uint32_t(op_bar), my_made, d1, d2, false, op_dbl);
        my_reach = d_roll_reach(my_occ, uint32_t(my_bar), op_made, d1, d2, true,  my_dbl);
        if (op_reach & my_blot) op_any_hit_lane = rw;
        if (my_reach & op_blot) my_any_hit_lane = rw;

        // Escape probs
        if (my_max_pt <= 12) my_esc_lane = rw;
        else {
            auto clr = [&](int pt) { return pt >= 1 && !(op_made & (1u << pt)); };
            bool ok = (my_max_pt - d1 <= 18 && clr(my_max_pt - d1))
                   || (my_max_pt - d2 <= 18 && clr(my_max_pt - d2))
                   || (my_max_pt - d1 - d2 <= 18 && clr(my_max_pt - d1 - d2)
                       && (clr(my_max_pt - d1) || clr(my_max_pt - d2)));
            if (ok) my_esc_lane = rw;
        }
        if (op_min_pt >= 13) op_esc_lane = rw;
        else {
            auto clr = [&](int pt) { return pt <= 24 && !(my_made & (1u << pt)); };
            bool ok = (op_min_pt + d1 >= 7 && clr(op_min_pt + d1))
                   || (op_min_pt + d2 >= 7 && clr(op_min_pt + d2))
                   || (op_min_pt + d1 + d2 >= 7 && clr(op_min_pt + d1 + d2)
                       && (clr(op_min_pt + d1) || clr(op_min_pt + d2)));
            if (ok) op_esc_lane = rw;
        }
    }

    // Gather per-point hit/cover counts cleanly via warp shuffle (zero atomics!)
    int oh_pt = 0, mh_pt = 0, mc_pt = 0, oc_pt = 0;
    const uint32_t bit = is_pt ? (1u << lane) : 0u;
    #pragma unroll
    for (int r = 0; r < 21; ++r) {
        const uint32_t or_r = __shfl_sync(0xFFFFFFFFu, op_reach, r);
        const uint32_t od_r = __shfl_sync(0xFFFFFFFFu, op_dbl,   r);
        const uint32_t mr_r = __shfl_sync(0xFFFFFFFFu, my_reach, r);
        const uint32_t md_r = __shfl_sync(0xFFFFFFFFu, my_dbl,   r);
        const int      w_r  = __shfl_sync(0xFFFFFFFFu, rw,       r);
        if ((or_r & my_blot) & bit) oh_pt += w_r;
        if ((mr_r & op_blot) & bit) mh_pt += w_r;
        if ((mr_r | md_r) & bit)    mc_pt += w_r;
        if ((or_r | od_r) & bit)    oc_pt += w_r;
    }

    // Warp-reduce scalar sums (checkers, pips, break-contact, anchors, timing, waste, hits, escapes)
    auto warp_sum = [](int x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    };

    const int my_on = warp_sum(mc);
    const int op_on = warp_sum(oc);
    const int my_off = 15 - my_on;
    const int op_off = 15 - op_on;
    const int my_pips = warp_sum(mc * lane);
    const int op_pips = warp_sum(oc * (25 - lane));
    const int op_any_hit = warp_sum(op_any_hit_lane);
    const int my_any_hit = warp_sum(my_any_hit_lane);
    const int my_esc36   = warp_sum(my_esc_lane);
    const int op_esc36   = warp_sum(op_esc_lane);

    const int my_bc_pips = warp_sum((mc > 0 && lane > op_min_pt) ? mc * (lane - op_min_pt) : 0);
    const int op_bc_pips = warp_sum((oc > 0 && lane < my_max_pt) ? oc * (my_max_pt - lane) : 0);
    const int my_anc     = warp_sum((lane >= 19 && lane <= 24 && mc >= 2) ? 1 : 0);
    const int op_anc     = warp_sum((lane >= 1  && lane <= 6  && oc >= 2) ? 1 : 0);
    const int my_tim     = warp_sum((lane >= 7  && lane <= 18) ? mc * (lane - 6) : 0);
    const int op_tim     = warp_sum((lane >= 7  && lane <= 18) ? oc * (19 - lane) : 0);
    const int my_wst     = warp_sum((lane >= 1  && lane <= 3  && mc > 2) ? (mc - 2) * (4 - lane) : 0);
    const int op_wst     = warp_sum((lane >= 22 && lane <= 24 && oc > 2) ? (oc - 2) * (lane - 21) : 0);

    // Contiguous prime length at lane
    int my_plen = 0, op_plen = 0;
    if (is_pt && (my_made & bit)) {
        int lo = lane, hi = lane;
        while (lo > 1  && (my_made & (1u << (lo - 1)))) --lo;
        while (hi < 24 && (my_made & (1u << (hi + 1)))) ++hi;
        my_plen = hi - lo + 1;
    }
    if (is_pt && (op_made & bit)) {
        int lo = lane, hi = lane;
        while (lo > 1  && (op_made & (1u << (lo - 1)))) --lo;
        while (hi < 24 && (op_made & (1u << (hi + 1)))) ++hi;
        op_plen = hi - lo + 1;
    }
    auto warp_max = [](int x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x = max(x, __shfl_xor_sync(0xFFFFFFFFu, x, off));
        return x;
    };
    auto warp_min = [](int x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x = min(x, __shfl_xor_sync(0xFFFFFFFFu, x, off));
        return x;
    };
    const int my_max_p = warp_max(my_plen);
    const int op_max_p = warp_max(op_plen);
    const int op_p_front = warp_max((is_pt && op_plen >= 3) ? lane : 0);
    const int my_p_front = warp_min((is_pt && my_plen >= 3) ? lane : 25);
    const int my_out_h   = warp_sum((lane >= 7 && lane <= 25) ? mc : 0);
    const int op_out_h   = warp_sum((lane <= 18) ? oc : 0);
    const int my_xov     = warp_sum((lane == 25) ? (mc * 4) : (is_pt ? mc * ((lane - 1) / 6) : 0));
    const int op_xov     = warp_sum((lane == 0)  ? (oc * 4) : (is_pt ? oc * ((24 - lane) / 6) : 0));
    const int my_gaps    = warp_sum((lane >= 1 && lane <= 6  && mc == 0 && lane < my_max_pt) ? 1 : 0);
    const int op_gaps    = warp_sum((lane >= 19 && lane <= 24 && oc == 0 && lane > op_min_pt) ? 1 : 0);
    const int my_trapped = (op_p_front > 0)  ? warp_sum((lane <= 25 && lane > op_p_front) ? mc : 0) : 0;
    const int op_trapped = (my_p_front < 25) ? warp_sum((lane <= 24 && lane < my_p_front) ? oc : 0) : 0;
    const int my_in_oh_c = warp_sum((lane >= 19 && lane <= 25) ? mc : 0);
    const int op_in_mh_c = warp_sum((lane <= 6) ? oc : 0);
    const int my_bl_cnt  = __popc(my_blot);
    const int op_bl_cnt  = __popc(op_blot);
    const int my_hc = __popc(my_made & 0x7Eu);
    const int op_hc = __popc(op_made & 0x01F80000u);

    // Compute df[lane][18] + 2-bit dice-gauge gmask[lane] in parallel!
    if (lane < kN) {
        float* f = s_df[warp_id][lane];
        f[0] = (mc >= 1) ? 1.0f : 0.0f;
        f[1] = (mc >= 2) ? 1.0f : 0.0f;
        f[2] = (mc >= 3) ? 1.0f : 0.0f;
        f[3] = (mc >= 4) ? fminf(1.0f, float(mc - 3) * 0.25f) : 0.0f;
        f[4] = (oc >= 1) ? 1.0f : 0.0f;
        f[5] = (oc >= 2) ? 1.0f : 0.0f;
        f[6] = (oc >= 3) ? 1.0f : 0.0f;
        f[7] = (oc >= 4) ? fminf(1.0f, float(oc - 3) * 0.25f) : 0.0f;
        if (is_pt) {
            f[8]  = float(oh_pt) * (1.0f / 36.0f);
            f[9]  = float(mh_pt) * (1.0f / 36.0f);
            f[10] = float(mc_pt) * (1.0f / 36.0f);
            f[11] = float(oc_pt) * (1.0f / 36.0f);
            f[12] = fminf(1.0f, float(my_plen) * (1.0f / 6.0f));
            f[13] = fminf(1.0f, float(op_plen) * (1.0f / 6.0f));
            const uint32_t ma = (lane > 1)  ? (((1u << min(6, lane - 1)) - 1u) << max(1, lane - 6)) : 0u;
            const uint32_t oa = (lane < 24) ? (((1u << min(6, 24 - lane)) - 1u) << (lane + 1)) : 0u;
            f[14] = float(__popc(op_made & ma)) * (1.0f / 6.0f);
            f[15] = float(__popc(my_made & oa)) * (1.0f / 6.0f);
            f[16] = (mc > 0 && lane > op_min_pt) ? 1.0f : ((oc > 0 && lane < my_max_pt) ? -1.0f : 0.0f);
            f[17] = fmaxf(-1.0f, fminf(1.0f, float(mc * lane - oc * (25 - lane)) * 0.01f));
        } else if (lane == 25) {
            f[8] = f[9] = f[10] = f[11] = f[12] = f[13] = f[15] = 0.0f;
            f[14] = float(op_hc) * (1.0f / 6.0f);
            f[16] = (mc > 0) ? 1.0f : 0.0f;
            f[17] = fmaxf(-1.0f, fminf(1.0f, float(mc * 25) * 0.01f));
        } else {
            f[8] = f[9] = f[10] = f[11] = f[12] = f[13] = f[14] = 0.0f;
            f[15] = float(my_hc) * (1.0f / 6.0f);
            f[16] = (oc > 0) ? -1.0f : 0.0f;
            f[17] = fmaxf(-1.0f, fminf(1.0f, float(-oc * 25) * 0.01f));
        }

        // 2-bit dice-gauge mask gmask[lane]
        uint64_t gm = 0ULL;
        if (mc > 0 || oc > 0) {
            const int j_lo = max(1, lane - 12);
            const int j_hi = min(24, lane + 12);
            for (int j = j_lo; j <= j_hi; ++j) {
                if (j == lane) continue;
                int code = 0;
                if (mc > 0 && j < lane) {
                    const int dist = lane - j;
                    const bool jb = (op_made & (1u << j)) != 0u;
                    if (dist <= 6) code = jb ? 3 : 1;
                    else if (jb) code = 3;
                    else {
                        bool po = false;
                        for (int d1 = max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = lane - d1;
                            if (mid >= 1 && !(op_made & (1u << mid))) { po = true; break; }
                        }
                        code = po ? 2 : 3;
                    }
                } else if (oc > 0 && j > lane) {
                    const int dist = j - lane;
                    const bool jb = (my_made & (1u << j)) != 0u;
                    if (dist <= 6) code = jb ? 3 : 1;
                    else if (jb) code = 3;
                    else {
                        bool po = false;
                        for (int d1 = max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = lane + d1;
                            if (mid <= 24 && !(my_made & (1u << mid))) { po = true; break; }
                        }
                        code = po ? 2 : 3;
                    }
                }
                if (code) gm |= (uint64_t(code) << (2 * j));
            }
        }
        gmask_out[b_idx * kN + lane] = gm;
    }

    // Write phi[32], outcome_mask[6], blot_mask (1 lane per phi element!)
    const bool race  = (my_max_pt < op_min_pt);
    const bool bear  = (my_max_pt <= 6 && op_min_pt >= 19);
    const bool my_cr = (my_bar == 0 && s_b[warp_id][6] <= 0 &&
                        ((my_occ & 0x0007FF80u) == 0u) && ((my_occ & 0x01F80000u) != 0u));
    const bool op_cr = (op_bar == 0 && s_b[warp_id][19] >= 0 &&
                        ((op_occ & 0x0007FF80u) == 0u) && ((op_occ & 0x0000007Eu) != 0u));
    const bool crash = (!race) && (my_cr || op_cr);
    const bool op_in_mh = (op_bar > 0) || ((op_occ & 0x7Eu) != 0u);
    const bool my_in_oh = (my_bar > 0) || ((my_occ & 0x01F80000u) != 0u);

    // Keith count penalties (exact match to backgammon.h::KeithCounts)
    int my_kp = 0, op_kp = 0;
    if (s_b[warp_id][1] > 1) my_kp += (s_b[warp_id][1] - 1) * 2;
    if (s_b[warp_id][2] > 1) my_kp += (s_b[warp_id][2] - 1);
    if (s_b[warp_id][3] > 3) my_kp += (s_b[warp_id][3] - 3);
    if (s_b[warp_id][4] <= 0) ++my_kp;
    if (s_b[warp_id][5] <= 0) ++my_kp;
    if (s_b[warp_id][6] <= 0) ++my_kp;
    if (-s_b[warp_id][24] > 1) op_kp += (-s_b[warp_id][24] - 1) * 2;
    if (-s_b[warp_id][23] > 1) op_kp += (-s_b[warp_id][23] - 1);
    if (-s_b[warp_id][22] > 3) op_kp += (-s_b[warp_id][22] - 3);
    if (s_b[warp_id][21] >= 0) ++op_kp;
    if (s_b[warp_id][20] >= 0) ++op_kp;
    if (s_b[warp_id][19] >= 0) ++op_kp;
    const float keith_diff = float(op_pips + op_kp) - float(my_pips + my_kp);

    float ph = 0.0f;
    switch (lane) {
        case 0:  ph = 1.0f; break;
        case 1:  ph = race ? 1.0f : 0.0f; break;
        case 2:  ph = bear ? 1.0f : 0.0f; break;
        case 3:  ph = crash ? 1.0f : 0.0f; break;
        case 4:  ph = fminf(1.0f, float(my_pips) * 0.005f); break;
        case 5:  ph = fminf(1.0f, float(op_pips) * 0.005f); break;
        case 6:  ph = fmaxf(-1.0f, fminf(1.0f, float(op_pips - my_pips) * (1.0f / 60.0f))); break;
        case 7:  ph = float(my_off) * (1.0f / 15.0f); break;
        case 8:  ph = float(op_off) * (1.0f / 15.0f); break;
        case 9:  ph = (my_off == 0) ? 1.0f : 0.0f; break;
        case 10: ph = (op_off == 0) ? 1.0f : 0.0f; break;
        case 11: ph = (my_off == 0 && my_in_oh) ? 1.0f : 0.0f; break;
        case 12: ph = (op_off == 0 && op_in_mh) ? 1.0f : 0.0f; break;
        case 13: ph = fminf(1.0f, float(my_bar) * 0.25f); break;
        case 14: ph = fminf(1.0f, float(op_bar) * 0.25f); break;
        case 15: ph = float(my_hc) * (1.0f / 6.0f); break;
        case 16: ph = float(op_hc) * (1.0f / 6.0f); break;
        case 17: ph = fminf(1.0f, float(my_max_p) * (1.0f / 6.0f)); break;
        case 18: ph = fminf(1.0f, float(op_max_p) * (1.0f / 6.0f)); break;
        case 19: ph = float(op_any_hit) * (1.0f / 36.0f); break;
        case 20: ph = float(my_any_hit) * (1.0f / 36.0f); break;
        case 21: ph = fmaxf(-1.0f, fminf(1.0f, float(op_bc_pips - my_bc_pips) * 0.01f)); break;
        case 22: ph = fminf(1.0f, float(my_anc) * (1.0f / 3.0f)); break;
        case 23: ph = fminf(1.0f, float(op_anc) * (1.0f / 3.0f)); break;
        case 24: ph = fmaxf(-1.0f, fminf(1.0f, keith_diff * (1.0f / 60.0f))); break;
        case 25: ph = (my_bar > 0) ? float(op_hc * op_hc) * (1.0f / 36.0f) : 0.0f; break;
        case 26: ph = (op_bar > 0) ? float(my_hc * my_hc) * (1.0f / 36.0f) : 0.0f; break;
        case 27: ph = race ? 1.0f : float(my_esc36) * (1.0f / 36.0f); break;
        case 28: ph = race ? 1.0f : float(op_esc36) * (1.0f / 36.0f); break;
        case 29: ph = fminf(1.0f, float(my_tim) * (1.0f / 120.0f)); break;
        case 30: ph = fminf(1.0f, float(op_tim) * (1.0f / 120.0f)); break;
        case 31: ph = fmaxf(-1.0f, fminf(1.0f, float(my_wst - op_wst) * (1.0f / 30.0f))); break;
    }
    phi_out[b_idx * kPhaseDim + lane] = ph;
    if (lane < 16) {
        const float keith_my = float(my_pips + my_kp);
        const float keith_op = float(op_pips + op_kp);
        float ph2 = 0.0f;
        switch (lane) {
            case 0:  ph2 = fmaxf(-1.0f, fminf(1.0f, float(op_pips - my_pips) * ptx_rsqrt(float(my_pips + op_pips) + 4.0f) * 0.2f)); break;
            case 1:  ph2 = fmaxf(-1.0f, fminf(1.0f, (keith_op - keith_my) * ptx_rsqrt(keith_my + keith_op + 4.0f) * 0.2f)); break;
            case 2:  ph2 = ((my_on & 1) != 0) ? 1.0f : -1.0f; break;
            case 3:  ph2 = ((op_on & 1) != 0) ? 1.0f : -1.0f; break;
            case 4:  ph2 = float(my_out_h) * (1.0f / 15.0f); break;
            case 5:  ph2 = float(op_out_h) * (1.0f / 15.0f); break;
            case 6:  ph2 = fminf(1.0f, float(my_xov) * (1.0f / 30.0f)); break;
            case 7:  ph2 = fminf(1.0f, float(op_xov) * (1.0f / 30.0f)); break;
            case 8:  ph2 = float(my_gaps) * (1.0f / 6.0f); break;
            case 9:  ph2 = float(op_gaps) * (1.0f / 6.0f); break;
            case 10: ph2 = fminf(1.0f, float(my_trapped) * 0.2f); break;
            case 11: ph2 = fminf(1.0f, float(op_trapped) * 0.2f); break;
            case 12: ph2 = fminf(1.0f, float(my_in_oh_c) * 0.2f); break;
            case 13: ph2 = fminf(1.0f, float(op_in_mh_c) * 0.2f); break;
            case 14: ph2 = fminf(1.0f, float(my_bl_cnt) * 0.2f); break;
            case 15: ph2 = fminf(1.0f, float(op_bl_cnt) * 0.2f); break;
        }
        phi_out[b_idx * kPhaseDim + 32 + lane] = ph2;
    }
    if (lane == 0) {
        omask_out[b_idx * 8 + 0] = (op_off == 0 && op_in_mh) ? 1 : 0;
        omask_out[b_idx * 8 + 1] = (op_off == 0) ? 1 : 0;
        omask_out[b_idx * 8 + 2] = 1;
        omask_out[b_idx * 8 + 3] = 1;
        omask_out[b_idx * 8 + 4] = (my_off == 0) ? 1 : 0;
        omask_out[b_idx * 8 + 5] = (my_off == 0 && my_in_oh) ? 1 : 0;
        blot_out[b_idx] = (my_blot | op_blot);
    }

    // S^2 Embedding: lane i = 0..25 computes all 24 heads of node i -> head-major uint2!
    if (lane < kN) {
        const float* fi = s_df[warp_id][lane];
        for (int h = 0; h < kH; ++h) {
            float e0 = W->pos_emb[lane * kD + 3 * h + 0];
            float e1 = W->pos_emb[lane * kD + 3 * h + 1];
            float e2 = W->pos_emb[lane * kD + 3 * h + 2];
            #pragma unroll
            for (int k = 0; k < kHopfFeats; ++k) {
                const float fv = fi[k];
                if (fv != 0.0f) {
                    const float* hw = W->hopf_w + k * kD + 3 * h;
                    e0 = fmaf(fv, hw[0], e0);
                    e1 = fmaf(fv, hw[1], e1);
                    e2 = fmaf(fv, hw[2], e2);
                }
            }
            const float inv = ptx_rsqrt(fmaf(e0, e0, fmaf(e1, e1, fmaf(e2, e2, 1e-12f))));
            const uint2 pk = pack_f16x4(e0 * inv, e1 * inv, e2 * inv);
            const size_t idx = (size_t(b_idx) * kH + h) * kN + lane;
            S0_out[idx]   = pk;
            Scur_out[idx] = pk;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Single-Warp Zero-SMEM __shfl_sync 26-Node S^2 Flash Attention + LLG
// Launch: grid = (B, 3), block = 256 (8 warps = 8 heads/block, 3 blocks = 24 heads)
// Every lane i=0..25 holds node i in registers and exchanges K/V via __shfl_sync!
// -----------------------------------------------------------------------------
__global__ void k_cirno_attn_ptx(
    const uint2* __restrict__ Scur,       // [B, H, 26]
    const uint64_t* __restrict__ gmask,   // [B, 26]
    const DeviceWeights* __restrict__ W,
    int stage,
    int B,
    uint2* __restrict__ Smid)             // [B, H, 26]
{
    const int b_idx = blockIdx.x;
    if (b_idx >= B) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int h       = blockIdx.y * 8 + warp_id;
    if (h >= kH) return;

    const auto& st = W->st[stage];
    const size_t base = (size_t(b_idx) * kH + h) * kN;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    uint64_t gm = 0ULL;
    if (lane < kN) {
        unpack_f16x4(Scur[base + lane], sx, sy, sz);
        gm = gmask[b_idx * kN + lane];
    }

    const float* M  = st.Mqk_log2[h];
    const float* V  = st.Vmat[h];
    const float* wg = st.wg_log2[h];
    const float* Ei = (lane < kN) ? &st.Efull_log2[h][lane * kNPad] : nullptr;

    const float q0 = fmaf(M[0], sx, fmaf(M[1], sy, M[2] * sz));
    const float q1 = fmaf(M[3], sx, fmaf(M[4], sy, M[5] * sz));
    const float q2 = fmaf(M[6], sx, fmaf(M[7], sy, M[8] * sz));

    // Single-pass online softmax + pure register-to-register __shfl_sync!
    float mx = -1e30f;
    float sm = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;

    #pragma unroll
    for (int j = 0; j < kN; ++j) {
        const float jx = __shfl_sync(0xFFFFFFFFu, sx, j);
        const float jy = __shfl_sync(0xFFFFFFFFu, sy, j);
        const float jz = __shfl_sync(0xFFFFFFFFu, sz, j);
        if (lane < kN) {
            const float z = fmaf(q0, jx, fmaf(q1, jy, fmaf(q2, jz, Ei[j]))) + wg[(gm >> (2 * j)) & 3ULL];
            if (z > mx) {
                const float sc = ptx_ex2(mx - z);
                sm = fmaf(sm, sc, 1.0f);
                u0 = fmaf(u0, sc, jx);
                u1 = fmaf(u1, sc, jy);
                u2 = fmaf(u2, sc, jz);
                mx = z;
            } else {
                const float w = ptx_ex2(z - mx);
                sm += w;
                u0 = fmaf(w, jx, u0);
                u1 = fmaf(w, jy, u1);
                u2 = fmaf(w, jz, u2);
            }
        }
    }

    if (lane < kN) {
        const float inv_sm = ptx_rcp(sm);
        u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
        const float3 Bv = make_float3(
            fmaf(V[0], u0, fmaf(V[1], u1, V[2] * u2)),
            fmaf(V[3], u0, fmaf(V[4], u1, V[5] * u2)),
            fmaf(V[6], u0, fmaf(V[7], u1, V[8] * u2)));
        const float3 so = d_s2_llg_ptx(make_float3(sx, sy, sz), Bv, st.com_a[h], st.gam_a[h]);
        Smid[base + lane] = pack_f16x4(so.x, so.y, so.z);
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: 100% Register-to-Register m16n8k16 Axial Reaction MLP + Mix LLG
// Launch: grid = B, block = 128 (4 warps: 2 M-tiles x 2 N-tiles for 32x16!)
// K-sliced hidden loop (16 -> 48 -> 16) with inline PTX SiLU & chunked LLG epilogue
// -----------------------------------------------------------------------------
__global__ void k_cirno_react_llg_ptx(
    const uint2* __restrict__ Smid,    // [B, H, 26]
    const uint2* __restrict__ S0,      // [B, H, 26]
    const DeviceWeights* __restrict__ W,
    int stage,
    int B,
    uint2* __restrict__ Scur)          // [B, H, 26]
{
    const int b_idx = blockIdx.x;
    if (b_idx >= B) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const auto& st = W->st[stage];

    // Bank-free SMEM transpose buffers: [32][82] (2 * 5248 B = 10.25 KB!)
    __shared__ __half s_Sm[kNPad][kSmStride];
    __shared__ __half s_S0[kNPad][kSmStride];
    __shared__ __half s_ax[kNPad][20];   // [32][16] +4 pad
    __shared__ __half s_dn[kNPad][20];   // [32][16] +4 pad
    __shared__ float  s_bm[kNPad][25];   // 3-group chunked epilogue (24 dims/group, odd stride=25)

    // 1. Cooperative transpose head-major uint2 [24, 26] -> square-major FP16 [32, 80]
    for (int idx = tid; idx < kNPad * kDPad; idx += 128) {
        const int r = idx / kDPad;
        const int d = idx % kDPad;
        s_Sm[r][d] = __float2half(0.0f);
        s_S0[r][d] = __float2half(0.0f);
    }
    __syncthreads();
    for (int idx = tid; idx < kH * kN; idx += 128) {
        const int h = idx / kN;
        const int n = idx % kN;
        const size_t g = (size_t(b_idx) * kH + h) * kN + n;
        float x, y, z;
        unpack_f16x4(Smid[g], x, y, z);
        s_Sm[n][3 * h + 0] = __float2half(x);
        s_Sm[n][3 * h + 1] = __float2half(y);
        s_Sm[n][3 * h + 2] = __float2half(z);
        unpack_f16x4(S0[g], x, y, z);
        s_S0[n][3 * h + 0] = __float2half(x);
        s_S0[n][3 * h + 1] = __float2half(y);
        s_S0[n][3 * h + 2] = __float2half(z);
    }
    __syncthreads();

    // MMA lane-to-element coordinates for m16n8k16
    const int g_id = lane >> 2;        // 0..7
    const int t_id = lane & 3;         // 0..3
    const int r0   = g_id;             // 0..7
    const int r1   = g_id + 8;         // 8..15
    const int c0   = t_id * 2;         // 0,2,4,6
    const int c1   = c0 + 1;           // 1,3,5,7

    // Helper: pack A[16x16] fragment from SMEM[row][k_off..k_off+15]
    auto load_a_frag = [&](const __half* base_ptr, int stride, int m_base, int k_base,
                           uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
        const __half* p0 = base_ptr + (m_base + r0) * stride + k_base;
        const __half* p1 = base_ptr + (m_base + r1) * stride + k_base;
        a0 = *reinterpret_cast<const uint32_t*>(p0 + t_id * 2);
        a1 = *reinterpret_cast<const uint32_t*>(p1 + t_id * 2);
        a2 = *reinterpret_cast<const uint32_t*>(p0 + t_id * 2 + 8);
        a3 = *reinterpret_cast<const uint32_t*>(p1 + t_id * 2 + 8);
    };
    // Helper: pack B[16x8]^T (stored row-major as W[N_out, K_in]) fragment
    auto load_b_frag = [&](const __half* w_ptr, int k_stride, int n_base, int k_base,
                           uint32_t& b0, uint32_t& b1) {
        const __half* wn = w_ptr + (n_base + g_id) * k_stride + k_base;
        b0 = *reinterpret_cast<const uint32_t*>(wn + t_id * 2);
        b1 = *reinterpret_cast<const uint32_t*>(wn + t_id * 2 + 8);
    };

    // 2. Layer 1: ax[32, 16] = Smid[32, 80] @ pin_mid^T + S0[32, 80] @ pin_s0^T
    //    4 warps own disjoint (m_tile in {0,16}, n_tile in {0,8})!
    const int m_tile = (wid >> 1) * 16;
    const int n_tile = (wid & 1) * 8;
    float ax0 = 0.0f, ax1 = 0.0f, ax2 = 0.0f, ax3 = 0.0f;
    #pragma unroll
    for (int kb = 0; kb < kDPad; kb += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        load_a_frag(&s_Sm[0][0], kSmStride, m_tile, kb, a0, a1, a2, a3);
        load_b_frag(st.pin_mid, kDPad, n_tile, kb, b0, b1);
        mma_m16n8k16_f16(ax0, ax1, ax2, ax3, a0, a1, a2, a3, b0, b1, ax0, ax1, ax2, ax3);

        load_a_frag(&s_S0[0][0], kSmStride, m_tile, kb, a0, a1, a2, a3);
        load_b_frag(st.pin_s0, kDPad, n_tile, kb, b0, b1);
        mma_m16n8k16_f16(ax0, ax1, ax2, ax3, a0, a1, a2, a3, b0, b1, ax0, ax1, ax2, ax3);
    }
    s_ax[m_tile + r0][n_tile + c0] = __float2half(ax0);
    s_ax[m_tile + r0][n_tile + c1] = __float2half(ax1);
    s_ax[m_tile + r1][n_tile + c0] = __float2half(ax2);
    s_ax[m_tile + r1][n_tile + c1] = __float2half(ax3);
    __syncthreads();

    // 3. Fused K-Sliced Hidden MLP: ax[32,16] -> hid[32,48] (SiLU) -> dn[32,16] + ax + b_dn
    //    Keep dn pre-seeded in registers with ax + b_dn, process 16 hidden channels/slice!
    float dn0 = ax0 + st.b_dn[n_tile + c0];
    float dn1 = ax1 + st.b_dn[n_tile + c1];
    float dn2 = ax2 + st.b_dn[n_tile + c0];
    float dn3 = ax3 + st.b_dn[n_tile + c1];

    uint32_t ax_a0, ax_a1, ax_a2, ax_a3;
    load_a_frag(&s_ax[0][0], 20, m_tile, 0, ax_a0, ax_a1, ax_a2, ax_a3);

    #pragma unroll
    for (int ks = 0; ks < kDhid; ks += 16) {
        uint32_t b0, b1, b2, b3;
        load_b_frag(st.W_up, kRax, ks + 0, 0, b0, b1);
        load_b_frag(st.W_up, kRax, ks + 8, 0, b2, b3);
        float h0 = st.b_up[ks + c0], h1 = st.b_up[ks + c1], h2 = st.b_up[ks + c0], h3 = st.b_up[ks + c1];
        float h4 = st.b_up[ks + 8 + c0], h5 = st.b_up[ks + 8 + c1], h6 = st.b_up[ks + 8 + c0], h7 = st.b_up[ks + 8 + c1];
        mma_m16n8k16_f16(h0, h1, h2, h3, ax_a0, ax_a1, ax_a2, ax_a3, b0, b1, h0, h1, h2, h3);
        mma_m16n8k16_f16(h4, h5, h6, h7, ax_a0, ax_a1, ax_a2, ax_a3, b2, b3, h4, h5, h6, h7);
        // Inline PTX SiLU & pack directly into next MMA's A-fragment (ZERO SMEM round-trip!)
        __half2 p0 = __floats2half2_rn(ptx_silu(h0), ptx_silu(h1));
        __half2 p1 = __floats2half2_rn(ptx_silu(h2), ptx_silu(h3));
        __half2 p2 = __floats2half2_rn(ptx_silu(h4), ptx_silu(h5));
        __half2 p3 = __floats2half2_rn(ptx_silu(h6), ptx_silu(h7));
        uint32_t ha0 = *reinterpret_cast<uint32_t*>(&p0);
        uint32_t ha1 = *reinterpret_cast<uint32_t*>(&p1);
        uint32_t ha2 = *reinterpret_cast<uint32_t*>(&p2);
        uint32_t ha3 = *reinterpret_cast<uint32_t*>(&p3);
        uint32_t db0, db1;
        load_b_frag(st.W_dn, kDhid, n_tile, ks, db0, db1);
        mma_m16n8k16_f16(dn0, dn1, dn2, dn3, ha0, ha1, ha2, ha3, db0, db1, dn0, dn1, dn2, dn3);
    }

    s_dn[m_tile + r0][n_tile + c0] = __float2half(dn0);
    s_dn[m_tile + r0][n_tile + c1] = __float2half(dn1);
    s_dn[m_tile + r1][n_tile + c0] = __float2half(dn2);
    s_dn[m_tile + r1][n_tile + c1] = __float2half(dn3);
    __syncthreads();

    // 4. Layer 4: 3-Group Chunked Epilogue (24 dims = 8 heads/group) + Fused Mix LLG!
    uint32_t dn_a0, dn_a1, dn_a2, dn_a3;
    load_a_frag(&s_dn[0][0], 20, m_tile, 0, dn_a0, dn_a1, dn_a2, dn_a3);

    #pragma unroll
    for (int grp = 0; grp < 3; ++grp) {
        const int d_base = grp * 24;
        // 3 N-tiles of 8 dims across 2 warps per M-tile (n_tile in {0, 8}, plus extra tile 16 by wid%2==0)
        for (int nt = n_tile; nt < 24; nt += 16) {
            const int d0 = d_base + nt + c0;
            const int d1 = d_base + nt + c1;
            float y0 = st.b_out[d0], y1 = st.b_out[d1], y2 = st.b_out[d0], y3 = st.b_out[d1];
            uint32_t qb0, qb1;
            load_b_frag(st.Q_out, kRax, d_base + nt, 0, qb0, qb1);
            mma_m16n8k16_f16(y0, y1, y2, y3, dn_a0, dn_a1, dn_a2, dn_a3, qb0, qb1, y0, y1, y2, y3);
            s_bm[m_tile + r0][nt + c0] = y0;
            s_bm[m_tile + r0][nt + c1] = y1;
            s_bm[m_tile + r1][nt + c0] = y2;
            s_bm[m_tile + r1][nt + c1] = y3;
        }
        __syncthreads();

        // Fused Mix LLG & head-major coalesced writeback for 8 heads x 26 nodes = 208 threads
        for (int idx = tid; idx < 8 * kN; idx += 128) {
            const int lh = idx / kN;
            const int n  = idx % kN;
            const int h  = grp * 8 + lh;
            const size_t g = (size_t(b_idx) * kH + h) * kN + n;
            float sx, sy, sz;
            unpack_f16x4(Smid[g], sx, sy, sz);
            const float3 Bv = make_float3(s_bm[n][3 * lh + 0], s_bm[n][3 * lh + 1], s_bm[n][3 * lh + 2]);
            const float3 so = d_s2_llg_ptx(make_float3(sx, sy, sz), Bv, st.com_m[h], st.gam_m[h]);
            Scur[g] = pack_f16x4(so.x, so.y, so.z);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: 2-Level Kadanoff Multigrid V-Cycle (26 -> 8 -> 26)
// Launch: grid = (B, 3), block = 256 (8 warps = 8 heads/block)
// -----------------------------------------------------------------------------
__global__ void k_cirno_vcycle_ptx(
    uint2* __restrict__ Scur,            // [B, H, 26] in-place update
    const uint32_t* __restrict__ blot_m, // [B]
    const DeviceWeights* __restrict__ W,
    int B)
{
    const int b_idx = blockIdx.x;
    if (b_idx >= B) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int h       = blockIdx.y * 8 + warp_id;
    if (h >= kH) return;

    const size_t base = (size_t(b_idx) * kH + h) * kN;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    if (lane < kN) unpack_f16x4(Scur[base + lane], sx, sy, sz);

    // Compute M_vc[8][3] in shared memory per warp (8 * 8 * 3 * 4 = 768 B!)
    __shared__ float s_mvc[8][kVcNodes][3];
    if (lane < kVcNodes) {
        s_mvc[warp_id][lane][0] = 0.0f;
        s_mvc[warp_id][lane][1] = 0.0f;
        s_mvc[warp_id][lane][2] = 0.0f;
    }
    __syncwarp();

    // Regions 0..5 via lane 0..5, R6 (blots) via lane 6, R7 (global) via lane 7
    const uint32_t bmask = blot_m[b_idx];
    for (int r = 0; r < kNumRegs; ++r) {
        const int len = d_geo.reg_len[r];
        const float inv_l = ptx_rcp(float(len));
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
        for (int t = 0; t < len; ++t) {
            const int sq = d_geo.reg_sq[r][t];
            const int sl = d_geo.reg_slot[r][t];
            const float jx = __shfl_sync(0xFFFFFFFFu, sx, sq);
            const float jy = __shfl_sync(0xFFFFFFFFu, sy, sq);
            const float jz = __shfl_sync(0xFFFFFFFFu, sz, sq);
            if (lane == 0) {
                const float* R = (sl < kVcUntied) ? W->Rmat_vc[sl][h] : W->Rmat[sl][h];
                m0 += inv_l * fmaf(R[0], jx, fmaf(R[1], jy, R[2] * jz));
                m1 += inv_l * fmaf(R[3], jx, fmaf(R[4], jy, R[5] * jz));
                m2 += inv_l * fmaf(R[6], jx, fmaf(R[7], jy, R[8] * jz));
            }
        }
        if (lane == 0) { s_mvc[warp_id][r][0] = m0; s_mvc[warp_id][r][1] = m1; s_mvc[warp_id][r][2] = m2; }
    }
    // R6: blot pool + R7: global mean via warp reduction!
    const bool is_blot = (lane >= 1 && lane <= 24 && ((bmask >> lane) & 1u));
    auto wsum_f = [](float x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    };
    const int nb = __popc(bmask & 0x01FFFFFEu);
    const float ib = (nb > 0) ? ptx_rcp(float(nb)) : 0.0f;
    const float bx = wsum_f(is_blot ? sx : 0.0f) * ib;
    const float by = wsum_f(is_blot ? sy : 0.0f) * ib;
    const float bz = wsum_f(is_blot ? sz : 0.0f) * ib;
    const float gx = wsum_f(sx) * (1.0f / float(kN));
    const float gy = wsum_f(sy) * (1.0f / float(kN));
    const float gz = wsum_f(sz) * (1.0f / float(kN));
    if (lane == 0) {
        s_mvc[warp_id][6][0] = bx; s_mvc[warp_id][6][1] = by; s_mvc[warp_id][6][2] = bz;
        s_mvc[warp_id][7][0] = gx; s_mvc[warp_id][7][1] = gy; s_mvc[warp_id][7][2] = gz;
    }
    __syncwarp();

    // Prolongation (8 -> 26) + S^2 LLG!
    if (lane < kN) {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        #pragma unroll
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = W->w_vc[h][c];
            const int i0 = d_geo.vc_idx[lane][c][0], i1 = d_geo.vc_idx[lane][c][1];
            const float w0 = d_geo.vc_wt[lane][c][0], w1 = d_geo.vc_wt[lane][c][1];
            b0 = fmaf(wc, fmaf(w0, s_mvc[warp_id][i0][0], w1 * s_mvc[warp_id][i1][0]), b0);
            b1 = fmaf(wc, fmaf(w0, s_mvc[warp_id][i0][1], w1 * s_mvc[warp_id][i1][1]), b1);
            b2 = fmaf(wc, fmaf(w0, s_mvc[warp_id][i0][2], w1 * s_mvc[warp_id][i1][2]), b2);
        }
        const float3 so = d_s2_llg_ptx(make_float3(sx, sy, sz), make_float3(b0, b1, b2), W->com_vc[h], W->gam_vc[h]);
        Scur[base + lane] = pack_f16x4(so.x, so.y, so.z);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Fused Final Restriction + 6-Region Macro-Spinor PDE + Thin Readouts
// Launch: grid = B, block = 192 (6 warps = 24 quarter-warp 8-lane groups = 24 heads!)
// -----------------------------------------------------------------------------
__global__ void k_cirno_macro_readout_ptx(
    const uint2* __restrict__ Scur,      // [B, H, 26]
    const float* __restrict__ phi_in,    // [B, 32]
    const uint8_t* __restrict__ omask_in,// [B, 8]
    const DeviceWeights* __restrict__ W,
    int B,
    BgEval* __restrict__ out_eval)       // [B]
{
    const int b_idx = blockIdx.x;
    if (b_idx >= B) return;
    const int tid = threadIdx.x; // 0..191

    __shared__ float s_Mraw[kNumRegs][kD];
    __shared__ float s_M0[kNumRegs][kD];
    __shared__ float s_Mcur[kNumRegs][kD];
    __shared__ float s_Mmid[kNumRegs][kD];
    __shared__ float s_Mglb[kD];
    __shared__ float s_phi[kPhaseDim];
    __shared__ float s_ax_phi[kRaxM];
    __shared__ float s_max[kNumRegs][kRaxM];
    __shared__ float s_mhid[kNumRegs][kDhidM];
    __shared__ float s_mdn[kNumRegs][kRaxM];
    __shared__ float s_zval[kValFeat];

    if (tid < kPhaseDim) s_phi[tid] = phi_in[b_idx * kPhaseDim + tid];
    __syncthreads();

    // 1. Final Kadanoff Restriction (26 -> 6 regions) + M_glb
    //    144 threads map 1-to-1 to (r in 0..5, h in 0..23)!
    if (tid < kNumRegs * kH) {
        const int r = tid / kH;
        const int h = tid % kH;
        const size_t base = (size_t(b_idx) * kH + h) * kN;
        const int len = d_geo.reg_len[r];
        const float inv_l = ptx_rcp(float(len));
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
        for (int t = 0; t < len; ++t) {
            const int sq = d_geo.reg_sq[r][t];
            const int sl = d_geo.reg_slot[r][t];
            float sx, sy, sz;
            unpack_f16x4(Scur[base + sq], sx, sy, sz);
            const float* R = W->Rmat[sl][h];
            m0 += inv_l * fmaf(R[0], sx, fmaf(R[1], sy, R[2] * sz));
            m1 += inv_l * fmaf(R[3], sx, fmaf(R[4], sy, R[5] * sz));
            m2 += inv_l * fmaf(R[6], sx, fmaf(R[7], sy, R[8] * sz));
        }
        s_Mraw[r][3 * h + 0] = m0;
        s_Mraw[r][3 * h + 1] = m1;
        s_Mraw[r][3 * h + 2] = m2;
        const float x0 = m0 + W->m_tbias[r * kD + 3 * h + 0];
        const float x1 = m1 + W->m_tbias[r * kD + 3 * h + 1];
        const float x2 = m2 + W->m_tbias[r * kD + 3 * h + 2];
        const float inv = ptx_rsqrt(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, 1e-12f))));
        s_M0[r][3 * h + 0] = s_Mcur[r][3 * h + 0] = x0 * inv;
        s_M0[r][3 * h + 1] = s_Mcur[r][3 * h + 1] = x1 * inv;
        s_M0[r][3 * h + 2] = s_Mcur[r][3 * h + 2] = x2 * inv;
    }
    // Threads 144..167 compute M_glb for heads 0..23; threads 168..179 compute ax_phi[0..11]
    if (tid >= 144 && tid < 168) {
        const int h = tid - 144;
        const size_t base = (size_t(b_idx) * kH + h) * kN;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
        for (int i = 0; i < kN; ++i) {
            float sx, sy, sz;
            unpack_f16x4(Scur[base + i], sx, sy, sz);
            g0 += sx; g1 += sy; g2 += sz;
        }
        s_Mglb[3 * h + 0] = g0 * (1.0f / float(kN));
        s_Mglb[3 * h + 1] = g1 * (1.0f / float(kN));
        s_Mglb[3 * h + 2] = g2 * (1.0f / float(kN));
    }
    if (tid >= 168 && tid < 168 + kRaxM) {
        const int r = tid - 168;
        float acc = 0.0f;
        const float* wp = W->m_pphi + r * kPhaseDim;
        for (int p = 0; p < kPhaseDim; ++p) acc = fmaf(wp[p], s_phi[p], acc);
        s_ax_phi[r] = acc;
    }
    __syncthreads();

    // 2. 6-Region Front Macro-Spinor PDE (Km ticks)
    //    Quarter-warp 8-lane groups: 192 threads = 24 groups of 8 lanes = ALL 24 HEADS CONCURRENTLY!
    const int grp_h   = tid >> 3;  // 0..23
    const int reg_l   = tid & 7;   // 0..5 active regions
    const int grp_base = (tid & 31) & ~7;

    for (int km = 0; km < W->Km; ++km) {
        // Macro S^2 Attention via zero-SMEM 8-lane __shfl_sync!
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        if (reg_l < kNumRegs) {
            sx = s_Mcur[reg_l][3 * grp_h + 0];
            sy = s_Mcur[reg_l][3 * grp_h + 1];
            sz = s_Mcur[reg_l][3 * grp_h + 2];
        }
        const float* M = W->m_Mqk_log2[grp_h];
        const float* V = W->m_Vmat[grp_h];
        const float q0 = fmaf(M[0], sx, fmaf(M[1], sy, M[2] * sz));
        const float q1 = fmaf(M[3], sx, fmaf(M[4], sy, M[5] * sz));
        const float q2 = fmaf(M[6], sx, fmaf(M[7], sy, M[8] * sz));
        float mx = -1e30f, sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < kNumRegs; ++j) {
            const float jx = __shfl_sync(0xFFFFFFFFu, sx, grp_base + j);
            const float jy = __shfl_sync(0xFFFFFFFFu, sy, grp_base + j);
            const float jz = __shfl_sync(0xFFFFFFFFu, sz, grp_base + j);
            if (reg_l < kNumRegs) {
                const float z = fmaf(q0, jx, fmaf(q1, jy, fmaf(q2, jz, W->m_Emac_log2[grp_h][reg_l * 8 + j])));
                if (z > mx) {
                    const float sc = ptx_ex2(mx - z);
                    sm = fmaf(sm, sc, 1.0f);
                    u0 = fmaf(u0, sc, jx); u1 = fmaf(u1, sc, jy); u2 = fmaf(u2, sc, jz);
                    mx = z;
                } else {
                    const float w = ptx_ex2(z - mx);
                    sm += w;
                    u0 = fmaf(w, jx, u0); u1 = fmaf(w, jy, u1); u2 = fmaf(w, jz, u2);
                }
            }
        }
        if (reg_l < kNumRegs) {
            const float inv_sm = ptx_rcp(sm);
            u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
            const float3 Bv = make_float3(
                fmaf(V[0], u0, fmaf(V[1], u1, V[2] * u2)),
                fmaf(V[3], u0, fmaf(V[4], u1, V[5] * u2)),
                fmaf(V[6], u0, fmaf(V[7], u1, V[8] * u2)));
            const float3 so = d_s2_llg_ptx(make_float3(sx, sy, sz), Bv, W->m_com_a[grp_h], W->m_gam_a[grp_h]);
            s_Mmid[reg_l][3 * grp_h + 0] = so.x;
            s_Mmid[reg_l][3 * grp_h + 1] = so.y;
            s_Mmid[reg_l][3 * grp_h + 2] = so.z;
        }
        __syncthreads();

        // Macro Reaction MLP (6 warps = 1 warp per region r=0..5!)
        const int r_w = tid >> 5;   // 0..5 (1 warp per region!)
        const int wl  = tid & 31;   // 0..31
        if (wl < kRaxM) {
            const float* pm = W->m_pin + wl * (2 * kD);
            const float* p0 = pm + kD;
            float acc = s_ax_phi[wl];
            for (int d = 0; d < kD; ++d) acc = fmaf(pm[d], s_Mmid[r_w][d], fmaf(p0[d], s_M0[r_w][d], acc));
            s_max[r_w][wl] = acc;
        }
        __syncwarp();
        {
            const float* wu = W->m_Wup + wl * kRaxM;
            float acc = W->m_bup[wl];
            #pragma unroll
            for (int r = 0; r < kRaxM; ++r) acc = fmaf(wu[r], s_max[r_w][r], acc);
            s_mhid[r_w][wl] = ptx_silu(acc);
        }
        __syncwarp();
        if (wl < kRaxM) {
            const float* wd = W->m_Wdn + wl * kDhidM;
            float acc = s_max[r_w][wl] + W->m_bdn[wl];
            #pragma unroll
            for (int k = 0; k < kDhidM; ++k) acc = fmaf(wd[k], s_mhid[r_w][k], acc);
            s_mdn[r_w][wl] = acc;
        }
        __syncwarp();
        if (wl < kH) {
            float B[3];
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int d = 3 * wl + q;
                const float* wq = W->m_Qout + d * kRaxM;
                float acc = W->m_bout[d];
                #pragma unroll
                for (int r = 0; r < kRaxM; ++r) acc = fmaf(wq[r], s_mdn[r_w][r], acc);
                B[q] = acc;
            }
            const float3 s_in = make_float3(s_Mmid[r_w][3*wl+0], s_Mmid[r_w][3*wl+1], s_Mmid[r_w][3*wl+2]);
            const float3 so = d_s2_llg_ptx(s_in, make_float3(B[0], B[1], B[2]), W->m_com_m[wl], W->m_gam_m[wl]);
            s_Mcur[r_w][3 * wl + 0] = so.x;
            s_Mcur[r_w][3 * wl + 1] = so.y;
            s_Mcur[r_w][3 * wl + 2] = so.z;
        }
        __syncthreads();
    }

    // 3. Assemble zval[592] cooperatively
    for (int idx = tid; idx < kNumRegs * kD; idx += 192) s_zval[idx] = s_Mcur[idx / kD][idx % kD];
    if (tid < kD) {
        s_zval[kNumRegs * kD + tid] = s_Mglb[tid];
        const float m0 = s_Mcur[0][tid], m1 = s_Mcur[1][tid], m2 = s_Mcur[2][tid], m3 = s_Mcur[3][tid];
        const float mu = 0.25f * (m0 + m1 + m2 + m3);
        const float v2 = (m0-mu)*(m0-mu) + (m1-mu)*(m1-mu) + (m2-mu)*(m2-mu) + (m3-mu)*(m3-mu);
        s_zval[(kNumRegs + 1) * kD + tid] = sqrtf(fmaf(0.25f, v2, 1e-6f));
    }
    if (tid < 16) {
        const int g = tid >> 2;
        const int r = tid & 3;
        float acc = 0.0f;
        for (int h = g * 6; h < (g + 1) * 6; ++h) {
            const float x = s_Mraw[r][3 * h + 0], y = s_Mraw[r][3 * h + 1], z = s_Mraw[r][3 * h + 2];
            acc += sqrtf(fmaf(x, x, fmaf(y, y, fmaf(z, z, 1e-8f))));
        }
        s_zval[(kNumRegs + 2) * kD + tid] = acc * (1.0f / 6.0f);
    }
    __syncthreads();

    // 4. v14 Shared High-Rank Readout (18 coordinates x 8 threads/coord = 144 active threads!)
    __shared__ float s_uro[kRro], s_hro[kRro];
    if (tid < kRro * 8) {
        const int r   = tid >> 3; // 0..17
        const int sub = tid & 7;  // 0..7
        const float* vw = W->V_ro + r * kValFeat;
        float acc = 0.0f;
        for (int f = sub; f < kValFeat; f += 8) acc = fmaf(vw[f], s_zval[f], acc);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (sub == 0) {
            const float* wfg = W->W_fg + r * kPhaseDim;
            const float* wfb = W->W_fb + r * kPhaseDim;
            float fg = 0.0f, fb = 0.0f;
            for (int p = 0; p < kPhaseDim; ++p) {
                fg = fmaf(wfg[p], s_phi[p], fg);
                fb = fmaf(wfb[p], s_phi[p], fb);
            }
            s_uro[r] = acc;
            s_hro[r] = ptx_silu(fmaf(1.0f + tanhf(fg), acc, fb));
        }
    }
    __syncthreads();

    if (tid == 0) {
        float lg6[6], craw[4];
        for (int c = 0; c < 6; ++c) {
            float acc = W->b_p[c];
            for (int r = 0; r < kRro; ++r)
                acc = fmaf(W->W_plin[c * kRro + r], s_uro[r], fmaf(W->W_pres[c * kRro + r], s_hro[r], acc));
            for (int p = 0; p < kPhaseDim; ++p) acc = fmaf(W->W_pphi[c * kPhaseDim + p], s_phi[p], acc);
            lg6[c] = acc;
        }
        for (int c = 0; c < 4; ++c) {
            float acc = W->b_c[c];
            for (int r = 0; r < kRro; ++r)
                acc = fmaf(W->W_clin[c * kRro + r], s_uro[r], fmaf(W->W_cres[c * kRro + r], s_hro[r], acc));
            for (int p = 0; p < kPhaseDim; ++p) acc = fmaf(W->W_cphi[c * kPhaseDim + p], s_phi[p], acc);
            craw[c] = acc;
        }

        const uint8_t* om = omask_in + b_idx * 8;
        float mx = -1e30f;
        for (int c = 0; c < 6; ++c) if (om[c] && lg6[c] > mx) mx = lg6[c];
        float p6[6], sm = 0.0f;
        for (int c = 0; c < 6; ++c) { p6[c] = om[c] ? expf(lg6[c] - mx) : 0.0f; sm += p6[c]; }
        const float inv = ptx_rcp(fmaxf(1e-30f, sm));
        for (int c = 0; c < 6; ++c) p6[c] *= inv;

        BgEval ev{};
        ev.probs[0] = p6[0] + p6[1] + p6[2];
        ev.probs[1] = p6[0] + p6[1];
        ev.probs[2] = p6[0];
        ev.probs[3] = p6[4] + p6[5];
        ev.probs[4] = p6[5];
        ev.cl_equity = (2.0f * ev.probs[0] - 1.0f) + (ev.probs[1] - ev.probs[3]) + (ev.probs[2] - ev.probs[4]);
        // v12: Zero-parameter closed-form Janowski baseline (x = 0.68) + bounded volatility vig residual
        const float pw = fminf(1.0f - 1e-6f, fmaxf(1e-6f, ev.probs[0]));
        const float pl = 1.0f - pw;
        const float gw = ev.probs[1], bw = ev.probs[2], gl = ev.probs[3], bl = ev.probs[4];
        const float ow = pl;
        const float W = 1.0f + (gl + bl) / pl;
        const float L = 1.0f + (gw + bw) / pw;
        const float eq_cl_opp  = (2.0f * ow - 1.0f) + (gl - gw) + (bl - bw);
        const float eq_jac_opp =  2.0f * ow - 1.0f;
        const float a = (L - 0.5f) / (L + 1.0f);
        const float b = (W - 0.5f) / (W + 1.0f);
        const float CP = (1.0f - b) / fmaxf(1e-4f, 1.0f - a * b);
        const float TP = a * CP;
        const float lin_c = -1.0f + 2.0f * (ow - TP) / fmaxf(1e-4f, CP - TP);
        const float live0 = (ow >= CP) ? fmaxf(1.0f, eq_cl_opp) : ((ow <= TP) ? fminf(-1.0f, eq_cl_opp) : lin_c);
        const float live1 = (ow >= CP) ? 1.0f                   : ((ow <= TP) ? -1.0f                   : lin_c);
        const float live2 = (ow <= TP) ? fminf(-1.0f, eq_cl_opp) : (W - ((1.0f - ow) / fmaxf(1e-4f, 1.0f - TP)) * (1.0f + W));
        const float live3 = (ow >= CP) ? fmaxf(1.0f, eq_cl_opp) : (-L + (ow / fmaxf(1e-4f, CP)) * (1.0f + L));
        const float nd_c0 = 0.32f * eq_cl_opp  + 0.68f * live0;
        const float nd_c1 = 0.32f * eq_jac_opp + 0.68f * live1;
        const float nd_c2 = 0.32f * eq_cl_opp  + 0.68f * live2;
        const float nd_c3 = 0.32f * eq_cl_opp  + 0.68f * live3;
        const float dt_cap = fminf(2.0f * nd_c2, 1.0f);
        ev.cf[0] = -fmaxf(nd_c0, dt_cap) + 0.75f * tanhf(craw[0]);
        ev.cf[1] = -fmaxf(nd_c1, dt_cap) + 0.75f * tanhf(craw[1]);
        ev.cf[2] = -nd_c2                + 0.75f * tanhf(craw[2]);
        ev.cf[3] = -fmaxf(nd_c3, dt_cap) + 0.75f * tanhf(craw[3]);
        out_eval[b_idx] = ev;
    }
}

// -----------------------------------------------------------------------------
// Host-Side RTX 5090 Engine Wrapper with CUDA Graph Capture & Exact Bearoff
// -----------------------------------------------------------------------------
class CirnoGpuEngine {
public:
    ~CirnoGpuEngine() { Release(); }

    void Init(const CirnoSpec& sp, const std::vector<float>& P, int max_batch = 8192) {
        Release();
        InitBgGeoTables();
        sp_ = sp;
        max_batch_ = max_batch;
        if (sp.id != 1 || sp.H != kH || sp.D != kD) {
            throw std::runtime_error("CirnoGpuEngine expects full spec (id=1, H=24, D=72)");
        }

        // Upload L1-cached __device__ geometry tables
        DeviceGeoTables hg{};
        const auto& G = GeoTables();
        std::memcpy(hg.reg_len,  G.reg_len,  sizeof(hg.reg_len));
        std::memcpy(hg.reg_sq,   G.reg_sq,   sizeof(hg.reg_sq));
        std::memcpy(hg.reg_slot, G.reg_slot, sizeof(hg.reg_slot));
        std::memcpy(hg.vc_idx,   G.vc_idx,   sizeof(hg.vc_idx));
        std::memcpy(hg.vc_wt,    G.vc_wt,    sizeof(hg.vc_wt));
        for (int r = 0; r < 21; ++r) {
            hg.dice_d1[r] = kDice21[r].d1;
            hg.dice_d2[r] = kDice21[r].d2;
            hg.dice_w[r]  = kDice21[r].weight;
        }
        CUDA_CHECK(cudaMemcpyToSymbol(d_geo, &hg, sizeof(hg)));

        // Load-time algebraic pre-folding on host
        CirnoCpuModel cpu;
        cpu.Init(sp, P);
        DeviceWeights* hw = new DeviceWeights{};
        hw->K1 = sp.K1; hw->K2 = sp.K2; hw->Km = sp.Km;
        std::memcpy(hw->pos_emb, P.data() + sp.off_pos_emb, sizeof(hw->pos_emb));
        std::memcpy(hw->hopf_w,  P.data() + sp.off_hopf_w,  sizeof(hw->hopf_w));

        for (int s = 0; s < 2; ++s) {
            const auto& b  = sp.blk[s];
            const auto& cs = cpu.st[s];
            auto& ds = hw->st[s];
            std::memcpy(ds.Mqk_log2, cs.Mqk_log2, sizeof(ds.Mqk_log2));
            std::memcpy(ds.Vmat,     cs.Vmat,     sizeof(ds.Vmat));
            std::memcpy(ds.wg_log2,  cs.wg_log2,  sizeof(ds.wg_log2));
            std::memcpy(ds.com_a,    cs.com_a,    sizeof(ds.com_a));
            std::memcpy(ds.gam_a,    cs.gam_a,    sizeof(ds.gam_a));
            std::memcpy(ds.com_m,    cs.com_m,    sizeof(ds.com_m));
            std::memcpy(ds.gam_m,    cs.gam_m,    sizeof(ds.gam_m));
            for (int h = 0; h < kH; ++h)
                for (int i = 0; i < kN; ++i)
                    for (int j = 0; j < kN; ++j)
                        ds.Efull_log2[h][i * kNPad + j] = cs.Efull_log2[h][i * kN + j];

            for (int r = 0; r < kRax; ++r) {
                for (int d = 0; d < kDPad; ++d) {
                    ds.pin_mid[r * kDPad + d] = __float2half(d < kD ? cs.pin_mid[size_t(r * kD + d)] : 0.0f);
                    ds.pin_s0[r * kDPad + d]  = __float2half(d < kD ? cs.pin_s0[size_t(r * kD + d)]  : 0.0f);
                }
            }
            for (int i = 0; i < kDhid * kRax; ++i) ds.W_up[i] = __float2half(P[size_t(b.W_up + i)]);
            std::memcpy(ds.b_up, P.data() + b.b_up, sizeof(ds.b_up));
            for (int i = 0; i < kRax * kDhid; ++i) ds.W_dn[i] = __float2half(P[size_t(b.W_dn + i)]);
            std::memcpy(ds.b_dn, P.data() + b.b_dn, sizeof(ds.b_dn));
            for (int d = 0; d < kDPad; ++d)
                for (int r = 0; r < kRax; ++r)
                    ds.Q_out[d * kRax + r] = __float2half(d < kD ? P[size_t(b.Q_out + d * kRax + r)] : 0.0f);
            std::memcpy(ds.b_out, P.data() + b.b_out, sizeof(ds.b_out));
        }

        std::memcpy(hw->Rmat_vc, cpu.Rmat_vc, sizeof(hw->Rmat_vc));
        std::memcpy(hw->Rmat,    cpu.Rmat,    sizeof(hw->Rmat));
        std::memcpy(hw->w_vc,    P.data() + sp.off_wvc, sizeof(hw->w_vc));
        std::memcpy(hw->com_vc,  cpu.com_vc,  sizeof(hw->com_vc));
        std::memcpy(hw->gam_vc,  cpu.gam_vc,  sizeof(hw->gam_vc));

        std::memcpy(hw->m_tbias,    P.data() + sp.off_m_tbias, sizeof(hw->m_tbias));
        std::memcpy(hw->m_Mqk_log2, cpu.m_Mqk_log2, sizeof(hw->m_Mqk_log2));
        std::memcpy(hw->m_Vmat,     cpu.m_Vmat,     sizeof(hw->m_Vmat));
        for (int h = 0; h < kH; ++h)
            for (int i = 0; i < kNumRegs; ++i)
                for (int j = 0; j < kNumRegs; ++j)
                    hw->m_Emac_log2[h][i * 8 + j] = cpu.m_Emac_log2[h][i * kNumRegs + j];
        std::memcpy(hw->m_com_a, cpu.m_com_a, sizeof(hw->m_com_a));
        std::memcpy(hw->m_gam_a, cpu.m_gam_a, sizeof(hw->m_gam_a));
        std::memcpy(hw->m_com_m, cpu.m_com_m, sizeof(hw->m_com_m));
        std::memcpy(hw->m_gam_m, cpu.m_gam_m, sizeof(hw->m_gam_m));
        std::memcpy(hw->m_pin,  P.data() + sp.off_m_pin,  sizeof(hw->m_pin));
        std::memcpy(hw->m_pphi, P.data() + sp.off_m_pphi, sizeof(hw->m_pphi));
        std::memcpy(hw->m_Wup,  P.data() + sp.off_m_wup,  sizeof(hw->m_Wup));
        std::memcpy(hw->m_bup,  P.data() + sp.off_m_bup,  sizeof(hw->m_bup));
        std::memcpy(hw->m_Wdn,  P.data() + sp.off_m_wdn,  sizeof(hw->m_Wdn));
        std::memcpy(hw->m_bdn,  P.data() + sp.off_m_bdn,  sizeof(hw->m_bdn));
        std::memcpy(hw->m_Qout, P.data() + sp.off_m_qout, sizeof(hw->m_Qout));
        std::memcpy(hw->m_bout, P.data() + sp.off_m_bout, sizeof(hw->m_bout));

        std::memcpy(hw->V_ro,   P.data() + sp.off_V_ro,   sizeof(hw->V_ro));
        std::memcpy(hw->W_fg,   P.data() + sp.off_W_fg,   sizeof(hw->W_fg));
        std::memcpy(hw->W_fb,   P.data() + sp.off_W_fb,   sizeof(hw->W_fb));
        std::memcpy(hw->W_plin, P.data() + sp.off_W_plin, sizeof(hw->W_plin));
        std::memcpy(hw->W_pres, P.data() + sp.off_W_pres, sizeof(hw->W_pres));
        std::memcpy(hw->W_pphi, P.data() + sp.off_W_pphi, sizeof(hw->W_pphi));
        std::memcpy(hw->b_p,    P.data() + sp.off_b_p,    sizeof(hw->b_p));
        std::memcpy(hw->W_clin, P.data() + sp.off_W_clin, sizeof(hw->W_clin));
        std::memcpy(hw->W_cres, P.data() + sp.off_W_cres, sizeof(hw->W_cres));
        std::memcpy(hw->W_cphi, P.data() + sp.off_W_cphi, sizeof(hw->W_cphi));
        std::memcpy(hw->b_c,    P.data() + sp.off_b_c,    sizeof(hw->b_c));

        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUDA_CHECK(cudaMalloc(&d_W_, sizeof(DeviceWeights)));
        CUDA_CHECK(cudaMemcpy(d_W_, hw, sizeof(DeviceWeights), cudaMemcpyHostToDevice));
        delete hw;

        CUDA_CHECK(cudaMalloc(&d_boards_, size_t(max_batch_) * sizeof(BoardPack)));
        CUDA_CHECK(cudaMalloc(&d_S0_,     size_t(max_batch_) * kH * kN * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_Scur_,   size_t(max_batch_) * kH * kN * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_Smid_,   size_t(max_batch_) * kH * kN * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_gmask_,  size_t(max_batch_) * kN * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_phi_,    size_t(max_batch_) * kPhaseDim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_omask_,  size_t(max_batch_) * 8 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_blot_,   size_t(max_batch_) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_,    size_t(max_batch_) * sizeof(BgEval)));
        CUDA_CHECK(cudaMallocHost(&h_boards_, size_t(max_batch_) * sizeof(BoardPack)));
        CUDA_CHECK(cudaMallocHost(&h_out_,    size_t(max_batch_) * sizeof(BgEval)));
    }

    void LaunchForwardGraph(int B) {
        if (B <= 0) return;
        k_cirno_l0_embed_ptx<<<(B + 3) / 4, 128, 0, stream_>>>(
            d_boards_, d_W_, B, d_S0_, d_Scur_, d_gmask_, d_phi_, d_omask_, d_blot_);
        for (int k = 0; k < sp_.K1; ++k) {
            k_cirno_attn_ptx<<<dim3(B, 3), 256, 0, stream_>>>(d_Scur_, d_gmask_, d_W_, 0, B, d_Smid_);
            k_cirno_react_llg_ptx<<<B, 128, 0, stream_>>>(d_Smid_, d_S0_, d_W_, 0, B, d_Scur_);
        }
        if (sp_.K1 > 0 && sp_.K2 > 0) {
            k_cirno_vcycle_ptx<<<dim3(B, 3), 256, 0, stream_>>>(d_Scur_, d_blot_, d_W_, B);
        }
        for (int k = 0; k < sp_.K2; ++k) {
            k_cirno_attn_ptx<<<dim3(B, 3), 256, 0, stream_>>>(d_Scur_, d_gmask_, d_W_, 1, B, d_Smid_);
            k_cirno_react_llg_ptx<<<B, 128, 0, stream_>>>(d_Smid_, d_S0_, d_W_, 1, B, d_Scur_);
        }
        k_cirno_macro_readout_ptx<<<B, 192, 0, stream_>>>(d_Scur_, d_phi_, d_omask_, d_W_, B, d_out_);
    }

    // Batched evaluation with exact terminal & 1-sided Bearoff short-circuit
    void EvalBatch(const Board* boards, int n, BgEval* out, const ExactBearoffSolver* bearoff = nullptr) {
        if (n <= 0) return;
        std::vector<int> nn_idx;
        nn_idx.reserve(size_t(n));
        for (int i = 0; i < n; ++i) {
            const int over = CheckGameOver(boards[i]);
            if (over != 0) {
                BgEval ev{};
                ev.probs[0] = (over > 0) ? 1.0f : 0.0f;
                ev.probs[1] = (over >= 2) ? 1.0f : 0.0f;
                ev.probs[2] = (over == 3) ? 1.0f : 0.0f;
                ev.probs[3] = (over <= -2) ? 1.0f : 0.0f;
                ev.probs[4] = (over == -3) ? 1.0f : 0.0f;
                ev.cl_equity = float(over);
                ev.cf[0] = float(over); ev.cf[1] = (over > 0) ? 1.0f : -1.0f;
                ev.cf[2] = float(over); ev.cf[3] = float(over);
                out[i] = ev;
                continue;
            }
            if (bearoff && bearoff->IsReady() && IsBearoff(boards[i])) {
                BgEval ev{};
                bearoff->LookupProbs(boards[i], true, ev.probs);
                ev.cl_equity = ev.CubelessEq(false);
                CubeState c0{1, CubeOwner::CENTERED, false, false, 1024};
                CubeState c1{1, CubeOwner::CENTERED, true,  false, 1024};
                CubeState c2{1, CubeOwner::PLAYER,   false, false, 1024};
                CubeState c3{1, CubeOwner::OPPONENT, false, false, 1024};
                ev.cf[0] = JanowskiCubefulPostMove(ev.probs, c0, 0.72f);
                ev.cf[1] = JanowskiCubefulPostMove(ev.probs, c1, 0.72f);
                ev.cf[2] = JanowskiCubefulPostMove(ev.probs, c2, 0.72f);
                ev.cf[3] = JanowskiCubefulPostMove(ev.probs, c3, 0.72f);
                out[i] = ev;
                continue;
            }
            nn_idx.push_back(i);
        }

        const int tot = int(nn_idx.size());
        for (int off = 0; off < tot; off += max_batch_) {
            const int chunk = std::min(max_batch_, tot - off);
            for (int k = 0; k < chunk; ++k) {
                std::memcpy(h_boards_[k].b, boards[nn_idx[size_t(off + k)]].data(), kN);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_boards_, h_boards_, size_t(chunk) * sizeof(BoardPack),
                                       cudaMemcpyHostToDevice, stream_));
            LaunchForwardGraph(chunk);
            CUDA_CHECK(cudaMemcpyAsync(h_out_, d_out_, size_t(chunk) * sizeof(BgEval),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int k = 0; k < chunk; ++k) out[nn_idx[size_t(off + k)]] = h_out_[k];
        }
    }

    // CUDA Graph benchmark (zero host launch overhead, saturates all 170 RTX 5090 SMs)
    double BenchmarkGraph(int B, int iters = 200) {
        if (B > max_batch_) B = max_batch_;
        for (int i = 0; i < B; ++i) std::memcpy(h_boards_[i].b, kStartingBoard.data(), kN);
        CUDA_CHECK(cudaMemcpy(d_boards_, h_boards_, size_t(B) * sizeof(BoardPack), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        LaunchForwardGraph(B);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Warmup
        for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream_));
        for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        CUDA_CHECK(cudaEventRecord(e1, stream_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return double(ms) / double(iters);
    }

private:
    void Release() {
        if (d_W_)      { cudaFree(d_W_);      d_W_ = nullptr; }
        if (d_boards_) { cudaFree(d_boards_); d_boards_ = nullptr; }
        if (d_S0_)     { cudaFree(d_S0_);     d_S0_ = nullptr; }
        if (d_Scur_)   { cudaFree(d_Scur_);   d_Scur_ = nullptr; }
        if (d_Smid_)   { cudaFree(d_Smid_);   d_Smid_ = nullptr; }
        if (d_gmask_)  { cudaFree(d_gmask_);  d_gmask_ = nullptr; }
        if (d_phi_)    { cudaFree(d_phi_);    d_phi_ = nullptr; }
        if (d_omask_)  { cudaFree(d_omask_);  d_omask_ = nullptr; }
        if (d_blot_)   { cudaFree(d_blot_);   d_blot_ = nullptr; }
        if (d_out_)    { cudaFree(d_out_);    d_out_ = nullptr; }
        if (h_boards_) { cudaFreeHost(h_boards_); h_boards_ = nullptr; }
        if (h_out_)    { cudaFreeHost(h_out_);    h_out_ = nullptr; }
        if (stream_)   { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    CirnoSpec sp_{};
    int max_batch_ = 0;
    cudaStream_t stream_ = nullptr;
    DeviceWeights* d_W_ = nullptr;
    BoardPack* d_boards_ = nullptr;
    BoardPack* h_boards_ = nullptr;
    uint2 *d_S0_ = nullptr, *d_Scur_ = nullptr, *d_Smid_ = nullptr;
    uint64_t* d_gmask_ = nullptr;
    float* d_phi_ = nullptr;
    uint8_t* d_omask_ = nullptr;
    uint32_t* d_blot_ = nullptr;
    BgEval *d_out_ = nullptr, *h_out_ = nullptr;
};

} // namespace gpu
} // namespace cirno9bg

int main(int argc, char** argv) {
    using namespace cirno9bg;
    InitBgGeoTables();

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Cirno9bg RTX 5090 CUDA/PTX Engine | Device: %s (SM %d.%d, %d SMs, %.1f MB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.l2CacheSize) / (1024.0 * 1024.0));

    std::string cmd = (argc >= 2) ? argv[1] : "bench";
    std::string ckpt = "weights/cirno9bg_champion.c9bg";
    std::string bearoff_path = "weights/bearoff_1sided.c9bo";
    int batch = 4096, iters = 200, ply = 2, d1 = 3, d2 = 1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--ckpt" || a == "-c") && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--bearoff" && i + 1 < argc) bearoff_path = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--ply" && i + 1 < argc) ply = std::atoi(argv[++i]);
        else if (a == "--d1" && i + 1 < argc) d1 = std::atoi(argv[++i]);
        else if (a == "--d2" && i + 1 < argc) d2 = std::atoi(argv[++i]);
    }

    CirnoSpec sp = CirnoSpec::Build(1);
    std::vector<float> P;
    {
        std::ifstream f(ckpt);
        if (f.good()) sp = LoadCkpt(ckpt, P);
        else P = InitParams(sp);
    }
    ExactBearoffSolver bo;
    bo.LoadOrGenerate(bearoff_path);

    gpu::CirnoGpuEngine engine;
    engine.Init(sp, P, std::max(batch, 8192));

    if (cmd == "test") {
        bool ok = RunVerificationGates(sp, P, &bo);
        // GPU vs CPU reference parity check across 16 diverse Backgammon positions
        CirnoCpuModel cpu; cpu.Init(sp, P);
        std::vector<Board> probe;
        std::mt19937 rng(20261226u);
        Board b = kStartingBoard;
        std::vector<Board> mvs;
        for (int i = 0; i < 16; ++i) {
            probe.push_back(b);
            GenerateLegalMoves(b, int(rng() % 6) + 1, int(rng() % 6) + 1, mvs);
            b = FlipBoard(mvs[rng() % mvs.size()]);
        }
        std::vector<BgEval> g_ev(probe.size());
        engine.EvalBatch(probe.data(), int(probe.size()), g_ev.data(), nullptr);
        double max_dcl = 0.0, max_dcf = 0.0;
        for (size_t i = 0; i < probe.size(); ++i) {
            auto c_ev = cpu.EvalNeural(probe[i]);
            max_dcl = std::max(max_dcl, std::fabs(double(g_ev[i].cl_equity) - double(c_ev.cl_equity)));
            for (int c = 0; c < 4; ++c)
                max_dcf = std::max(max_dcf, std::fabs(double(g_ev[i].cf[c]) - double(c_ev.cf[c])));
        }
        const bool g_ok = (max_dcl < 5e-3 && max_dcf < 5e-3);
        std::printf("  [CUDA/PTX vs CPU Parity       ] 16 boards | max|dCl|=%.2e | max|dCf|=%.2e -> [%s]\n",
                    max_dcl, max_dcf, g_ok ? "PASS" : "FAIL");
        return (ok && g_ok) ? 0 : 1;
    }

    if (cmd == "bench") {
        for (int bsz : {64, 256, 1024, 4096}) {
            const double ms = engine.BenchmarkGraph(bsz, iters);
            std::printf("  CUDA Graph Batch-%-4d : %.3f ms/batch (%.2f M bd/s)\n",
                        bsz, ms, double(bsz) / (ms * 1000.0));
        }
        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { engine.EvalBatch(b, n, o, &bo); }, &bo);
        CubeState ci{};
        for (int p : {1, 2, 3}) {
            SearchConfig cfg; cfg.ply = p;
            const int reps = (p == 3) ? 3 : 20;
            // warmup
            search.EvaluateChecker(kStartingBoard, 3, 1, ci, cfg);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) search.EvaluateChecker(kStartingBoard, 3, 1, ci, cfg);
            double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("  Search %d-ply (3-1)    : %.3f ms/move\n", p, ms);
        }
        return 0;
    }

    if (cmd == "eval") {
        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { engine.EvalBatch(b, n, o, &bo); }, &bo);
        CubeState ci{};
        SearchConfig cfg; cfg.ply = ply;
        auto t0 = std::chrono::steady_clock::now();
        auto res = search.EvaluateChecker(kStartingBoard, d1, d2, ci, cfg);
        double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s", FormatBoardAscii(res[0].board).c_str());
        std::printf("Cirno9bg GPU %d-ply (%d-%d): best cf_eq=%+.4f cl_eq=%+.4f | %.3f ms\n",
                    ply, d1, d2, res[0].equity, res[0].cl_equity, ms);
        return 0;
    }

    return 0;
}
