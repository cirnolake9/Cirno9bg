// =============================================================================
// Cirno9bg — Native-S^2 Spinor Backgammon Architecture (<= 32,000 Parameters)
// Mars v4 Architecture Adapted to Backgammon:
//   - 26-node Backgammon lattice (0=opp_bar, 1..24=points, 25=my_bar; pad=32)
//   - Layer-0 SWAR Backgammon Hopf PDE: 18 bounded features/node + exact 36-roll
//     bitboard hit/cover/escape probabilities + 3 pairwise-disjoint 2-bit
//     dice-gauge links + 32 bounded phase/tactical invariants (0 params)
//   - 11 zero-magic-number Lowdin-orthonormalized (Jacobi S^-1/2) Green's ops
//   - Exact Cayley-Mobius S^2 LLG integrator (zero LayerNorm, exact unitarity)
//   - 2 weight-tied Micro Stages (K1=2, K2=4) bridged by 2-level Kadanoff
//     multigrid V-Cycle (26 -> 8 -> 26)
//   - 6-region Front Macro-Spinor PDE (Km=3) with rank-8 factored pair bias
//   - Decoupled thin readouts: masked 6-outcome probability simplex + direct
//     4-state cubeful equity residual head
//   - Total full spec parameters: 31,938 (<= 32,000; 62.38 KB Q1.15 / 31.19 KB INT8)
// =============================================================================
#pragma once

#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "mp2s_optimizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define CIRNO_ARM_NEON 1

static inline float32x4_t neon_exp2_f32(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-126.0f));
    x = vminq_f32(x, vdupq_n_f32(126.0f));
    float32x4_t fx = vrndmq_f32(x);
    float32x4_t f  = vsubq_f32(x, fx);
    // Degree-6 minimax polynomial for 2^f on [0, 1] (< 2e-7 rel err)
    float32x4_t p = vdupq_n_f32(1.5390959e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3398874e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(9.6183848e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.5504109e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.4022651e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.9314718e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, f);
    int32x4_t ei = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(vreinterpretq_f32_s32(ei), p);
}

static inline float32x4_t neon_rsqrt_f32(float32x4_t x) {
    float32x4_t r = vrsqrteq_f32(x);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
    return r;
}

static inline void neon_llg4_v(
    float32x4_t s0, float32x4_t s1, float32x4_t s2,
    float32x4_t b0, float32x4_t b1, float32x4_t b2,
    float32x4_t vcom, float32x4_t vgam,
    float32x4_t& o0, float32x4_t& o1, float32x4_t& o2)
{
    constexpr float inv_u2 = 1.0f / (1.25f * 1.25f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t bb = vfmaq_f32(vfmaq_f32(vmulq_f32(b0, b0), b1, b1), b2, b2);
    const float32x4_t com2 = vmulq_f32(vmulq_f32(vcom, vcom), vdupq_n_f32(inv_u2));
    const float32x4_t alpha = vmulq_f32(vcom, neon_rsqrt_f32(vfmaq_f32(vone, com2, bb)));
    const float32x4_t r0 = vmulq_f32(alpha, b0), r1 = vmulq_f32(alpha, b1), r2 = vmulq_f32(alpha, b2);
    const float32x4_t r2s = vfmaq_f32(vfmaq_f32(vfmaq_f32(vone, r0, r0), r1, r1), r2, r2);
    const float32x4_t d = vdivq_f32(vtwo, r2s);
    const float32x4_t a0 = vfmsq_f32(vmulq_f32(r1, s2), r2, s1);
    const float32x4_t a1 = vfmsq_f32(vmulq_f32(r2, s0), r0, s2);
    const float32x4_t a2 = vfmsq_f32(vmulq_f32(r0, s1), r1, s0);
    const float32x4_t q0 = vfmsq_f32(vmulq_f32(r1, a2), r2, a1);
    const float32x4_t q1 = vfmsq_f32(vmulq_f32(r2, a0), r0, a2);
    const float32x4_t q2 = vfmsq_f32(vmulq_f32(r0, a1), r1, a0);
    const float32x4_t sr0 = vfmaq_f32(s0, d, vaddq_f32(a0, q0));
    const float32x4_t sr1 = vfmaq_f32(s1, d, vaddq_f32(a1, q1));
    const float32x4_t sr2 = vfmaq_f32(s2, d, vaddq_f32(a2, q2));

    const float32x4_t sig = vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), vgam), neon_rsqrt_f32(vaddq_f32(vone, bb)));
    const float32x4_t p0v = vmulq_f32(sig, b0), p1v = vmulq_f32(sig, b1), p2v = vmulq_f32(sig, b2);
    const float32x4_t p2 = vfmaq_f32(vfmaq_f32(vmulq_f32(p0v, p0v), p1v, p1v), p2v, p2v);
    const float32x4_t p0 = vfmaq_f32(vone, vdupq_n_f32(0.25f), p2);
    const float32x4_t ps = vfmaq_f32(vfmaq_f32(vmulq_f32(p0v, sr0), p1v, sr1), p2v, sr2);
    const float32x4_t p0sq = vmulq_f32(p0, p0);
    const float32x4_t c1 = vsubq_f32(p0sq, p2);
    const float32x4_t c2 = vmulq_f32(vtwo, vaddq_f32(ps, p0));
    const float32x4_t den = vfmaq_f32(vaddq_f32(p0sq, p2), vtwo, vmulq_f32(p0, ps));
    const float32x4_t inv_den = vdivq_f32(vone, den);
    o0 = vmulq_f32(vfmaq_f32(vmulq_f32(c1, sr0), c2, p0v), inv_den);
    o1 = vmulq_f32(vfmaq_f32(vmulq_f32(c1, sr1), c2, p1v), inv_den);
    o2 = vmulq_f32(vfmaq_f32(vmulq_f32(c1, sr2), c2, p2v), inv_den);
}

static inline void neon_llg4(
    float32x4_t s0, float32x4_t s1, float32x4_t s2,
    float32x4_t b0, float32x4_t b1, float32x4_t b2,
    float c_om, float gam,
    float32x4_t& o0, float32x4_t& o1, float32x4_t& o2)
{
    neon_llg4_v(s0, s1, s2, b0, b1, b2, vdupq_n_f32(c_om), vdupq_n_f32(gam), o0, o1, o2);
}

static inline float neon_dot_f32(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    s0 = vaddq_f32(s0, s1);
    for (; i + 4 <= n; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float acc = vaddvq_f32(s0);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline float16x8_t neon_exp2_f16(float16x8_t x) {
    const float16x8_t vlo = vdupq_n_f16(float16_t(-14.0f));
    const float16x8_t vhi = vdupq_n_f16(float16_t(14.5f));
    const uint16x8_t ok   = vcgeq_f16(x, vlo);
    x = vmaxq_f16(x, vlo);
    x = vminq_f16(x, vhi);
    const float16x8_t fx = vrndmq_f16(x);
    const float16x8_t f  = vsubq_f16(x, fx);
    float16x8_t p = vdupq_n_f16(float16_t(0.055504f));
    p = vfmaq_f16(vdupq_n_f16(float16_t(0.240226f)), p, f);
    p = vfmaq_f16(vdupq_n_f16(float16_t(0.693147f)), p, f);
    p = vfmaq_f16(vdupq_n_f16(float16_t(1.0f)),      p, f);
    const int16x8_t ei = vshlq_n_s16(vaddq_s16(vcvtq_s16_f16(fx), vdupq_n_s16(15)), 10);
    const float16x8_t res = vmulq_f16(vreinterpretq_f16_s16(ei), p);
    return vreinterpretq_f16_u16(vandq_u16(vreinterpretq_u16_f16(res), ok));
}

static inline float16x8_t neon_silu_f16(float16x8_t x) {
    const float16x8_t vone = vdupq_n_f16(float16_t(1.0f));
    const float16x8_t vml2 = vdupq_n_f16(float16_t(-1.442695f));
    return vdivq_f16(x, vaddq_f16(vone, neon_exp2_f16(vmulq_f16(x, vml2))));
}

static inline float neon_hsum_f16(float16x8_t v) {
    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
}

static inline float neon_hmax_f16(float16x8_t v) {
    return vmaxvq_f32(vmaxq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
}
#endif
#endif

namespace cirno9bg {

// Core compile-time geometry constants
constexpr int kNodes        = 26;
constexpr int kNodesPad     = 32; // 1 warp = 2 x m16n8k16 = 4 x simdgroup_8x8
constexpr int kHopfFeats    = 18;
constexpr int kGaugeLinks   = 3;
constexpr int kAnaOps       = 11;
constexpr int kPhaseDim     = 48;
constexpr int kNumRegs      = 6;
constexpr int kVcNodes      = 8;  // 6 structural regions + R6(blot_pool) + R7(M_glb)
constexpr int kVcChans      = 6;
constexpr int kNumSlots     = 8;
constexpr int kVcUntied     = 4;
constexpr int kMaxH         = 24;
constexpr int kMaxD         = 72;
constexpr int kMaxParamCap  = 32000;
constexpr float kUMaxS2     = 1.25f;
constexpr float kLog2E      = 1.44269504088896341f;
constexpr uint32_t kCkptMagic = 0x47423943u; // "C9BG"
constexpr uint32_t kCkptVer   = 14u;         // v14: Full-Tied Micro PDE (K1=1,K2=2,Km=2) + R_ro=18 + phi48 + 1,803p CirnoScreenV2
constexpr int kScrIn          = 176;
constexpr int kScrHid         = 10;
constexpr int kScrOut         = 3;

// -----------------------------------------------------------------------------
// Global Analytical Backgammon Geometry Tables (Initialized Once at Startup)
// -----------------------------------------------------------------------------
struct BgGeoTables {
    bool initialized = false;
    double ana26_f64[kAnaOps][kNodes * kNodes]{};
    float  ana26_f32[kAnaOps][kNodes * kNodes]{};
    double ortho_err = 0.0;

    // 6 structural Kadanoff regions
    int reg_len[kNumRegs]{};
    int reg_sq[kNumRegs][16]{};
    int reg_slot[kNumRegs][16]{};

    // Per-node V-Cycle prolongation (6 channels, up to 2 averaged sources each)
    int   vc_idx[kNodes][kVcChans][2]{};
    float vc_wt[kNodes][kVcChans][2]{};

    // Reverse lookup: for each node i, which (reg, slot) memberships it has
    int sq_reg_cnt[kNodes]{};
    int sq_reg_id[kNodes][4]{};
    int sq_reg_slot[kNodes][4]{};
};

inline BgGeoTables& GeoTables() {
    static BgGeoTables g;
    return g;
}

inline void InitBgGeoTables() {
    auto& G = GeoTables();
    if (G.initialized) return;

    // 1. Structural Kadanoff regions & canonical slots
    // R0: my_home (1..6), R1: my_outer (7..12), R2: opp_outer (13..18),
    // R3: opp_home (19..24), R4: bars (0, 25), R5: mid_prime_zone (4..9, 16..21)
    static constexpr int r0_sq[6]  = {1, 2, 3, 4, 5, 6};
    static constexpr int r0_sl[6]  = {0, 0, 1, 1, 2, 2};
    static constexpr int r1_sq[6]  = {7, 8, 9, 10, 11, 12};
    static constexpr int r1_sl[6]  = {3, 3, 3, 4, 4, 4};
    static constexpr int r2_sq[6]  = {13, 14, 15, 16, 17, 18};
    static constexpr int r2_sl[6]  = {4, 4, 4, 3, 3, 3};
    static constexpr int r3_sq[6]  = {19, 20, 21, 22, 23, 24};
    static constexpr int r3_sl[6]  = {5, 5, 6, 6, 6, 6};
    static constexpr int r4_sq[2]  = {0, 25};
    static constexpr int r4_sl[2]  = {7, 7};
    static constexpr int r5_sq[12] = {4, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21};
    static constexpr int r5_sl[12] = {1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6};

    auto set_reg = [&](int r, const int* sqs, const int* sls, int n) {
        G.reg_len[r] = n;
        for (int k = 0; k < n; ++k) {
            G.reg_sq[r][k] = sqs[k];
            G.reg_slot[r][k] = sls[k];
        }
    };
    set_reg(0, r0_sq, r0_sl, 6);
    set_reg(1, r1_sq, r1_sl, 6);
    set_reg(2, r2_sq, r2_sl, 6);
    set_reg(3, r3_sq, r3_sl, 6);
    set_reg(4, r4_sq, r4_sl, 2);
    set_reg(5, r5_sq, r5_sl, 12);

    std::memset(G.sq_reg_cnt, 0, sizeof(G.sq_reg_cnt));
    for (int r = 0; r < kNumRegs; ++r) {
        for (int k = 0; k < G.reg_len[r]; ++k) {
            int sq = G.reg_sq[r][k];
            int c = G.sq_reg_cnt[sq]++;
            G.sq_reg_id[sq][c] = r;
            G.sq_reg_slot[sq][c] = G.reg_slot[r][k];
        }
    }

    // 2. 6-channel V-Cycle prolongation map (26 -> 8 -> 26)
    for (int i = 0; i < kNodes; ++i) {
        int own = 4;
        if (i >= 1 && i <= 6) own = 0;
        else if (i >= 7 && i <= 12) own = 1;
        else if (i >= 13 && i <= 18) own = 2;
        else if (i >= 19 && i <= 24) own = 3;

        // ch0: own structural region
        G.vc_idx[i][0][0] = own; G.vc_wt[i][0][0] = 1.0f;
        G.vc_idx[i][0][1] = own; G.vc_wt[i][0][1] = 0.0f;

        // ch1: adjacent quadrant(s)
        if (own == 0)      { G.vc_idx[i][1][0] = 1; G.vc_wt[i][1][0] = 1.0f; G.vc_idx[i][1][1] = 1; G.vc_wt[i][1][1] = 0.0f; }
        else if (own == 1) { G.vc_idx[i][1][0] = 0; G.vc_wt[i][1][0] = 0.5f; G.vc_idx[i][1][1] = 2; G.vc_wt[i][1][1] = 0.5f; }
        else if (own == 2) { G.vc_idx[i][1][0] = 1; G.vc_wt[i][1][0] = 0.5f; G.vc_idx[i][1][1] = 3; G.vc_wt[i][1][1] = 0.5f; }
        else if (own == 3) { G.vc_idx[i][1][0] = 2; G.vc_wt[i][1][0] = 1.0f; G.vc_idx[i][1][1] = 2; G.vc_wt[i][1][1] = 0.0f; }
        else               { G.vc_idx[i][1][0] = 0; G.vc_wt[i][1][0] = 0.5f; G.vc_idx[i][1][1] = 3; G.vc_wt[i][1][1] = 0.5f; }

        // ch2: enemy home (or mid_prime_zone R5)
        int enemy_h = (i >= 1 && i <= 12) || (i == 25) ? 3 : 0;
        G.vc_idx[i][2][0] = enemy_h; G.vc_wt[i][2][0] = 0.5f;
        G.vc_idx[i][2][1] = 5;       G.vc_wt[i][2][1] = 0.5f;

        // ch3: bars (R4)
        G.vc_idx[i][3][0] = 4; G.vc_wt[i][3][0] = 1.0f;
        G.vc_idx[i][3][1] = 4; G.vc_wt[i][3][1] = 0.0f;

        // ch4: blot pool (R6)
        G.vc_idx[i][4][0] = 6; G.vc_wt[i][4][0] = 1.0f;
        G.vc_idx[i][4][1] = 6; G.vc_wt[i][4][1] = 0.0f;

        // ch5: global magnetization (R7)
        G.vc_idx[i][5][0] = 7; G.vc_wt[i][5][0] = 1.0f;
        G.vc_idx[i][5][1] = 7; G.vc_wt[i][5][1] = 0.0f;
    }

    // 3. 11 Analytical Zero-Magic-Number Backgammon Operators on 26-node track
    double raw[kAnaOps][kNodes * kNodes]{};
    auto at = [](double M[kNodes * kNodes], int i, int j) -> double& { return M[i * kNodes + j]; };

    // Exact 36-roll 2-die step distribution for distances d = 1..12
    double p2die[13]{};
    for (int d1 = 1; d1 <= 6; ++d1) {
        for (int d2 = 1; d2 <= 6; ++d2) {
            if (d1 == d2) {
                for (int k = 1; k <= 4; ++k) if (k * d1 <= 12) p2die[k * d1] += 1.0 / 36.0;
            } else {
                p2die[d1] += 1.0 / 36.0;
                p2die[d2] += 1.0 / 36.0;
                p2die[d1 + d2] += 1.0 / 36.0;
            }
        }
    }

    // Op 0: Identity I
    for (int i = 0; i < kNodes; ++i) at(raw[0], i, i) = 1.0;

    // Op 1 & 2: Forward (25->1) and Backward (0->24) 1-die Markov transition
    for (int i = 1; i <= 25; ++i) {
        for (int d = 1; d <= 6; ++d) {
            if (i - d >= 1) at(raw[1], i, i - d) += 1.0 / 6.0;
        }
    }
    for (int i = 0; i <= 24; ++i) {
        for (int d = 1; d <= 6; ++d) {
            if (i + d <= 24) at(raw[2], i, i + d) += 1.0 / 6.0;
        }
    }

    // Op 3 & 4: Exact 36-roll 2-die forward and backward kernels
    for (int i = 1; i <= 25; ++i) {
        for (int d = 1; d <= 12; ++d) {
            if (i - d >= 1) at(raw[3], i, i - d) += p2die[d];
        }
    }
    for (int i = 0; i <= 24; ++i) {
        for (int d = 1; d <= 12; ++d) {
            if (i + d <= 24) at(raw[4], i, i + d) += p2die[d];
        }
    }

    // Op 5: 1-hop adjacency A_1 on 1..24 (prime continuity)
    double A1[kNodes * kNodes]{};
    for (int i = 1; i <= 24; ++i) {
        if (i > 1)  { at(A1, i, i - 1) = 1.0; at(raw[5], i, i - 1) = 1.0; }
        if (i < 24) { at(A1, i, i + 1) = 1.0; at(raw[5], i, i + 1) = 1.0; }
    }

    // Op 6: 2-hop & 6-point prime/bar-point resonance stencil
    for (int i = 1; i <= 24; ++i) {
        if (i - 2 >= 1)  at(raw[6], i, i - 2) += 0.5;
        if (i + 2 <= 24) at(raw[6], i, i + 2) += 0.5;
        if (i - 6 >= 1)  at(raw[6], i, i - 6) += 1.0;
        if (i + 6 <= 24) at(raw[6], i, i + 6) += 1.0;
    }

    // Helper: 26x26 Gauss-Jordan inversion in FP64
    auto invert26 = [](const double A[kNodes * kNodes], double inv[kNodes * kNodes]) {
        double aug[kNodes][2 * kNodes]{};
        for (int i = 0; i < kNodes; ++i) {
            for (int j = 0; j < kNodes; ++j) aug[i][j] = A[i * kNodes + j];
            aug[i][kNodes + i] = 1.0;
        }
        for (int c = 0; c < kNodes; ++c) {
            int piv = c;
            for (int r = c + 1; r < kNodes; ++r)
                if (std::fabs(aug[r][c]) > std::fabs(aug[piv][c])) piv = r;
            if (piv != c) for (int j = 0; j < 2 * kNodes; ++j) std::swap(aug[c][j], aug[piv][j]);
            const double id = 1.0 / aug[c][c];
            for (int j = 0; j < 2 * kNodes; ++j) aug[c][j] *= id;
            for (int r = 0; r < kNodes; ++r) {
                if (r == c) continue;
                const double f = aug[r][c];
                if (f == 0.0) continue;
                for (int j = 0; j < 2 * kNodes; ++j) aug[r][j] -= f * aug[c][j];
            }
        }
        for (int i = 0; i < kNodes; ++i)
            for (int j = 0; j < kNodes; ++j) inv[i * kNodes + j] = aug[i][kNodes + j];
    };

    // Op 7: Screened 1D Neumann Diffusion Green's operator (0.5 I + L_N)^{-1}
    // Op 8: Screened 1D Dirichlet Diffusion Green's operator (0.5 I + L_D)^{-1}
    // Op 9: Antiferromagnetic / odd-even prime resolvent (I + 0.25 A_1)^{-1}
    double M_neum[kNodes * kNodes]{}, M_dir[kNodes * kNodes]{}, M_afm[kNodes * kNodes]{};
    for (int i = 0; i < kNodes; ++i) {
        double deg = 0.0;
        for (int j = 0; j < kNodes; ++j) deg += at(A1, i, j);
        for (int j = 0; j < kNodes; ++j) {
            at(M_neum, i, j) = (i == j ? (0.5 + deg) : 0.0) - at(A1, i, j);
            at(M_dir, i, j)  = (i == j ? (0.5 + 2.0) : 0.0) - at(A1, i, j);
            at(M_afm, i, j)  = (i == j ? 1.0 : 0.0) + 0.25 * at(A1, i, j);
        }
    }
    invert26(M_neum, raw[7]);
    invert26(M_dir,  raw[8]);
    invert26(M_afm,  raw[9]);

    // Op 10: Bar-to-Home bidirectional entry coupling
    for (int p = 1; p <= 6; ++p) {
        at(raw[10], 0, p)  = 1.0 / 6.0;
        at(raw[10], p, 0)  = 1.0 / 6.0;
        at(raw[10], 25, 25 - p) = 1.0 / 6.0;
        at(raw[10], 25 - p, 25) = 1.0 / 6.0;
    }

    // Softmax-gauge row centering + unit RMS scaling
    constexpr int kPairs = kNodes * kNodes;
    for (int r = 0; r < kAnaOps; ++r) {
        for (int i = 0; i < kNodes; ++i) {
            double mu = 0.0;
            for (int j = 0; j < kNodes; ++j) mu += raw[r][i * kNodes + j];
            mu /= double(kNodes);
            for (int j = 0; j < kNodes; ++j) raw[r][i * kNodes + j] -= mu;
        }
        double s2 = 0.0;
        for (int p = 0; p < kPairs; ++p) s2 += raw[r][p] * raw[r][p];
        const double inv_rms = 1.0 / std::sqrt(std::max(1e-24, s2 / double(kPairs)));
        for (int p = 0; p < kPairs; ++p) raw[r][p] *= inv_rms;
    }

    // 11x11 Gram matrix + 60-sweep cyclic Jacobi eigendecomposition + Lowdin S^{-1/2}
    double S[kAnaOps][kAnaOps]{}, V[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i) {
        V[i][i] = 1.0;
        for (int j = 0; j < kAnaOps; ++j) {
            double dot = 0.0;
            for (int p = 0; p < kPairs; ++p) dot += raw[i][p] * raw[j][p];
            S[i][j] = dot / double(kPairs);
        }
    }
    for (int sw = 0; sw < 60; ++sw) {
        for (int p = 0; p < kAnaOps; ++p) {
            for (int q = p + 1; q < kAnaOps; ++q) {
                const double apq = S[p][q];
                if (std::fabs(apq) < 1e-15) continue;
                const double tau = (S[q][q] - S[p][p]) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = S[p][p] - t * apq;
                const double aqq = S[q][q] + t * apq;
                S[p][p] = app; S[q][q] = aqq; S[p][q] = S[q][p] = 0.0;
                for (int k = 0; k < kAnaOps; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = S[k][p], akq = S[k][q];
                    S[k][p] = S[p][k] = c * akp - s * akq;
                    S[k][q] = S[q][k] = s * akp + c * akq;
                }
                for (int k = 0; k < kAnaOps; ++k) {
                    const double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    double Smh[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i) {
        for (int j = 0; j < kAnaOps; ++j) {
            double acc = 0.0;
            for (int k = 0; k < kAnaOps; ++k) {
                acc += V[i][k] * (1.0 / std::sqrt(std::max(1e-12, S[k][k]))) * V[j][k];
            }
            Smh[i][j] = acc;
        }
    }
    for (int r = 0; r < kAnaOps; ++r) {
        for (int p = 0; p < kPairs; ++p) {
            double acc = 0.0;
            for (int k = 0; k < kAnaOps; ++k) acc += Smh[r][k] * raw[k][p];
            G.ana26_f64[r][p] = acc;
            G.ana26_f32[r][p] = float(acc);
        }
    }

    // Verify exact startup orthonormality
    double max_err = 0.0;
    for (int i = 0; i < kAnaOps; ++i) {
        for (int j = 0; j < kAnaOps; ++j) {
            double dot = 0.0;
            for (int p = 0; p < kPairs; ++p) dot += G.ana26_f64[i][p] * G.ana26_f64[j][p];
            max_err = std::max(max_err, std::fabs(dot / double(kPairs) - (i == j ? 1.0 : 0.0)));
        }
    }
    G.ortho_err = max_err;
    if (max_err > 1e-10) {
        throw std::runtime_error("Cirno9bg analytical Green's basis failed Lowdin orthonormality gate!");
    }
    G.initialized = true;
}

// -----------------------------------------------------------------------------
// Layer-0 SWAR Backgammon Hopf PDE (Zero Parameters)
// Computes df[26][18], gcode[26][26] (0..3), phi[32], and physical outcome masks
// Board convention: post-move POV (mover = +checkers moving 24->1, opp_on_roll = -checkers 1->24)
// -----------------------------------------------------------------------------
struct Layer0BgOut {
    float df[kNodes * kHopfFeats]{};       // [26][18], all in [-1, 1]
    uint64_t gmask[kNodes]{};              // 2-bit gauge codes for j=0..25: (gmask[i] >> (2*j)) & 3
    float phi[kPhaseDim]{};                // [32], all in [-1, 1]
    uint8_t outcome_mask[6]{1, 1, 1, 1, 1, 1}; // physically possible classes
    int my_off = 0, opp_off = 0;
};

static inline void ComputeReachAndHits(
    uint32_t mover_occ, uint32_t mover_bar, uint32_t opp_made, uint32_t opp_blots,
    bool forward_down, int hit_cnt[26], int& any_hit_36, int cover_cnt[26])
{
    // mover_occ: bitmask of points 1..24 where mover has >=1 checker
    // opp_made : bitmask of points 1..24 where opponent has >=2 checkers (blocked)
    // opp_blots: bitmask of points 1..24 where opponent has ==1 checker
    // forward_down=true: mover moves 25->1 (my); false: mover moves 0->24 (opp)
    constexpr uint32_t kBoardMask = 0x01FFFFFEu; // bits 1..24
    const uint32_t open = kBoardMask & ~opp_made;
    any_hit_36 = 0;
    std::memset(hit_cnt, 0, 26 * sizeof(int));
    std::memset(cover_cnt, 0, 26 * sizeof(int));

    auto step = [&](uint32_t src, int d) -> uint32_t {
        return forward_down ? ((src >> d) & open) : ((src << d) & open);
    };
    auto bar_entry = [&](int d) -> uint32_t {
        const int pt = forward_down ? (25 - d) : d;
        return ((1u << pt) & open);
    };

    for (int r = 0; r < 21; ++r) {
        const int d1 = kDice21[r].d1;
        const int d2 = kDice21[r].d2;
        const int w  = kDice21[r].weight;
        uint32_t reach = 0u;
        uint32_t double_reach = 0u; // points reachable by 2+ checkers or double cover

        if (mover_bar >= 2) {
            reach = bar_entry(d1) | bar_entry(d2);
            if (d1 == d2) {
                uint32_t e = bar_entry(d1);
                if (e) {
                    reach |= e;
                    // With 2 on bar and doubles, after entering both, 2 more dice remain
                    uint32_t s2 = step(mover_occ | e, d1);
                    uint32_t s3 = step(s2, d1);
                    reach |= s2 | s3;
                }
            }
        } else if (mover_bar == 1) {
            uint32_t e1 = bar_entry(d1);
            uint32_t e2 = bar_entry(d2);
            if (d1 == d2) {
                if (e1) {
                    uint32_t s2 = step(mover_occ | e1, d1);
                    uint32_t s3 = step(s2, d1);
                    uint32_t s4 = step(s3, d1);
                    reach = e1 | s2 | s3 | s4;
                }
            } else {
                if (e1) reach |= e1 | step(mover_occ | e1, d2);
                if (e2) reach |= e2 | step(mover_occ | e2, d1);
            }
        } else {
            if (d1 == d2) {
                uint32_t s1 = step(mover_occ, d1);
                uint32_t s2 = step(s1, d1);
                uint32_t s3 = step(s2, d1);
                uint32_t s4 = step(s3, d1);
                reach = s1 | s2 | s3 | s4;
                double_reach = s1;
            } else {
                uint32_t s1 = step(mover_occ, d1);
                uint32_t s2 = step(mover_occ, d2);
                uint32_t s12 = step(s1, d2) | step(s2, d1);
                reach = s1 | s2 | s12;
                double_reach = s1 & s2;
            }
        }

        const uint32_t hits = reach & opp_blots;
        if (hits) {
            any_hit_36 += w;
            uint32_t m = hits;
            while (m) {
                const int pt = __builtin_ctz(m);
                m &= m - 1u;
                hit_cnt[pt] += w;
            }
        }
        // Cover / build reach onto non-blocked board points
        uint32_t cm = (reach | double_reach) & kBoardMask;
        while (cm) {
            const int pt = __builtin_ctz(cm);
            cm &= cm - 1u;
            cover_cnt[pt] += w;
        }
    }
}

static inline void RunLayer0Bg(const Board& b, Layer0BgOut& out) {
    std::memset(&out, 0, sizeof(out));

    uint32_t my_occ = 0, my_made = 0, my_blot = 0;
    uint32_t op_occ = 0, op_made = 0, op_blot = 0;
    int my_on = b[25], op_on = b[0];
    int my_max_pt = (b[25] > 0) ? 25 : 0;
    int op_min_pt = (b[0] > 0)  ? 0  : 25;

    for (int i = 1; i <= 24; ++i) {
        if (b[i] > 0) {
            my_occ |= (1u << i);
            my_on += b[i];
            if (b[i] >= 2) my_made |= (1u << i);
            else my_blot |= (1u << i);
            if (i > my_max_pt) my_max_pt = i;
        } else if (b[i] < 0) {
            const int oc = -b[i];
            op_occ |= (1u << i);
            op_on += oc;
            if (oc >= 2) op_made |= (1u << i);
            else op_blot |= (1u << i);
            if (i < op_min_pt) op_min_pt = i;
        }
    }

    const int my_off = 15 - my_on;
    const int op_off = 15 - op_on;
    out.my_off = my_off;
    out.opp_off = op_off;

    // Physical outcome masks [0:win_bg, 1:win_gam, 2:win_s, 3:lose_s, 4:lose_gam, 5:lose_bg]
    const bool op_in_my_home = (b[0] > 0) || ((op_occ & 0x7Eu) != 0u);
    const bool my_in_op_home = (b[25] > 0) || ((my_occ & 0x01F80000u) != 0u);
    out.outcome_mask[0] = (op_off == 0 && op_in_my_home) ? 1 : 0;
    out.outcome_mask[1] = (op_off == 0) ? 1 : 0;
    out.outcome_mask[2] = 1;
    out.outcome_mask[3] = 1;
    out.outcome_mask[4] = (my_off == 0) ? 1 : 0;
    out.outcome_mask[5] = (my_off == 0 && my_in_op_home) ? 1 : 0;

    // Exact 36-roll bitboard hit & cover counts for both sides
    int opp_hits_my[26], my_hits_opp[26];
    int opp_cov[26], my_cov[26];
    int opp_any_hit = 0, my_any_hit = 0;
    ComputeReachAndHits(op_occ, uint32_t(b[0]), my_made, my_blot, false, opp_hits_my, opp_any_hit, opp_cov);
    ComputeReachAndHits(my_occ, uint32_t(b[25]), op_made, op_blot, true,  my_hits_opp, my_any_hit,  my_cov);

    // Contiguous prime lengths at each point
    int my_plen[26]{}, op_plen[26]{};
    int my_max_p = 0, op_max_p = 0;
    for (int i = 1; i <= 24; ) {
        if (my_made & (1u << i)) {
            int j = i;
            while (j <= 24 && (my_made & (1u << j))) ++j;
            int len = j - i;
            if (len > my_max_p) my_max_p = len;
            for (int k = i; k < j; ++k) my_plen[k] = len;
            i = j;
        } else ++i;
    }
    for (int i = 1; i <= 24; ) {
        if (op_made & (1u << i)) {
            int j = i;
            while (j <= 24 && (op_made & (1u << j))) ++j;
            int len = j - i;
            if (len > op_max_p) op_max_p = len;
            for (int k = i; k < j; ++k) op_plen[k] = len;
            i = j;
        } else ++i;
    }

    const int my_home_closed = __builtin_popcount(my_made & 0x7Eu);
    const int op_home_closed = __builtin_popcount(op_made & 0x01F80000u);

    // Fill 18 per-node bounded features df[26][18]
    for (int i = 0; i < kNodes; ++i) {
        float* f = out.df + i * kHopfFeats;
        int mc = 0, oc = 0;
        if (i == 0)       oc = b[0];
        else if (i == 25) mc = b[25];
        else if (b[i] > 0) mc = b[i];
        else if (b[i] < 0) oc = -b[i];

        f[0] = (mc >= 1) ? 1.0f : 0.0f;
        f[1] = (mc >= 2) ? 1.0f : 0.0f;
        f[2] = (mc >= 3) ? 1.0f : 0.0f;
        f[3] = (mc >= 4) ? std::min(1.0f, float(mc - 3) * 0.25f) : 0.0f;
        f[4] = (oc >= 1) ? 1.0f : 0.0f;
        f[5] = (oc >= 2) ? 1.0f : 0.0f;
        f[6] = (oc >= 3) ? 1.0f : 0.0f;
        f[7] = (oc >= 4) ? std::min(1.0f, float(oc - 3) * 0.25f) : 0.0f;

        if (i >= 1 && i <= 24) {
            f[8]  = float(opp_hits_my[i]) / 36.0f;
            f[9]  = float(my_hits_opp[i]) / 36.0f;
            f[10] = float(my_cov[i]) / 36.0f;
            f[11] = float(opp_cov[i]) / 36.0f;
            f[12] = std::min(1.0f, float(my_plen[i]) / 6.0f);
            f[13] = std::min(1.0f, float(op_plen[i]) / 6.0f);
            // 6-point obstruction window ahead
            const uint32_t my_ahead_mask = ((i > 1) ? (((1u << std::min(6, i - 1)) - 1u) << std::max(1, i - 6)) : 0u);
            const uint32_t op_ahead_mask = ((i < 24) ? (((1u << std::min(6, 24 - i)) - 1u) << (i + 1)) : 0u);
            f[14] = float(__builtin_popcount(op_made & my_ahead_mask)) / 6.0f;
            f[15] = float(__builtin_popcount(my_made & op_ahead_mask)) / 6.0f;
            f[16] = (mc > 0 && i > op_min_pt) ? 1.0f : ((oc > 0 && i < my_max_pt) ? -1.0f : 0.0f);
            f[17] = std::clamp(float(mc * i - oc * (25 - i)) / 100.0f, -1.0f, 1.0f);
        } else if (i == 25) {
            f[8]  = 0.0f;
            f[14] = float(op_home_closed) / 6.0f;
            f[16] = (mc > 0) ? 1.0f : 0.0f;
            f[17] = std::clamp(float(mc * 25) / 100.0f, -1.0f, 1.0f);
        } else { // i == 0 (opp bar)
            f[9]  = 0.0f;
            f[15] = float(my_home_closed) / 6.0f;
            f[16] = (oc > 0) ? -1.0f : 0.0f;
            f[17] = std::clamp(float(-oc * 25) / 100.0f, -1.0f, 1.0f);
        }
    }

    // 3 pairwise-disjoint 2-bit Backgammon dice-gauge links per (i, j)
    // 1 = direct 1-die open (1..6), 2 = indirect 2-die open (7..12), 3 = prime/point blocked (1..12)
    for (int i = 0; i < kNodes; ++i) {
        const bool i_my = (i == 25) ? (b[25] > 0) : (i >= 1 && b[i] > 0);
        const bool i_op = (i == 0)  ? (b[0] > 0)  : (i >= 1 && b[i] < 0);
        if (!i_my && !i_op) { out.gmask[i] = 0ULL; continue; }
        uint64_t gm = 0ULL;
        const int j_lo = std::max(1, i - 12);
        const int j_hi = std::min(24, i + 12);
        for (int j = j_lo; j <= j_hi; ++j) {
            if (j == i) continue;
            int code = 0;
            if (i_my && j < i) {
                const int dist = i - j;
                const bool j_blocked = (op_made & (1u << j)) != 0u;
                if (dist <= 6) {
                    code = j_blocked ? 3 : 1;
                } else {
                    if (j_blocked) code = 3;
                    else {
                        bool path_open = false;
                        for (int d1 = std::max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = i - d1;
                            if (mid >= 1 && !(op_made & (1u << mid))) { path_open = true; break; }
                        }
                        code = path_open ? 2 : 3;
                    }
                }
            } else if (i_op && j > i) {
                const int dist = j - i;
                const bool j_blocked = (my_made & (1u << j)) != 0u;
                if (dist <= 6) {
                    code = j_blocked ? 3 : 1;
                } else {
                    if (j_blocked) code = 3;
                    else {
                        bool path_open = false;
                        for (int d1 = std::max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = i + d1;
                            if (mid <= 24 && !(my_made & (1u << mid))) { path_open = true; break; }
                        }
                        code = path_open ? 2 : 3;
                    }
                }
            }
            if (code) gm |= (uint64_t(code) << (2 * j));
        }
        out.gmask[i] = gm;
    }

    // 32 Global Backgammon Phase & Tactical Invariants phi[32] (all bounded [-1, 1])
    const bool race = IsRace(b);
    const bool bear = IsBearoff(b);
    const bool crash = IsCrashed(b);
    auto pips = PipCounts(b);
    auto keith = KeithCounts(b);

    // Break-contact pips, back anchors, timing, wastage, back-checker escape probs
    int my_bc_pips = 0, op_bc_pips = 0;
    int my_anchors = 0, op_anchors = 0;
    int my_timing = 0, op_timing = 0;
    int my_waste = 0, op_waste = 0;
    for (int i = 1; i <= 24; ++i) {
        if (b[i] > 0) {
            if (i > op_min_pt) my_bc_pips += b[i] * (i - op_min_pt);
            if (i >= 19 && b[i] >= 2) ++my_anchors;
            if (i >= 7 && i <= 18) my_timing += b[i] * (i - 6);
            if (i <= 3 && b[i] > 2) my_waste += (b[i] - 2) * (4 - i);
        } else if (b[i] < 0) {
            const int oc = -b[i];
            if (i < my_max_pt) op_bc_pips += oc * (my_max_pt - i);
            if (i <= 6 && oc >= 2) ++op_anchors;
            if (i >= 7 && i <= 18) op_timing += oc * (19 - i);
            if (i >= 22 && oc > 2) op_waste += (oc - 2) * (i - 21);
        }
    }
    if (b[25] > 0) my_bc_pips += b[25] * (25 - op_min_pt);
    if (b[0] > 0)  op_bc_pips += b[0] * my_max_pt;

    // Back-checker escape probability (number of rolls out of 36 allowing furthest checker to pass opponent's front block)
    auto back_escape_36 = [](int back_pt, uint32_t foe_made, bool down) -> float {
        if (down) {
            if (back_pt <= 12) return 1.0f;
            int esc = 0;
            for (int r = 0; r < 21; ++r) {
                const int d1 = kDice21[r].d1, d2 = kDice21[r].d2, w = kDice21[r].weight;
                bool ok = false;
                auto clr = [&](int pt) { return pt >= 1 && !(foe_made & (1u << pt)); };
                if (back_pt - d1 <= 18 && clr(back_pt - d1)) ok = true;
                if (back_pt - d2 <= 18 && clr(back_pt - d2)) ok = true;
                if (!ok && back_pt - d1 - d2 <= 18 && clr(back_pt - d1 - d2) &&
                    (clr(back_pt - d1) || clr(back_pt - d2))) ok = true;
                if (ok) esc += w;
            }
            return float(esc) / 36.0f;
        } else {
            if (back_pt >= 13) return 1.0f;
            int esc = 0;
            for (int r = 0; r < 21; ++r) {
                const int d1 = kDice21[r].d1, d2 = kDice21[r].d2, w = kDice21[r].weight;
                bool ok = false;
                auto clr = [&](int pt) { return pt <= 24 && !(foe_made & (1u << pt)); };
                if (back_pt + d1 >= 7 && clr(back_pt + d1)) ok = true;
                if (back_pt + d2 >= 7 && clr(back_pt + d2)) ok = true;
                if (!ok && back_pt + d1 + d2 >= 7 && clr(back_pt + d1 + d2) &&
                    (clr(back_pt + d1) || clr(back_pt + d2))) ok = true;
                if (ok) esc += w;
            }
            return float(esc) / 36.0f;
        }
    };

    float* p = out.phi;
    p[0]  = 1.0f;
    p[1]  = race ? 1.0f : 0.0f;
    p[2]  = bear ? 1.0f : 0.0f;
    p[3]  = crash ? 1.0f : 0.0f;
    p[4]  = std::min(1.0f, float(pips.first) / 200.0f);
    p[5]  = std::min(1.0f, float(pips.second) / 200.0f);
    p[6]  = std::clamp(float(pips.second - pips.first) / 60.0f, -1.0f, 1.0f);
    p[7]  = float(my_off) / 15.0f;
    p[8]  = float(op_off) / 15.0f;
    p[9]  = (my_off == 0) ? 1.0f : 0.0f;
    p[10] = (op_off == 0) ? 1.0f : 0.0f;
    p[11] = out.outcome_mask[5] ? 1.0f : 0.0f;
    p[12] = out.outcome_mask[0] ? 1.0f : 0.0f;
    p[13] = std::min(1.0f, float(b[25]) * 0.25f);
    p[14] = std::min(1.0f, float(b[0]) * 0.25f);
    p[15] = float(my_home_closed) / 6.0f;
    p[16] = float(op_home_closed) / 6.0f;
    p[17] = std::min(1.0f, float(my_max_p) / 6.0f);
    p[18] = std::min(1.0f, float(op_max_p) / 6.0f);
    p[19] = float(opp_any_hit) / 36.0f;
    p[20] = float(my_any_hit) / 36.0f;
    p[21] = std::clamp(float(op_bc_pips - my_bc_pips) / 100.0f, -1.0f, 1.0f);
    p[22] = std::min(1.0f, float(my_anchors) / 3.0f);
    p[23] = std::min(1.0f, float(op_anchors) / 3.0f);
    p[24] = std::clamp((keith.second - keith.first) / 60.0f, -1.0f, 1.0f);
    p[25] = (b[25] > 0) ? float(op_home_closed * op_home_closed) / 36.0f : 0.0f;
    p[26] = (b[0] > 0)  ? float(my_home_closed * my_home_closed) / 36.0f : 0.0f;
    p[27] = race ? 1.0f : back_escape_36(my_max_pt, op_made, true);
    p[28] = race ? 1.0f : back_escape_36(op_min_pt, my_made, false);
    p[29] = std::min(1.0f, float(my_timing) / 120.0f);
    p[30] = std::min(1.0f, float(op_timing) / 120.0f);
    p[31] = std::clamp(float(my_waste - op_waste) / 30.0f, -1.0f, 1.0f);

    // v14 Extra 16 zero-redundancy Backgammon race/bearoff/prime/gammon/blot invariants phi[32..47]
    const int my_on_cnt = 15 - my_off;
    const int op_on_cnt = 15 - op_off;
    int my_out_h = b[25], op_out_h = b[0];
    int my_xov = b[25] * 4, op_xov = b[0] * 4;
    int my_gaps = 0, op_gaps = 0;
    int op_p_front = 0, my_p_front = 25;
    int my_in_op_h = b[25], op_in_my_h = b[0];
    for (int i = 1; i <= 24; ++i) {
        if (op_plen[i] >= 3 && i > op_p_front) op_p_front = i;
        if (my_plen[i] >= 3 && i < my_p_front) my_p_front = i;
        if (b[i] > 0) {
            const int mc = b[i];
            if (i >= 7)  my_out_h += mc;
            if (i >= 19) my_in_op_h += mc;
            my_xov += mc * ((i - 1) / 6);
        } else if (b[i] < 0) {
            const int oc = -b[i];
            if (i <= 18) op_out_h += oc;
            if (i <= 6)  op_in_my_h += oc;
            op_xov += oc * ((24 - i) / 6);
        }
        if (i <= 6  && b[i] <= 0 && i < my_max_pt) ++my_gaps;
        if (i >= 19 && b[i] >= 0 && i > op_min_pt) ++op_gaps;
    }
    int my_trapped = 0, op_trapped = 0;
    if (op_p_front > 0) {
        my_trapped = b[25];
        for (int i = op_p_front + 1; i <= 24; ++i) if (b[i] > 0) my_trapped += b[i];
    }
    if (my_p_front < 25) {
        op_trapped = b[0];
        for (int i = 1; i < my_p_front; ++i) if (b[i] < 0) op_trapped += -b[i];
    }
    const int my_blots_cnt = __builtin_popcount(my_blot);
    const int op_blots_cnt = __builtin_popcount(op_blot);

    p[32] = std::clamp(float(pips.second - pips.first) / std::sqrt(float(pips.first + pips.second) + 4.0f) * 0.2f, -1.0f, 1.0f);
    p[33] = std::clamp((keith.second - keith.first) / std::sqrt(keith.first + keith.second + 4.0f) * 0.2f, -1.0f, 1.0f);
    p[34] = (my_on_cnt & 1) ? 1.0f : -1.0f;
    p[35] = (op_on_cnt & 1) ? 1.0f : -1.0f;
    p[36] = float(my_out_h) / 15.0f;
    p[37] = float(op_out_h) / 15.0f;
    p[38] = std::min(1.0f, float(my_xov) / 30.0f);
    p[39] = std::min(1.0f, float(op_xov) / 30.0f);
    p[40] = float(my_gaps) / 6.0f;
    p[41] = float(op_gaps) / 6.0f;
    p[42] = std::min(1.0f, float(my_trapped) * 0.2f);
    p[43] = std::min(1.0f, float(op_trapped) * 0.2f);
    p[44] = std::min(1.0f, float(my_in_op_h) * 0.2f);
    p[45] = std::min(1.0f, float(op_in_my_h) * 0.2f);
    p[46] = std::min(1.0f, float(my_blots_cnt) * 0.2f);
    p[47] = std::min(1.0f, float(op_blots_cnt) * 0.2f);
}

// -----------------------------------------------------------------------------
// Parameter Layout & Spec Builder (Full = 31,938 params <= 32,000; Tiny = Gradcheck)
// -----------------------------------------------------------------------------
struct ParamSpan {
    std::string name;
    int off = 0, len = 0;
    int rows = 0, cols = 0;
    bool decay = false;
    bool is_mat = false;
};

struct MicroBlkOff {
    int mqk_abw, mqk_ang, v_scale, r_V, U_e, U_pq, U_pk, w_gauge;
    int beta, omega_a, gamma_a;
    int P_in, W_up, b_up, W_dn, b_dn, Q_out, b_out, omega_m, gamma_m;
};

struct CirnoSpec {
    int id = 1;
    std::string name;
    int H = 24, D = 72;
    int K1 = 1, K2 = 2, Km = 2;
    int R_ax = 16, d_hid = 48;
    int R_ax_m = 12, d_hid_m = 32;
    int emacro_rank = 8;
    int mnorm_grp = 4; // 4 groups x 4 quadrant types = 16 dims
    int mnorm_dim = 16;
    int val_feat = 592; // 6*D + D(glb) + D(std) + 16(mnorm)
    int R_ro = 18;      // v14 2x High-Rank Shared Readout (31,741 total params <= 32,000!)
    bool tie_micro = true;
    int scr_in = kScrIn, scr_hid = kScrHid, scr_out = kScrOut;

    int off_pos_emb = 0, off_hopf_w = 0;
    MicroBlkOff blk[2]{};
    int off_vrot = 0, off_vrot_vc = 0, off_wvc = 0, off_om_vc = 0, off_gam_vc = 0;
    int off_m_tbias = 0, off_m_mqk_abw = 0, off_m_mqk_ang = 0, off_m_vscale = 0, off_m_rV = 0;
    int off_m_ebias = 0, off_m_eU = 0, off_m_eV = 0;
    int off_m_beta = 0, off_m_oma = 0, off_m_gama = 0;
    int off_m_pin = 0, off_m_pphi = 0, off_m_wup = 0, off_m_bup = 0;
    int off_m_wdn = 0, off_m_bdn = 0, off_m_qout = 0, off_m_bout = 0, off_m_omm = 0, off_m_gamm = 0;

    // Shared High-Rank Readout (R_ro=9) -> 6-outcome probs + 4-state Janowski-residual cubeful equity
    int off_V_ro = 0, off_W_fg = 0, off_W_fb = 0;
    int off_W_plin = 0, off_W_pres = 0, off_W_pphi = 0, off_b_p = 0;
    int off_W_clin = 0, off_W_cres = 0, off_W_cphi = 0, off_b_c = 0;

    // Built-in Ultra-Fast CirnoScreenV2 Reply Screener (176 -> 10 -> 3 = 1,803 params)
    int off_S_w1 = 0, off_S_b1 = 0, off_S_w2 = 0, off_S_b2 = 0;

    int total_params = 0;
    std::vector<ParamSpan> spans;
    std::vector<uint8_t> decay_mask;

    static CirnoSpec Build(int spec_id) {
        CirnoSpec sp;
        sp.id = spec_id;
        if (spec_id == 0) {
            sp.name = "Cirno9bg_Tiny_Gradcheck";
            sp.H = 6; sp.D = 18;
            sp.K1 = 2; sp.K2 = 2; sp.Km = 2;
            sp.R_ax = 6; sp.d_hid = 16;
            sp.R_ax_m = 6; sp.d_hid_m = 12;
            sp.emacro_rank = 4;
            sp.mnorm_grp = 2;
            sp.mnorm_dim = 8;
            sp.R_ro = 4;
            sp.scr_hid = 4;
        } else if (spec_id == 1) {
            sp.name = "Cirno9bg_V14_TiedR18";
            sp.H = 24; sp.D = 72;
            sp.K1 = 1; sp.K2 = 2; sp.Km = 2;
            sp.R_ax = 16; sp.d_hid = 48;
            sp.R_ax_m = 12; sp.d_hid_m = 32;
            sp.emacro_rank = 8;
            sp.mnorm_grp = 4;
            sp.mnorm_dim = 16;
            sp.R_ro = 18;
            sp.tie_micro = true;
            sp.scr_hid = kScrHid;
        } else {
            throw std::runtime_error("Unknown Cirno9bg spec_id: " + std::to_string(spec_id));
        }
        sp.val_feat = (kNumRegs + 2) * sp.D + sp.mnorm_dim;

        int cur = 0;
        auto add = [&](const std::string& nm, int r, int c, bool dec, bool mat) -> int {
            const int len = r * c;
            const int off = cur;
            sp.spans.push_back({nm, off, len, r, c, dec, mat && r >= 2 && c >= 2});
            cur += len;
            return off;
        };

        // Embedding
        sp.off_pos_emb = add("pos_emb", kNodes, sp.D, true, true);
        sp.off_hopf_w  = add("hopf_w", kHopfFeats, sp.D, true, true);

        // Micro PDE Stage(s): v14 weight-ties Stage 0 & Stage 1 (blk[1] = blk[0]) freeing 7,024 params!
        const int n_micro_blks = sp.tie_micro ? 1 : 2;
        for (int st = 0; st < n_micro_blks; ++st) {
            const std::string px = "b" + std::to_string(st) + "_";
            auto& b = sp.blk[st];
            b.mqk_abw = add(px + "mqk_abw", sp.H, 5, true, false);
            b.mqk_ang = add(px + "mqk_ang", sp.H, 2, false, false);
            b.v_scale = add(px + "v_scale", sp.H, 1, false, false);
            b.r_V     = add(px + "r_V",     sp.H, 3, true, false);
            b.U_e     = add(px + "U_e",     sp.H, kAnaOps, false, true);
            b.U_pq    = add(px + "U_pq",    sp.H, kNodes, false, true);
            b.U_pk    = add(px + "U_pk",    sp.H, kNodes, false, true);
            b.w_gauge = add(px + "w_gauge", sp.H, kGaugeLinks, false, false);
            b.beta    = add(px + "beta",    sp.H, 1, false, false);
            b.omega_a = add(px + "omega_a", sp.H, 1, false, false);
            b.gamma_a = add(px + "gamma_a", sp.H, 1, false, false);

            b.P_in    = add(px + "P_in",    sp.R_ax, 2 * sp.D, true, true);
            b.W_up    = add(px + "W_up",    sp.d_hid, sp.R_ax, true, true);
            b.b_up    = add(px + "b_up",    sp.d_hid, 1, false, false);
            b.W_dn    = add(px + "W_dn",    sp.R_ax, sp.d_hid, true, true);
            b.b_dn    = add(px + "b_dn",    sp.R_ax, 1, false, false);
            b.Q_out   = add(px + "Q_out",   sp.D, sp.R_ax, true, true);
            b.b_out   = add(px + "b_out",   sp.D, 1, false, false);
            b.omega_m = add(px + "omega_m", sp.H, 1, false, false);
            b.gamma_m = add(px + "gamma_m", sp.H, 1, false, false);
        }
        if (sp.tie_micro) sp.blk[1] = sp.blk[0];

        // Kadanoff V-Cycle & Restriction
        sp.off_vrot    = add("V_rot",    kNumSlots * sp.H, 3, true, false);
        sp.off_vrot_vc = add("V_rot_vc", kVcUntied * sp.H, 3, true, false);
        sp.off_wvc     = add("w_vc",     sp.H, kVcChans, false, false);
        sp.off_om_vc   = add("omega_vc", sp.H, 1, false, false);
        sp.off_gam_vc  = add("gamma_vc", sp.H, 1, false, false);

        // 6-Region Front Macro-Spinor PDE
        sp.off_m_tbias   = add("m_type_bias", kNumRegs, sp.D, true, true);
        sp.off_m_mqk_abw = add("m_mqk_abw",   sp.H, 5, true, false);
        sp.off_m_mqk_ang = add("m_mqk_ang",   sp.H, 2, false, false);
        sp.off_m_vscale  = add("m_v_scale",   sp.H, 1, false, false);
        sp.off_m_rV      = add("m_r_V",       sp.H, 3, true, false);
        sp.off_m_ebias   = add("m_E_bias",    kNumRegs * kNumRegs, 1, true, false);
        sp.off_m_eU      = add("m_E_U",       sp.H, sp.emacro_rank, true, true);
        sp.off_m_eV      = add("m_E_V",       sp.emacro_rank, kNumRegs * kNumRegs, true, true);
        sp.off_m_beta    = add("m_beta",      sp.H, 1, false, false);
        sp.off_m_oma     = add("m_omega_a",   sp.H, 1, false, false);
        sp.off_m_gama    = add("m_gamma_a",   sp.H, 1, false, false);
        sp.off_m_pin     = add("m_P_in",      sp.R_ax_m, 2 * sp.D, true, true);
        sp.off_m_pphi    = add("m_P_phi",     sp.R_ax_m, kPhaseDim, true, true);
        sp.off_m_wup     = add("m_W_up",      sp.d_hid_m, sp.R_ax_m, true, true);
        sp.off_m_bup     = add("m_b_up",      sp.d_hid_m, 1, false, false);
        sp.off_m_wdn     = add("m_W_dn",      sp.R_ax_m, sp.d_hid_m, true, true);
        sp.off_m_bdn     = add("m_b_dn",      sp.R_ax_m, 1, false, false);
        sp.off_m_qout    = add("m_Q_out",     sp.D, sp.R_ax_m, true, true);
        sp.off_m_bout    = add("m_b_out",     sp.D, 1, false, false);
        sp.off_m_omm     = add("m_omega_m",   sp.H, 1, false, false);
        sp.off_m_gamm    = add("m_gamma_m",   sp.H, 1, false, false);

        // v13 Shared High-Rank Readout (R_ro=9 -> 6,414 params, 2.25x cubeful rank!)
        sp.off_V_ro   = add("V_ro",   sp.R_ro, sp.val_feat, true, true);
        sp.off_W_fg   = add("W_fg",   sp.R_ro, kPhaseDim,   true, true);
        sp.off_W_fb   = add("W_fb",   sp.R_ro, kPhaseDim,   true, true);
        sp.off_W_plin = add("W_plin", 6,       sp.R_ro,     true, true);
        sp.off_W_pres = add("W_pres", 6,       sp.R_ro,     true, true);
        sp.off_W_pphi = add("W_pphi", 6,       kPhaseDim,   true, true);
        sp.off_b_p    = add("b_p",    6,       1,           false, false);
        sp.off_W_clin = add("W_clin", 4,       sp.R_ro,     true, true);
        sp.off_W_cres = add("W_cres", 4,       sp.R_ro,     true, true);
        sp.off_W_cphi = add("W_cphi", 4,       kPhaseDim,   true, true);
        sp.off_b_c    = add("b_c",    4,       1,           false, false);

        // v13 Built-in Ultra-Fast CirnoScreenV2 Reply Screener (176 -> 10 -> 3 = 1,803 params!)
        sp.off_S_w1   = add("S_w1",   sp.scr_hid, sp.scr_in,  true, true);
        sp.off_S_b1   = add("S_b1",   sp.scr_hid, 1,          false, false);
        sp.off_S_w2   = add("S_w2",   sp.scr_out, sp.scr_hid, true, true);
        sp.off_S_b2   = add("S_b2",   sp.scr_out, 1,          false, false);

        sp.total_params = cur;
        sp.decay_mask.assign(size_t(cur), 0);
        for (const auto& s : sp.spans) {
            if (s.decay) std::fill(sp.decay_mask.begin() + s.off, sp.decay_mask.begin() + s.off + s.len, uint8_t(1));
        }
        if (spec_id == 1 && sp.total_params > kMaxParamCap) {
            throw std::runtime_error("Cirno9bg spec exceeds 32,000 parameter budget!");
        }
        return sp;
    }

    std::vector<std::tuple<std::string, int, int, int, bool>> BuildMp2sMatrices() const {
        std::vector<std::tuple<std::string, int, int, int, bool>> mats;
        for (const auto& s : spans) {
            if (s.is_mat) mats.emplace_back(s.name, s.off, s.rows, s.cols, s.decay);
        }
        return mats;
    }
};

// Physics-informed initialization mirroring Mars v4 (near-identity Q_out, polar S^2 seeds)
inline std::vector<float> InitParams(const CirnoSpec& sp, uint32_t seed = 20261226u) {
    std::mt19937 rng(seed);
    auto gauss = [&](float sd) { return std::normal_distribution<float>(0.0f, sd)(rng); };
    std::vector<float> P(size_t(sp.total_params), 0.0f);

    // Position embedding: spread around S^2 equator/poles smoothly + small noise
    for (int i = 0; i < kNodes; ++i) {
        for (int h = 0; h < sp.H; ++h) {
            const float ang = 6.2831853f * (float(i) / 26.0f + 0.13f * h);
            float* e = P.data() + sp.off_pos_emb + i * sp.D + 3 * h;
            e[0] = 0.6f * std::cos(ang) + gauss(0.08f);
            e[1] = 0.6f * std::sin(ang) + gauss(0.08f);
            e[2] = 0.4f * (float(i) / 12.5f - 1.0f) + gauss(0.08f);
        }
    }
    for (int i = 0; i < kHopfFeats * sp.D; ++i) P[sp.off_hopf_w + i] = gauss(0.18f / std::sqrt(float(kHopfFeats)));

    auto init_micro = [&](const MicroBlkOff& b) {
        for (int h = 0; h < sp.H; ++h) {
            P[b.mqk_abw + h * 5 + 0] = 0.5f + gauss(0.1f); // iso a
            P[b.mqk_abw + h * 5 + 1] = gauss(0.15f);       // uniaxial b
            P[b.mqk_abw + h * 5 + 2] = gauss(0.10f);       // DM wx
            P[b.mqk_abw + h * 5 + 3] = gauss(0.10f);       // DM wy
            P[b.mqk_abw + h * 5 + 4] = gauss(0.10f);       // DM wz
            P[b.mqk_ang + h * 2 + 0] = 0.5f + 2.0f * float(h) / float(sp.H);
            P[b.mqk_ang + h * 2 + 1] = 0.7f * float(h);
            P[b.v_scale + h] = 0.6f;
            for (int q = 0; q < 3; ++q) P[b.r_V + h * 3 + q] = gauss(0.15f);
            for (int r = 0; r < kAnaOps; ++r) P[b.U_e + h * kAnaOps + r] = gauss(0.15f);
            for (int n = 0; n < kNodes; ++n) {
                P[b.U_pq + h * kNodes + n] = gauss(0.08f);
                P[b.U_pk + h * kNodes + n] = gauss(0.08f);
            }
            for (int g = 0; g < kGaugeLinks; ++g) P[b.w_gauge + h * kGaugeLinks + g] = gauss(0.12f);
            P[b.beta + h]    = -1.5f; // beta ~ 1.9
            P[b.omega_a + h] = -0.3f;
            P[b.gamma_a + h] = -0.4f;
            P[b.omega_m + h] = -0.3f;
            P[b.gamma_m + h] = -0.4f;
        }
        const float sd_pin = std::sqrt(2.0f / float(2 * sp.D));
        for (int i = 0; i < sp.R_ax * 2 * sp.D; ++i) P[b.P_in + i] = gauss(sd_pin * 0.5f);
        const float sd_up = std::sqrt(2.0f / float(sp.R_ax));
        for (int i = 0; i < sp.d_hid * sp.R_ax; ++i) P[b.W_up + i] = gauss(sd_up * 0.7f);
        const float sd_dn = std::sqrt(2.0f / float(sp.d_hid));
        for (int i = 0; i < sp.R_ax * sp.d_hid; ++i) P[b.W_dn + i] = gauss(sd_dn * 0.5f);
        for (int i = 0; i < sp.D * sp.R_ax; ++i) P[b.Q_out + i] = gauss(0.05f / std::sqrt(float(sp.R_ax)));
    };
    init_micro(sp.blk[0]);
    if (!sp.tie_micro) init_micro(sp.blk[1]);

    for (int i = 0; i < kNumSlots * sp.H * 3; ++i) P[sp.off_vrot + i] = gauss(0.12f);
    for (int i = 0; i < kVcUntied * sp.H * 3; ++i) P[sp.off_vrot_vc + i] = gauss(0.12f);
    for (int i = 0; i < sp.H * kVcChans; ++i) P[sp.off_wvc + i] = gauss(0.20f);
    for (int h = 0; h < sp.H; ++h) { P[sp.off_om_vc + h] = -0.5f; P[sp.off_gam_vc + h] = -0.5f; }

    // Macro PDE
    for (int r = 0; r < kNumRegs; ++r) {
        for (int h = 0; h < sp.H; ++h) {
            P[sp.off_m_tbias + r * sp.D + 3 * h + 0] = gauss(0.05f);
            P[sp.off_m_tbias + r * sp.D + 3 * h + 1] = gauss(0.05f);
            P[sp.off_m_tbias + r * sp.D + 3 * h + 2] = 0.35f + gauss(0.05f);
        }
    }
    for (int h = 0; h < sp.H; ++h) {
        P[sp.off_m_mqk_abw + h * 5 + 0] = 0.5f + gauss(0.1f);
        for (int k = 1; k < 5; ++k) P[sp.off_m_mqk_abw + h * 5 + k] = gauss(0.10f);
        P[sp.off_m_mqk_ang + h * 2 + 0] = 0.6f + 1.8f * float(h) / float(sp.H);
        P[sp.off_m_mqk_ang + h * 2 + 1] = 0.9f * float(h);
        P[sp.off_m_vscale + h] = 0.6f;
        for (int q = 0; q < 3; ++q) P[sp.off_m_rV + h * 3 + q] = gauss(0.15f);
        P[sp.off_m_beta + h] = -1.2f;
        P[sp.off_m_oma + h]  = -0.3f;
        P[sp.off_m_gama + h] = -0.4f;
        P[sp.off_m_omm + h]  = -0.3f;
        P[sp.off_m_gamm + h] = -0.4f;
    }
    for (int i = 0; i < sp.H * sp.emacro_rank; ++i) P[sp.off_m_eU + i] = gauss(0.15f);
    for (int i = 0; i < sp.emacro_rank * kNumRegs * kNumRegs; ++i) P[sp.off_m_eV + i] = gauss(0.15f);
    for (int i = 0; i < sp.R_ax_m * 2 * sp.D; ++i) P[sp.off_m_pin + i] = gauss(0.08f);
    for (int i = 0; i < sp.R_ax_m * kPhaseDim; ++i) P[sp.off_m_pphi + i] = gauss(0.15f);
    for (int i = 0; i < sp.d_hid_m * sp.R_ax_m; ++i) P[sp.off_m_wup + i] = gauss(0.25f);
    for (int i = 0; i < sp.R_ax_m * sp.d_hid_m; ++i) P[sp.off_m_wdn + i] = gauss(0.15f);
    for (int i = 0; i < sp.D * sp.R_ax_m; ++i) P[sp.off_m_qout + i] = gauss(0.05f / std::sqrt(float(sp.R_ax_m)));

    // Shared High-Rank Readout & Built-in CirnoScreenV2
    const float sd_vp = 0.5f / std::sqrt(float(sp.val_feat));
    for (int i = 0; i < sp.R_ro * sp.val_feat; ++i) P[sp.off_V_ro + i] = gauss(sd_vp);
    for (int i = 0; i < sp.R_ro * kPhaseDim; ++i) { P[sp.off_W_fg + i] = gauss(0.08f); P[sp.off_W_fb + i] = gauss(0.08f); }
    for (int i = 0; i < 6 * sp.R_ro; ++i) { P[sp.off_W_plin + i] = gauss(0.22f); P[sp.off_W_pres + i] = gauss(0.14f); }
    for (int i = 0; i < 6 * kPhaseDim; ++i) P[sp.off_W_pphi + i] = gauss(0.12f);
    for (int i = 0; i < 4 * sp.R_ro; ++i) { P[sp.off_W_clin + i] = gauss(0.06f); P[sp.off_W_cres + i] = gauss(0.04f); }
    for (int i = 0; i < 4 * kPhaseDim; ++i) P[sp.off_W_cphi + i] = gauss(0.04f);
    for (int i = 0; i < sp.scr_hid * sp.scr_in; ++i) P[sp.off_S_w1 + i] = gauss(0.15f);
    for (int i = 0; i < sp.scr_out * sp.scr_hid; ++i) P[sp.off_S_w2 + i] = gauss(0.15f);
    return P;
}

// Checkpoint Save / Load (C9BG v11, atomic tmp + rename)
inline void SaveCkpt(const std::string& path, const CirnoSpec& sp, const std::vector<float>& P) {
    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint for writing: " + tmp);
    uint32_t meta = kCkptVer | (uint32_t(sp.K1 & 0xFF) << 8) | (uint32_t(sp.K2 & 0xFF) << 16) | (uint32_t(sp.Km & 0xFF) << 24);
    uint32_t hdr[4] = {kCkptMagic, uint32_t(sp.id), uint32_t(sp.total_params), meta};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(P.data()), size_t(sp.total_params) * sizeof(float));
    f.close();
    if (!f) throw std::runtime_error("Failed writing checkpoint: " + tmp);
    std::rename(tmp.c_str(), path.c_str());
}

inline CirnoSpec LoadCkpt(const std::string& path, std::vector<float>& P) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint: " + path);
    uint32_t hdr[4]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != kCkptMagic) throw std::runtime_error("Invalid C9BG magic in " + path);
    if ((hdr[3] & 0xFFu) != kCkptVer) throw std::runtime_error("Unsupported C9BG version in " + path);
    CirnoSpec sp = CirnoSpec::Build(int(hdr[1]));
    if (int(hdr[2]) != sp.total_params) throw std::runtime_error("Param count mismatch in " + path);
    const int k1 = int((hdr[3] >> 8) & 0xFFu);
    const int k2 = int((hdr[3] >> 16) & 0xFFu);
    const int km = int((hdr[3] >> 24) & 0xFFu);
    if (k1 > 0) sp.K1 = k1;
    if (k2 > 0) sp.K2 = k2;
    if (km > 0) sp.Km = km;
    P.resize(size_t(sp.total_params));
    f.read(reinterpret_cast<char*>(P.data()), size_t(sp.total_params) * sizeof(float));
    if (!f) throw std::runtime_error("Truncated checkpoint payload in " + path);
    return sp;
}

// -----------------------------------------------------------------------------
// Scalar Math Helpers (Exact FP64 Oracle & Analytic FP32 VJP Primitives)
// -----------------------------------------------------------------------------
namespace math_detail {

template <typename T> static inline T Sig(T x) { return T(1) / (T(1) + std::exp(-x)); }
template <typename T> static inline T Sp(T x)  { return (x > T(20)) ? x : std::log1p(std::exp(x)); }
template <typename T> static inline T SiLU(T x) { return x * Sig(x); }
template <typename T> static inline T SiLUDeriv(T x) {
    const T s = Sig(x);
    return s * (T(1) + x * (T(1) - s));
}

template <typename T>
static inline void Rot3Fwd(const T v[3], const T s[3], T y[3]) {
    const T d = T(1) / (T(1) + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    const T a0 = v[1]*s[2] - v[2]*s[1], a1 = v[2]*s[0] - v[0]*s[2], a2 = v[0]*s[1] - v[1]*s[0];
    const T b0 = v[1]*a2 - v[2]*a1,     b1 = v[2]*a0 - v[0]*a2,     b2 = v[0]*a1 - v[1]*a0;
    y[0] = s[0] + T(2) * d * (a0 + b0);
    y[1] = s[1] + T(2) * d * (a1 + b1);
    y[2] = s[2] + T(2) * d * (a2 + b2);
}

// Analytic VJP of y = Rot3Fwd(v, s): accumulates into gv[3] and gs[3]
static inline void Rot3BwdAdd(const float v[3], const float s[3], const float gy[3],
                              float gv[3], float gs[3]) {
    const float v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    const float d  = 1.0f / (1.0f + v2);
    const float a0 = v[1]*s[2] - v[2]*s[1], a1 = v[2]*s[0] - v[0]*s[2], a2 = v[0]*s[1] - v[1]*s[0];
    const float b0 = v[1]*a2 - v[2]*a1,     b1 = v[2]*a0 - v[0]*a2,     b2 = v[0]*a1 - v[1]*a0;
    const float c0 = a0 + b0, c1 = a1 + b1, c2 = a2 + b2;
    // gy dot (a + b) -> gradient through d = 1/(1+v2)
    const float gd = 2.0f * (gy[0]*c0 + gy[1]*c1 + gy[2]*c2);
    const float dv = -2.0f * gd * d * d;
    gv[0] += dv * v[0]; gv[1] += dv * v[1]; gv[2] += dv * v[2];
    // gc = 2*d * gy is gradient w.r.t. both a and b
    const float gc0 = 2.0f * d * gy[0], gc1 = 2.0f * d * gy[1], gc2 = 2.0f * d * gy[2];
    // b = v x a => gv += a x gc, ga = gc + (gc x v)
    gv[0] += a1*gc2 - a2*gc1; gv[1] += a2*gc0 - a0*gc2; gv[2] += a0*gc1 - a1*gc0;
    const float ga0 = gc0 + (gc1*v[2] - gc2*v[1]);
    const float ga1 = gc1 + (gc2*v[0] - gc0*v[2]);
    const float ga2 = gc2 + (gc0*v[1] - gc1*v[0]);
    // a = v x s => gv += s x ga, gs += gy + (ga x v)
    gv[0] += s[1]*ga2 - s[2]*ga1; gv[1] += s[2]*ga0 - s[0]*ga2; gv[2] += s[0]*ga1 - s[1]*ga0;
    gs[0] += gy[0] + (ga1*v[2] - ga2*v[1]);
    gs[1] += gy[1] + (ga2*v[0] - ga0*v[2]);
    gs[2] += gy[2] + (ga0*v[1] - ga1*v[0]);
}

template <typename T>
static inline void S2LlgFwd(const T s_in[3], const T B[3], T c_om, T gam, T s_out[3]) {
    constexpr T inv_u2 = T(1) / (T(kUMaxS2) * T(kUMaxS2));
    const T b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const T alpha = c_om / std::sqrt(T(1) + c_om * c_om * b2 * inv_u2);
    const T r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    T sr[3];
    Rot3Fwd(r, s_in, sr);
    const T sig = T(0.5) * gam / std::sqrt(T(1) + b2);
    const T p[3] = {sig * B[0], sig * B[1], sig * B[2]};
    const T p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const T p0 = T(1) + T(0.25) * p2;
    const T ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
    const T c1 = p0 * p0 - p2;
    const T c2 = T(2) * (ps + p0);
    const T inv_den = T(1) / ((p0 * p0 + p2) + T(2) * p0 * ps);
    s_out[0] = (c1 * sr[0] + c2 * p[0]) * inv_den;
    s_out[1] = (c1 * sr[1] + c2 * p[1]) * inv_den;
    s_out[2] = (c1 * sr[2] + c2 * p[2]) * inv_den;
}

// Zero-checkpoint register-recompute analytic VJP for S2LlgFwd
// Accumulates into gs_in[3], gB[3], gc_om, ggam
static inline void S2LlgBwdAdd(const float s_in[3], const float B[3], float c_om, float gam,
                               const float gout[3], float gs_in[3], float gB[3],
                               float& gc_om, float& ggam) {
    constexpr float inv_u2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t  = 1.0f / std::sqrt(1.0f + c_om * c_om * b2 * inv_u2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    Rot3Fwd(r, s_in, sr);

    const float ib = 1.0f / std::sqrt(1.0f + b2);
    const float sig = 0.5f * gam * ib;
    const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
    const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
    const float c1 = p0 * p0 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float den = (p0 * p0 + p2) + 2.0f * p0 * ps;
    const float inv_den = 1.0f / den;
    const float so[3] = {
        (c1 * sr[0] + c2 * p[0]) * inv_den,
        (c1 * sr[1] + c2 * p[1]) * inv_den,
        (c1 * sr[2] + c2 * p[2]) * inv_den
    };

    // VJP of Step B: so = num / den
    const float gdot_so = gout[0]*so[0] + gout[1]*so[1] + gout[2]*so[2];
    const float gden = -gdot_so * inv_den;
    const float gn[3] = {gout[0]*inv_den, gout[1]*inv_den, gout[2]*inv_den};

    const float gc1 = gn[0]*sr[0] + gn[1]*sr[1] + gn[2]*sr[2];
    const float gc2 = gn[0]*p[0]  + gn[1]*p[1]  + gn[2]*p[2];
    const float gps = 2.0f * gc2 + 2.0f * p0 * gden;
    const float gp0 = 2.0f * p0 * gc1 + 2.0f * gc2 + (2.0f * p0 + 2.0f * ps) * gden;
    const float gp2 = -gc1 + gden + 0.25f * gp0;

    float gsr[3] = {c1 * gn[0] + gps * p[0], c1 * gn[1] + gps * p[1], c1 * gn[2] + gps * p[2]};
    const float gp[3] = {
        c2 * gn[0] + gps * sr[0] + 2.0f * gp2 * p[0],
        c2 * gn[1] + gps * sr[1] + 2.0f * gp2 * p[1],
        c2 * gn[2] + gps * sr[2] + 2.0f * gp2 * p[2]
    };

    // p = sig * B, sig = 0.5 * gam * (1 + b2)^{-1/2}
    const float gp_dot_B = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
    ggam += 0.5f * ib * gp_dot_B;
    const float dsig_db2 = -0.5f * sig * ib * ib; // d(sig)/d(b2) * 2 later => *2*B
    const float gB_p_scale = 2.0f * dsig_db2 * gp_dot_B;
    gB[0] += sig * gp[0] + gB_p_scale * B[0];
    gB[1] += sig * gp[1] + gB_p_scale * B[1];
    gB[2] += sig * gp[2] + gB_p_scale * B[2];

    // VJP of Step A: sr = Rot3Fwd(r, s_in), r = alpha * B
    float gr[3] = {0.0f, 0.0f, 0.0f};
    Rot3BwdAdd(r, s_in, gsr, gr, gs_in);
    const float gr_dot_B = gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
    // d(alpha)/d(c_om) = t^3, d(alpha)/d(B) = -alpha^3 * inv_u2 * B
    gc_om += (t * t * t) * gr_dot_B;
    const float dalpha_B = -(alpha * alpha * alpha) * inv_u2 * gr_dot_B;
    gB[0] += alpha * gr[0] + dalpha_B * B[0];
    gB[1] += alpha * gr[1] + dalpha_B * B[1];
    gB[2] += alpha * gr[2] + dalpha_B * B[2];
}

template <typename T>
static inline void BuildMqk(const T abw[5], const T ang[2], T M[9]) {
    const T a = abw[0], b = abw[1], wx = abw[2], wy = abw[3], wz = abw[4];
    const T st = std::sin(ang[0]), ct = std::cos(ang[0]);
    const T sp = std::sin(ang[1]), cp = std::cos(ang[1]);
    const T nx = st * cp, ny = st * sp, nz = ct;
    M[0] = a + b*nx*nx;      M[1] = b*nx*ny - wz; M[2] = b*nx*nz + wy;
    M[3] = b*ny*nx + wz;     M[4] = a + b*ny*ny;  M[5] = b*ny*nz - wx;
    M[6] = b*nz*nx - wy;     M[7] = b*nz*ny + wx; M[8] = a + b*nz*nz;
}

static inline void MqkBwdAdd(const float abw[5], const float ang[2], const float gM[9],
                             float gabw[5], float gang[2]) {
    const float b = abw[1];
    const float st = std::sin(ang[0]), ct = std::cos(ang[0]);
    const float sp = std::sin(ang[1]), cp = std::cos(ang[1]);
    const float nx = st * cp, ny = st * sp, nz = ct;
    gabw[0] += gM[0] + gM[4] + gM[8];
    gabw[1] += gM[0]*nx*nx + (gM[1]+gM[3])*nx*ny + (gM[2]+gM[6])*nx*nz
             + gM[4]*ny*ny + (gM[5]+gM[7])*ny*nz + gM[8]*nz*nz;
    gabw[2] += gM[7] - gM[5];
    gabw[3] += gM[2] - gM[6];
    gabw[4] += gM[3] - gM[1];
    const float gnx = b * (2.0f*gM[0]*nx + (gM[1]+gM[3])*ny + (gM[2]+gM[6])*nz);
    const float gny = b * ((gM[1]+gM[3])*nx + 2.0f*gM[4]*ny + (gM[5]+gM[7])*nz);
    const float gnz = b * ((gM[2]+gM[6])*nx + (gM[5]+gM[7])*ny + 2.0f*gM[8]*nz);
    gang[0] += gnx*(ct*cp) + gny*(ct*sp) + gnz*(-st);
    gang[1] += gnx*(-st*sp) + gny*(st*cp);
}

static inline void CayleyRot3x3(const float v[3], float R[9]) {
    const float d = 2.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    const float vx = v[0], vy = v[1], vz = v[2];
    R[0] = 1.0f - d*(vy*vy + vz*vz); R[1] = d*(vx*vy - vz);         R[2] = d*(vx*vz + vy);
    R[3] = d*(vx*vy + vz);           R[4] = 1.0f - d*(vx*vx + vz*vz); R[5] = d*(vy*vz - vx);
    R[6] = d*(vx*vz - vy);           R[7] = d*(vy*vz + vx);         R[8] = 1.0f - d*(vx*vx + vy*vy);
}

// Forward-mode dual number over 6 probability inputs for exact d(Janowski)/d(p6)
struct Dual6 {
    double v = 0.0;
    double d[6]{};
    Dual6() = default;
    explicit Dual6(double x) : v(x) {}
    Dual6 operator+(const Dual6& o) const {
        Dual6 r(v + o.v); for (int i = 0; i < 6; ++i) r.d[i] = d[i] + o.d[i]; return r;
    }
    Dual6 operator-(const Dual6& o) const {
        Dual6 r(v - o.v); for (int i = 0; i < 6; ++i) r.d[i] = d[i] - o.d[i]; return r;
    }
    Dual6 operator*(const Dual6& o) const {
        Dual6 r(v * o.v); for (int i = 0; i < 6; ++i) r.d[i] = d[i] * o.v + v * o.d[i]; return r;
    }
    Dual6 operator/(const Dual6& o) const {
        const double inv = 1.0 / o.v;
        Dual6 r(v * inv);
        for (int i = 0; i < 6; ++i) r.d[i] = (d[i] * o.v - v * o.d[i]) * (inv * inv);
        return r;
    }
};

template <typename T> static inline T jan_max(const T& a, const T& b) { return (a >= b) ? a : b; }
template <typename T> static inline T jan_min(const T& a, const T& b) { return (a <= b) ? a : b; }
template <typename T> static inline T jan_clamp(const T& x, const T& lo, const T& hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
template <typename T> static inline T jan_where_ge(const T& a, const T& b, const T& t_val, const T& f_val) {
    return (a >= b) ? t_val : f_val;
}
template <typename T> static inline T jan_where_le(const T& a, const T& b, const T& t_val, const T& f_val) {
    return (a <= b) ? t_val : f_val;
}
template <> inline Dual6 jan_max<Dual6>(const Dual6& a, const Dual6& b) { return (a.v >= b.v) ? a : b; }
template <> inline Dual6 jan_min<Dual6>(const Dual6& a, const Dual6& b) { return (a.v <= b.v) ? a : b; }
template <> inline Dual6 jan_clamp<Dual6>(const Dual6& x, const Dual6& lo, const Dual6& hi) {
    return (x.v < lo.v) ? lo : ((x.v > hi.v) ? hi : x);
}
template <> inline Dual6 jan_where_ge<Dual6>(const Dual6& a, const Dual6& b, const Dual6& t_val, const Dual6& f_val) {
    return (a.v >= b.v) ? t_val : f_val;
}
template <> inline Dual6 jan_where_le<Dual6>(const Dual6& a, const Dual6& b, const Dual6& t_val, const Dual6& f_val) {
    return (a.v <= b.v) ? t_val : f_val;
}

// Zero-parameter closed-form Janowski 4-state post-move baseline (x = 0.68)
template <typename T>
static inline void JanowskiPostMoveFromP6(const T p6[6], T J4[4]) {
    const T zero(0.0), one(1.0), two(2.0), half(0.5), neg1(-1.0);
    const T eps(1e-6), tiny(1e-4), x(0.68), mx(0.32);

    T pw = jan_clamp(p6[0] + p6[1] + p6[2], eps, one - eps);
    T pl = one - pw;
    T gw = p6[0] + p6[1];
    T bw = p6[0];
    T gl = p6[4] + p6[5];
    T bl = p6[5];

    // Opponent-on-roll POV
    T ow = pl;
    T W  = one + (gl + bl) / pl;
    T L  = one + (gw + bw) / pw;
    T eq_cl_opp  = (two * ow - one) + (gl - gw) + (bl - bw);
    T eq_jac_opp =  two * ow - one;

    T a  = (L - half) / (L + one);
    T b  = (W - half) / (W + one);
    T CP = (one - b) / jan_max(tiny, one - a * b);
    T TP = a * CP;
    T span = jan_max(tiny, CP - TP);

    T lin_c = neg1 + two * (ow - TP) / span;
    T live0 = jan_where_ge(ow, CP, jan_max(one, eq_cl_opp),
              jan_where_le(ow, TP, jan_min(neg1, eq_cl_opp), lin_c));
    T nd_c0 = mx * eq_cl_opp + x * live0;

    T live1 = jan_where_ge(ow, CP, one,
              jan_where_le(ow, TP, neg1, lin_c));
    T nd_c1 = mx * eq_jac_opp + x * live1;

    T live2 = jan_where_le(ow, TP, jan_min(neg1, eq_cl_opp),
                           W - ((one - ow) / jan_max(tiny, one - TP)) * (one + W));
    T nd_c2 = mx * eq_cl_opp + x * live2;

    T live3 = jan_where_ge(ow, CP, jan_max(one, eq_cl_opp),
                           (zero - L) + (ow / jan_max(tiny, CP)) * (one + L));
    T nd_c3 = mx * eq_cl_opp + x * live3;

    T dt_cap = jan_min(two * nd_c2, one);
    J4[0] = zero - jan_max(nd_c0, dt_cap);
    J4[1] = zero - jan_max(nd_c1, dt_cap);
    J4[2] = zero - nd_c2;
    J4[3] = zero - jan_max(nd_c3, dt_cap);
}

// Compute 6-class masked softmax and exact 5-prob + 4-cubeful outputs (v12 Janowski-residual)
template <typename T>
static inline void ComputeReadoutOutputs(const T logits6[6], const uint8_t mask[6],
                                         const T craw[4], T p6[6], T probs5[5], T cf4[4], T& eq_cl) {
    T mx = T(-1e30);
    for (int c = 0; c < 6; ++c) if (mask[c] && logits6[c] > mx) mx = logits6[c];
    T sum = T(0);
    for (int c = 0; c < 6; ++c) {
        p6[c] = mask[c] ? std::exp(logits6[c] - mx) : T(0);
        sum += p6[c];
    }
    const T inv_s = T(1) / std::max(T(1e-30), sum);
    for (int c = 0; c < 6; ++c) p6[c] *= inv_s;

    probs5[0] = p6[0] + p6[1] + p6[2]; // P(win)
    probs5[1] = p6[0] + p6[1];         // P(gw)
    probs5[2] = p6[0];                 // P(bw)
    probs5[3] = p6[4] + p6[5];         // P(gl)
    probs5[4] = p6[5];                 // P(bl)
    eq_cl = (T(2)*probs5[0] - T(1)) + (probs5[1] - probs5[3]) + (probs5[2] - probs5[4]);

    // v12: Zero-parameter closed-form Janowski baseline + bounded volatility vig residual
    T J4[4];
    JanowskiPostMoveFromP6<T>(p6, J4);
    for (int c = 0; c < 4; ++c) {
        cf4[c] = J4[c] + T(0.75) * std::tanh(craw[c]);
    }
}

} // namespace math_detail

// -----------------------------------------------------------------------------
// Training Sample & Loss Specification
// -----------------------------------------------------------------------------
struct BgTrainSample {
    Board board{};
    float probs[5]{};    // ground-truth [P(win), P(gw), P(bw), P(gl), P(bl)]
    float cf[4]{};       // direct cubeful targets [cent_nj, cent_j, my_own, opp_own]
    uint8_t has_cf = 0;  // 1 if cf targets are populated (e.g. from Open Sage teacher)
    float weight = 1.0f;
};

// Convert 5-tuple probabilities to 6 mutually exclusive classes [wbg, wgam, ws, ls, lgam, lbg]
static inline void Probs5To6(const float p5[5], const uint8_t mask[6], float p6[6]) {
    const float pw  = std::clamp(p5[0], 0.0f, 1.0f);
    const float pgw = mask[1] ? std::clamp(p5[1], 0.0f, pw) : 0.0f;
    const float pbw = mask[0] ? std::clamp(p5[2], 0.0f, pgw) : 0.0f;
    const float pl  = 1.0f - pw;
    const float pgl = mask[4] ? std::clamp(p5[3], 0.0f, pl) : 0.0f;
    const float pbl = mask[5] ? std::clamp(p5[4], 0.0f, pgl) : 0.0f;
    p6[0] = pbw;
    p6[1] = std::max(0.0f, pgw - pbw);
    p6[2] = std::max(0.0f, pw  - pgw);
    p6[3] = std::max(0.0f, pl  - pgl);
    p6[4] = std::max(0.0f, pgl - pbl);
    p6[5] = pbl;
    float s = p6[0] + p6[1] + p6[2] + p6[3] + p6[4] + p6[5];
    if (s > 1e-8f) {
        const float inv = 1.0f / s;
        for (int c = 0; c < 6; ++c) p6[c] *= inv;
    }
}

// Exact 176-dim CirnoScreenV2 board feature encoder (matches Python encode_screen_v2 bit-for-bit!)
inline void EncodeScreenV2(const Board& b, float x[kScrIn]) {
    std::memset(x, 0, sizeof(float) * kScrIn);
    uint32_t my_occ = 0u, op_occ = 0u, my_blot = 0u, op_blot = 0u, my_made = 0u, op_made = 0u;
    int my_on = int(b[25]), op_on = int(b[0]);
    int my_pips = int(b[25]) * 25, op_pips = int(b[0]) * 25;
    int my_max = (b[25] > 0) ? 25 : 0;
    int op_min = (b[0] > 0) ? 0 : 25;
    int my_pr = 0, op_pr = 0, c_mp = 0, c_op = 0;
    for (int p = 1; p <= 24; ++p) {
        const int v = int(b[p]);
        const int base = (p - 1) * 6;
        if (v > 0) {
            my_occ |= (1u << p);
            my_on += v;
            my_pips += v * p;
            if (p > my_max) my_max = p;
            if (v == 1) { x[base + 0] = 1.0f; my_blot |= (1u << p); c_mp = 0; }
            else {
                my_made |= (1u << p);
                if (++c_mp > my_pr) my_pr = c_mp;
                if (v == 2) x[base + 1] = 1.0f;
                else x[base + 2] = 0.75f + 0.25f * float(std::min(v - 2, 4));
            }
            c_op = 0;
        } else if (v < 0) {
            const int av = -v;
            op_occ |= (1u << p);
            op_on += av;
            op_pips += av * (25 - p);
            if (p < op_min) op_min = p;
            if (av == 1) { x[base + 3] = 1.0f; op_blot |= (1u << p); c_op = 0; }
            else {
                op_made |= (1u << p);
                if (++c_op > op_pr) op_pr = c_op;
                if (av == 2) x[base + 4] = 1.0f;
                else x[base + 5] = 0.75f + 0.25f * float(std::min(av - 2, 4));
            }
            c_mp = 0;
        } else {
            c_mp = 0; c_op = 0;
        }
    }
    const int my_bar = int(b[25]), op_bar = int(b[0]);
    const int my_off = 15 - my_on, op_off = 15 - op_on;
    if (my_bar >= 1) x[144] = 1.0f;
    if (my_bar >= 2) x[145] = 1.0f;
    if (my_bar > 2)  x[146] = float(std::min(my_bar - 2, 4)) * 0.25f;
    if (op_bar >= 1) x[147] = 1.0f;
    if (op_bar >= 2) x[148] = 1.0f;
    if (op_bar > 2)  x[149] = float(std::min(op_bar - 2, 4)) * 0.25f;
    static constexpr int kOffTh[6] = {1, 3, 6, 9, 12, 14};
    for (int k = 0; k < 6; ++k) {
        if (my_off >= kOffTh[k]) x[150 + k] = 1.0f;
        if (op_off >= kOffTh[k]) x[156 + k] = 1.0f;
    }
    float my_dshots = 0.0f, op_dshots = 0.0f;
    int my_home_hits = 0;
    for (int d = 1; d <= 6; ++d) {
        const uint32_t hm = my_blot & ((op_occ << d) & 0x01FFFFFEu);
        if (hm) my_dshots += 1.0f;
        if (op_bar > 0 && ((my_blot >> d) & 1u)) my_dshots += 1.5f;
        my_home_hits += __builtin_popcount(hm & 0x00001FFEu);
        const uint32_t ho = op_blot & ((my_occ >> d) & 0x01FFFFFEu);
        if (ho) op_dshots += 1.0f;
        if (my_bar > 0 && ((op_blot >> (25 - d)) & 1u)) op_dshots += 1.5f;
    }
    const uint32_t above_mask = (op_min >= 24) ? 0u : (0x01FFFFFEu & ~((1u << (op_min + 1)) - 1u));
    x[162] = (my_max < op_min) ? 1.0f : 0.0f;
    x[163] = std::clamp(float(op_pips - my_pips) / 80.0f, -2.0f, 2.0f);
    x[164] = float(my_pips) / 200.0f;
    x[165] = float(op_pips) / 200.0f;
    x[166] = float(__builtin_popcount(my_blot)) / 6.0f;
    x[167] = float(__builtin_popcount(op_blot)) / 6.0f;
    x[168] = float(__builtin_popcount(my_made & 0x0000007Eu)) / 6.0f;
    x[169] = float(__builtin_popcount(op_made & 0x01F80000u)) / 6.0f;
    x[170] = std::min(my_dshots, 6.0f) / 6.0f;
    x[171] = std::min(op_dshots, 6.0f) / 6.0f;
    x[172] = float(my_pr) / 6.0f;
    x[173] = float(op_pr) / 6.0f;
    x[174] = float(__builtin_popcount(my_blot & above_mask)) / 5.0f;
    x[175] = std::min(float(my_home_hits), 4.0f) / 4.0f;
}

// -----------------------------------------------------------------------------
// Exact FP64 Reference Oracle (with Q1.15 / INT8 Quantization & 128-Loop Unitarity Gate)
// -----------------------------------------------------------------------------
struct Fp64EvalOut {
    double probs5[5]{};
    double p6[6]{};
    double cf4[4]{};
    double eq_cl = 0.0;
    double loss = 0.0;
    double max_norm_err = 0.0;
};

inline Fp64EvalOut ForwardLossFp64(const CirnoSpec& sp, const std::vector<float>& P_in,
                                   const BgTrainSample& smp,
                                   double lam_eq = 2.0, double lam_cf = 1.0,
                                   bool q15_mode = false,
                                   int k1_ov = -1, int k2_ov = -1, int km_ov = -1) {
    InitBgGeoTables();
    const auto& G = GeoTables();
    const int H = sp.H, D = sp.D;
    const int K1 = (k1_ov >= 0) ? k1_ov : sp.K1;
    const int K2 = (k2_ov >= 0) ? k2_ov : sp.K2;
    const int Km = (km_ov >= 0) ? km_ov : sp.Km;

    std::vector<double> P(size_t(sp.total_params));
    for (int i = 0; i < sp.total_params; ++i) P[size_t(i)] = double(P_in[size_t(i)]);

    auto q15 = [&](double x) -> double {
        if (!q15_mode) return x;
        long long qi = std::llround(x * 32768.0);
        if (qi < -32768) qi = -32768;
        if (qi > 32767)  qi = 32767;
        return double(qi) / 32768.0;
    };
    double max_norm_err = 0.0;
    auto qnorm3 = [&](double s[3]) {
        if (q15_mode) {
            for (int q = 0; q < 3; ++q) s[q] = q15(s[q]);
            double n2 = s[0]*s[0] + s[1]*s[1] + s[2]*s[2];
            double ns = 0.5 * (3.0 - n2); // division-free 1-step NR rsqrt!
            for (int q = 0; q < 3; ++q) s[q] = q15(s[q] * ns);
        }
        double nrm = std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
        max_norm_err = std::max(max_norm_err, std::fabs(nrm - 1.0));
    };

    if (q15_mode) {
        // Per-span power-of-2 block-floating-point Q1.15 weight quantization
        for (const auto& s : sp.spans) {
            double amax = 1e-6;
            for (int i = 0; i < s.len; ++i) amax = std::max(amax, std::fabs(P[size_t(s.off + i)]));
            int sh = 0;
            while (amax > 0.9999 * std::ldexp(1.0, sh)) ++sh;
            const double sc = std::ldexp(1.0, 15 - sh);
            const double isc = 1.0 / sc;
            for (int i = 0; i < s.len; ++i) {
                long long qi = std::llround(P[size_t(s.off + i)] * sc);
                qi = std::clamp(qi, -32768LL, 32767LL);
                P[size_t(s.off + i)] = double(qi) * isc;
            }
        }
    }

    Layer0BgOut l0;
    RunLayer0Bg(smp.board, l0);
    double df[kNodes * kHopfFeats], phi[kPhaseDim];
    for (int i = 0; i < kNodes * kHopfFeats; ++i) df[i] = q15(double(l0.df[i]));
    for (int i = 0; i < kPhaseDim; ++i) phi[i] = q15(double(l0.phi[i]));

    // 1. S^2 Spinor Embedding
    std::vector<double> S0(kNodes * D), Scur(kNodes * D), Smid(kNodes * D);
    for (int i = 0; i < kNodes; ++i) {
        for (int h = 0; h < H; ++h) {
            double e[3];
            for (int q = 0; q < 3; ++q) {
                const int d = 3 * h + q;
                double acc = P[size_t(sp.off_pos_emb + i * D + d)];
                for (int f = 0; f < kHopfFeats; ++f) {
                    const double fv = df[i * kHopfFeats + f];
                    if (fv != 0.0) acc += P[size_t(sp.off_hopf_w + f * D + d)] * fv;
                }
                e[q] = acc;
            }
            const double inv = 1.0 / std::sqrt(e[0]*e[0] + e[1]*e[1] + e[2]*e[2] + 1e-24);
            for (int q = 0; q < 3; ++q) S0[i * D + 3 * h + q] = e[q] * inv;
            qnorm3(&S0[i * D + 3 * h]);
        }
    }
    Scur = S0;

    auto run_micro_tick = [&](int st) {
        const auto& b = sp.blk[st];
        // Precompute E_full[h][26*26]
        for (int h = 0; h < H; ++h) {
            double M[9];
            math_detail::BuildMqk(&P[size_t(b.mqk_abw + h * 5)], &P[size_t(b.mqk_ang + h * 2)], M);
            const double beta = 0.1 + 9.9 * math_detail::Sig(P[size_t(b.beta + h)]);
            const double c_om = 0.5 * math_detail::Sp(P[size_t(b.omega_a + h)]);
            const double gam  = 0.8 * math_detail::Sig(P[size_t(b.gamma_a + h)]);
            const double vs   = P[size_t(b.v_scale + h)];
            const double* rV  = &P[size_t(b.r_V + h * 3)];
            const double* ue  = &P[size_t(b.U_e + h * kAnaOps)];
            const double* upq = &P[size_t(b.U_pq + h * kNodes)];
            const double* upk = &P[size_t(b.U_pk + h * kNodes)];
            const double* wg  = &P[size_t(b.w_gauge + h * kGaugeLinks)];

            for (int i = 0; i < kNodes; ++i) {
                const double* si = &Scur[i * D + 3 * h];
                const double qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                double z[kNodes], mx = -1e30;
                const uint64_t gm = l0.gmask[i];
                for (int j = 0; j < kNodes; ++j) {
                    const double* sj = &Scur[j * D + 3 * h];
                    double val = beta * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) + upq[i] * upk[j];
                    for (int r = 0; r < kAnaOps; ++r) val += ue[r] * G.ana26_f64[r][i * kNodes + j];
                    const int gc = int((gm >> (2 * j)) & 3ULL);
                    if (gc > 0) val += wg[gc - 1];
                    z[j] = val;
                    if (val > mx) mx = val;
                }
                double sm = 0.0, u[3]{};
                for (int j = 0; j < kNodes; ++j) {
                    const double w = std::exp(z[j] - mx);
                    sm += w;
                    const double* sj = &Scur[j * D + 3 * h];
                    u[0] += w * sj[0]; u[1] += w * sj[1]; u[2] += w * sj[2];
                }
                const double inv_sm = 1.0 / sm;
                u[0] *= inv_sm; u[1] *= inv_sm; u[2] *= inv_sm;
                double ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                const double B[3] = {vs * ru[0], vs * ru[1], vs * ru[2]};
                math_detail::S2LlgFwd(si, B, c_om, gam, &Smid[i * D + 3 * h]);
                qnorm3(&Smid[i * D + 3 * h]);
            }
        }
        // Axial Reaction MLP (2D -> R_ax -> d_hid -> R_ax -> D) + Mix LLG
        std::vector<double> ax(sp.R_ax), hid(sp.d_hid), dn(sp.R_ax);
        for (int i = 0; i < kNodes; ++i) {
            for (int r = 0; r < sp.R_ax; ++r) {
                double acc = 0.0;
                const double* pm = &P[size_t(b.P_in + r * (2 * D))];
                const double* p0 = pm + D;
                for (int d = 0; d < D; ++d) acc += pm[d] * Smid[i * D + d] + p0[d] * S0[i * D + d];
                ax[r] = acc;
            }
            for (int k = 0; k < sp.d_hid; ++k) {
                double acc = P[size_t(b.b_up + k)];
                for (int r = 0; r < sp.R_ax; ++r) acc += P[size_t(b.W_up + k * sp.R_ax + r)] * ax[r];
                hid[k] = math_detail::SiLU(acc);
            }
            for (int r = 0; r < sp.R_ax; ++r) {
                double acc = ax[r] + P[size_t(b.b_dn + r)];
                for (int k = 0; k < sp.d_hid; ++k) acc += P[size_t(b.W_dn + r * sp.d_hid + k)] * hid[k];
                dn[r] = acc;
            }
            for (int h = 0; h < H; ++h) {
                double B[3];
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    double acc = P[size_t(b.b_out + d)];
                    for (int r = 0; r < sp.R_ax; ++r) acc += P[size_t(b.Q_out + d * sp.R_ax + r)] * dn[r];
                    B[q] = acc;
                }
                const double c_om = 0.5 * math_detail::Sp(P[size_t(b.omega_m + h)]);
                const double gam  = 0.8 * math_detail::Sig(P[size_t(b.gamma_m + h)]);
                math_detail::S2LlgFwd(&Smid[i * D + 3 * h], B, c_om, gam, &Scur[i * D + 3 * h]);
                qnorm3(&Scur[i * D + 3 * h]);
            }
        }
    };

    for (int k = 0; k < K1; ++k) run_micro_tick(0);

    // 2. 2-Level Kadanoff Multigrid V-Cycle (26 -> 8 -> 26)
    if (K1 > 0 && K2 > 0) {
        std::vector<double> M_vc(kVcNodes * D, 0.0);
        for (int r = 0; r < kNumRegs; ++r) {
            const double inv_l = 1.0 / double(G.reg_len[r]);
            for (int t = 0; t < G.reg_len[r]; ++t) {
                const int sq = G.reg_sq[r][t];
                const int sl = G.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const double* rv = (sl < kVcUntied)
                        ? &P[size_t(sp.off_vrot_vc + (sl * H + h) * 3)]
                        : &P[size_t(sp.off_vrot + (sl * H + h) * 3)];
                    double rot[3];
                    math_detail::Rot3Fwd(rv, &Scur[sq * D + 3 * h], rot);
                    for (int q = 0; q < 3; ++q) M_vc[r * D + 3 * h + q] += inv_l * rot[q];
                }
            }
        }
        // R6: blot pool (mean over points 1..24 with a blot)
        int n_blots = 0;
        for (int i = 1; i <= 24; ++i) {
            if (smp.board[i] == 1 || smp.board[i] == -1) {
                ++n_blots;
                for (int d = 0; d < D; ++d) M_vc[6 * D + d] += Scur[i * D + d];
            }
        }
        if (n_blots > 0) {
            const double inv_b = 1.0 / double(n_blots);
            for (int d = 0; d < D; ++d) M_vc[6 * D + d] *= inv_b;
        }
        // R7: global magnetization
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) M_vc[7 * D + d] += Scur[i * D + d] / double(kNodes);

        std::vector<double> Snext(kNodes * D);
        for (int i = 0; i < kNodes; ++i) {
            for (int h = 0; h < H; ++h) {
                double B[3]{};
                for (int c = 0; c < kVcChans; ++c) {
                    const double wc = P[size_t(sp.off_wvc + h * kVcChans + c)];
                    const int i0 = G.vc_idx[i][c][0], i1 = G.vc_idx[i][c][1];
                    const double w0 = double(G.vc_wt[i][c][0]), w1 = double(G.vc_wt[i][c][1]);
                    for (int q = 0; q < 3; ++q) {
                        B[q] += wc * (w0 * M_vc[i0 * D + 3 * h + q] + w1 * M_vc[i1 * D + 3 * h + q]);
                    }
                }
                const double c_om = 0.5 * math_detail::Sp(P[size_t(sp.off_om_vc + h)]);
                const double gam  = 0.8 * math_detail::Sig(P[size_t(sp.off_gam_vc + h)]);
                math_detail::S2LlgFwd(&Scur[i * D + 3 * h], B, c_om, gam, &Snext[i * D + 3 * h]);
                qnorm3(&Snext[i * D + 3 * h]);
            }
        }
        Scur = std::move(Snext);
    }

    for (int k = 0; k < K2; ++k) run_micro_tick(1);

    // 3. Final Kadanoff Restriction (26 -> 6 regions) + M_glb + Pre-Macro Coherence Norms
    std::vector<double> M_raw(kNumRegs * D, 0.0), M_glb(D, 0.0);
    for (int i = 0; i < kNodes; ++i)
        for (int d = 0; d < D; ++d) M_glb[d] += Scur[i * D + d] / double(kNodes);
    for (int r = 0; r < kNumRegs; ++r) {
        const double inv_l = 1.0 / double(G.reg_len[r]);
        for (int t = 0; t < G.reg_len[r]; ++t) {
            const int sq = G.reg_sq[r][t];
            const int sl = G.reg_slot[r][t];
            for (int h = 0; h < H; ++h) {
                const double* rv = &P[size_t(sp.off_vrot + (sl * H + h) * 3)];
                double rot[3];
                math_detail::Rot3Fwd(rv, &Scur[sq * D + 3 * h], rot);
                for (int q = 0; q < 3; ++q) M_raw[r * D + 3 * h + q] += inv_l * rot[q];
            }
        }
    }
    if (q15_mode) {
        for (double& v : M_glb) v = q15(v);
        for (double& v : M_raw) v = q15(v);
    }

    // Pre-macro spin coherence norms (mnorm_grp head groups x 4 board quadrants R0..R3)
    std::vector<double> M_norm(size_t(sp.mnorm_dim), 0.0);
    const int gsize = H / sp.mnorm_grp;
    for (int g = 0; g < sp.mnorm_grp; ++g) {
        for (int r = 0; r < 4; ++r) {
            double acc = 0.0;
            for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                const double* m = &M_raw[r * D + 3 * h];
                acc += std::sqrt(m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + 1e-8);
            }
            M_norm[size_t(g * 4 + r)] = q15(acc / double(gsize));
        }
    }

    // 4. 6-Region Front Macro-Spinor PDE (Km ticks)
    std::vector<double> M0(kNumRegs * D), Mcur(kNumRegs * D), Mmid(kNumRegs * D);
    for (int r = 0; r < kNumRegs; ++r) {
        for (int h = 0; h < H; ++h) {
            double x[3];
            for (int q = 0; q < 3; ++q) x[q] = M_raw[r * D + 3 * h + q] + P[size_t(sp.off_m_tbias + r * D + 3 * h + q)];
            const double inv = 1.0 / std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + 1e-24);
            for (int q = 0; q < 3; ++q) M0[r * D + 3 * h + q] = x[q] * inv;
            qnorm3(&M0[r * D + 3 * h]);
        }
    }
    Mcur = M0;

    // Precompute factorized E_macro[h][36] and ax_phi_m[R_ax_m]
    std::vector<double> Emac(size_t(H * kNumRegs * kNumRegs));
    for (int h = 0; h < H; ++h) {
        for (int p = 0; p < kNumRegs * kNumRegs; ++p) {
            double v = P[size_t(sp.off_m_ebias + p)];
            for (int rk = 0; rk < sp.emacro_rank; ++rk) {
                v += P[size_t(sp.off_m_eU + h * sp.emacro_rank + rk)] * P[size_t(sp.off_m_eV + rk * 36 + p)];
            }
            Emac[size_t(h * 36 + p)] = v;
        }
    }
    std::vector<double> ax_phi(size_t(sp.R_ax_m), 0.0);
    for (int r = 0; r < sp.R_ax_m; ++r) {
        for (int p = 0; p < kPhaseDim; ++p) ax_phi[size_t(r)] += P[size_t(sp.off_m_pphi + r * kPhaseDim + p)] * phi[p];
    }

    for (int km = 0; km < Km; ++km) {
        for (int h = 0; h < H; ++h) {
            double M[9];
            math_detail::BuildMqk(&P[size_t(sp.off_m_mqk_abw + h * 5)], &P[size_t(sp.off_m_mqk_ang + h * 2)], M);
            const double beta = 0.1 + 9.9 * math_detail::Sig(P[size_t(sp.off_m_beta + h)]);
            const double c_om = 0.5 * math_detail::Sp(P[size_t(sp.off_m_oma + h)]);
            const double gam  = 0.8 * math_detail::Sig(P[size_t(sp.off_m_gama + h)]);
            const double vs   = P[size_t(sp.off_m_vscale + h)];
            const double* rV  = &P[size_t(sp.off_m_rV + h * 3)];
            for (int i = 0; i < kNumRegs; ++i) {
                const double* si = &Mcur[i * D + 3 * h];
                const double qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                double z[kNumRegs], mx = -1e30;
                for (int j = 0; j < kNumRegs; ++j) {
                    const double* sj = &Mcur[j * D + 3 * h];
                    z[j] = beta * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) + Emac[size_t(h * 36 + i * kNumRegs + j)];
                    if (z[j] > mx) mx = z[j];
                }
                double sm = 0.0, u[3]{};
                for (int j = 0; j < kNumRegs; ++j) {
                    const double w = std::exp(z[j] - mx);
                    sm += w;
                    const double* sj = &Mcur[j * D + 3 * h];
                    u[0] += w * sj[0]; u[1] += w * sj[1]; u[2] += w * sj[2];
                }
                const double inv_sm = 1.0 / sm;
                u[0] *= inv_sm; u[1] *= inv_sm; u[2] *= inv_sm;
                double ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                const double B[3] = {vs * ru[0], vs * ru[1], vs * ru[2]};
                math_detail::S2LlgFwd(si, B, c_om, gam, &Mmid[i * D + 3 * h]);
                qnorm3(&Mmid[i * D + 3 * h]);
            }
        }
        std::vector<double> ax(sp.R_ax_m), hid(sp.d_hid_m), dn(sp.R_ax_m);
        for (int i = 0; i < kNumRegs; ++i) {
            for (int r = 0; r < sp.R_ax_m; ++r) {
                double acc = ax_phi[size_t(r)];
                const double* pm = &P[size_t(sp.off_m_pin + r * (2 * D))];
                const double* p0 = pm + D;
                for (int d = 0; d < D; ++d) acc += pm[d] * Mmid[i * D + d] + p0[d] * M0[i * D + d];
                ax[r] = acc;
            }
            for (int k = 0; k < sp.d_hid_m; ++k) {
                double acc = P[size_t(sp.off_m_bup + k)];
                for (int r = 0; r < sp.R_ax_m; ++r) acc += P[size_t(sp.off_m_wup + k * sp.R_ax_m + r)] * ax[r];
                hid[k] = math_detail::SiLU(acc);
            }
            for (int r = 0; r < sp.R_ax_m; ++r) {
                double acc = ax[r] + P[size_t(sp.off_m_bdn + r)];
                for (int k = 0; k < sp.d_hid_m; ++k) acc += P[size_t(sp.off_m_wdn + r * sp.d_hid_m + k)] * hid[k];
                dn[r] = acc;
            }
            for (int h = 0; h < H; ++h) {
                double B[3];
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    double acc = P[size_t(sp.off_m_bout + d)];
                    for (int r = 0; r < sp.R_ax_m; ++r) acc += P[size_t(sp.off_m_qout + d * sp.R_ax_m + r)] * dn[r];
                    B[q] = acc;
                }
                const double c_om = 0.5 * math_detail::Sp(P[size_t(sp.off_m_omm + h)]);
                const double gam  = 0.8 * math_detail::Sig(P[size_t(sp.off_m_gamm + h)]);
                math_detail::S2LlgFwd(&Mmid[i * D + 3 * h], B, c_om, gam, &Mcur[i * D + 3 * h]);
                qnorm3(&Mcur[i * D + 3 * h]);
            }
        }
    }

    // 5. Thin Decoupled Readout Vector zval [val_feat]
    std::vector<double> zval(size_t(sp.val_feat), 0.0);
    for (int r = 0; r < kNumRegs; ++r)
        for (int d = 0; d < D; ++d) zval[size_t(r * D + d)] = Mcur[r * D + d];
    for (int d = 0; d < D; ++d) zval[size_t(kNumRegs * D + d)] = M_glb[d];
    for (int d = 0; d < D; ++d) {
        double mu = 0.25 * (Mcur[0*D+d] + Mcur[1*D+d] + Mcur[2*D+d] + Mcur[3*D+d]);
        double v2 = 0.0;
        for (int r = 0; r < 4; ++r) { double df_v = Mcur[r*D+d] - mu; v2 += df_v * df_v; }
        zval[size_t((kNumRegs + 1) * D + d)] = std::sqrt(0.25 * v2 + 1e-6);
    }
    for (int m = 0; m < sp.mnorm_dim; ++m) zval[size_t((kNumRegs + 2) * D + m)] = M_norm[size_t(m)];

    // v13 Shared High-Rank Readout (R_ro coordinates + phase FiLM-SiLU -> 6 logits + 4 cubeful residuals)
    std::vector<double> u_ro(size_t(sp.R_ro), 0.0), h_ro(size_t(sp.R_ro), 0.0);
    for (int r = 0; r < sp.R_ro; ++r) {
        double acc = 0.0;
        for (int f = 0; f < sp.val_feat; ++f) acc += P[size_t(sp.off_V_ro + r * sp.val_feat + f)] * zval[size_t(f)];
        u_ro[size_t(r)] = acc;
        double fg = 0.0, fb = 0.0;
        for (int p = 0; p < kPhaseDim; ++p) {
            fg += P[size_t(sp.off_W_fg + r * kPhaseDim + p)] * phi[p];
            fb += P[size_t(sp.off_W_fb + r * kPhaseDim + p)] * phi[p];
        }
        h_ro[size_t(r)] = math_detail::SiLU((1.0 + std::tanh(fg)) * acc + fb);
    }
    double lg6[6], craw[4];
    for (int c = 0; c < 6; ++c) {
        double acc = P[size_t(sp.off_b_p + c)];
        for (int r = 0; r < sp.R_ro; ++r)
            acc += P[size_t(sp.off_W_plin + c * sp.R_ro + r)] * u_ro[size_t(r)]
                 + P[size_t(sp.off_W_pres + c * sp.R_ro + r)] * h_ro[size_t(r)];
        for (int p = 0; p < kPhaseDim; ++p) acc += P[size_t(sp.off_W_pphi + c * kPhaseDim + p)] * phi[p];
        lg6[c] = acc;
    }
    for (int c = 0; c < 4; ++c) {
        double acc = P[size_t(sp.off_b_c + c)];
        for (int r = 0; r < sp.R_ro; ++r)
            acc += P[size_t(sp.off_W_clin + c * sp.R_ro + r)] * u_ro[size_t(r)]
                 + P[size_t(sp.off_W_cres + c * sp.R_ro + r)] * h_ro[size_t(r)];
        for (int p = 0; p < kPhaseDim; ++p) acc += P[size_t(sp.off_W_cphi + c * kPhaseDim + p)] * phi[p];
        craw[c] = acc;
    }

    // Auxiliary CirnoScreenV2 forward (verifies all 4 screener spans in Gate 4 gradcheck!)
    float x_scr_f[kScrIn];
    EncodeScreenV2(smp.board, x_scr_f);
    double scr_h[kScrHid]{}, scr_out[kScrOut]{};
    for (int h = 0; h < sp.scr_hid; ++h) {
        double a = P[size_t(sp.off_S_b1 + h)];
        for (int f = 0; f < sp.scr_in; ++f) a += double(P[size_t(sp.off_S_w1 + h * sp.scr_in + f)]) * double(x_scr_f[f]);
        scr_h[h] = math_detail::SiLU(a);
    }
    for (int c = 0; c < sp.scr_out; ++c) {
        double a = P[size_t(sp.off_S_b2 + c)];
        for (int h = 0; h < sp.scr_hid; ++h) a += double(P[size_t(sp.off_S_w2 + c * sp.scr_hid + h)]) * scr_h[h];
        scr_out[c] = a;
    }

    Fp64EvalOut res{};
    res.max_norm_err = max_norm_err;
    math_detail::ComputeReadoutOutputs(lg6, l0.outcome_mask, craw, res.p6, res.probs5, res.cf4, res.eq_cl);

    float t6f[6];
    Probs5To6(smp.probs, l0.outcome_mask, t6f);
    double ce = 0.0;
    for (int c = 0; c < 6; ++c) {
        if (t6f[c] > 1e-12f && l0.outcome_mask[c]) {
            ce -= double(t6f[c]) * std::log(std::max(1e-30, res.p6[c]));
        }
    }
    const double t_eq = (2.0 * double(smp.probs[0]) - 1.0)
                      + (double(smp.probs[1]) - double(smp.probs[3]))
                      + (double(smp.probs[2]) - double(smp.probs[4]));
    const double deq = res.eq_cl - t_eq;
    double l_cf = 0.0, l_scr = 0.0;
    if (smp.has_cf) {
        for (int c = 0; c < 4; ++c) {
            const double d = res.cf4[c] - double(smp.cf[c]);
            l_cf += 0.25 * d * d;
        }
        for (int c = 0; c < sp.scr_out; ++c) {
            const double d = scr_out[c] - double(smp.cf[1 + c]);
            l_scr += (1.0 / double(sp.scr_out)) * d * d;
        }
    }
    res.loss = double(smp.weight) * (ce + lam_eq * deq * deq + lam_cf * l_cf + 0.05 * l_scr);
    return res;
}

// -----------------------------------------------------------------------------
// Fast Pre-Folded CPU / NEON Inference Model (Load-Time Algebraic Folding!)
// -----------------------------------------------------------------------------
struct CirnoCpuModel {
    CirnoSpec sp;
    std::vector<float> P;

    // Pre-folded load-time constants
    struct PreStage {
        float Mqk_log2[kMaxH][9]{};
        float Vmat[kMaxH][9]{};
        float Efull_log2[kMaxH][kNodes * kNodes]{};
        float wg_log2[kMaxH][4]{}; // wg[0]=0, wg[1..3]=w_gauge*log2(e)
        float com_a[kMaxH]{}, gam_a[kMaxH]{};
        float com_m[kMaxH]{}, gam_m[kMaxH]{};
        std::vector<float> pin_mid, pin_s0; // [R_ax x D]
#if defined(CIRNO_ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        alignas(32) float16_t Efull_h[kMaxH][kNodes][32]{};
        float16_t wg_h[kMaxH][4]{};
        alignas(32) float16_t pin_s0_T_h[kMaxD][16]{};
        alignas(32) float16_t pin_mid_T_h[kMaxD][16]{};
        alignas(32) float16_t wup_T_h[16][48]{};
        alignas(32) float16_t bup_h[48]{};
        alignas(32) float16_t wdn_T_h[48][16]{};
        alignas(32) float16_t bdn_h[16]{};
        alignas(32) float16_t qout_T_h[16][kMaxD]{};
        alignas(32) float16_t bout_h[kMaxD]{};
#endif
    };
    PreStage st[2];
    float Rmat_vc[kVcUntied][kMaxH][9]{};
    float Rmat[kNumSlots][kMaxH][9]{};
    float com_vc[kMaxH]{}, gam_vc[kMaxH]{};

    float m_Mqk_log2[kMaxH][9]{};
    float m_Vmat[kMaxH][9]{};
    float m_Emac_log2[kMaxH][kNumRegs * kNumRegs]{};
    float m_com_a[kMaxH]{}, m_gam_a[kMaxH]{};
    float m_com_m[kMaxH]{}, m_gam_m[kMaxH]{};
#if defined(CIRNO_ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    alignas(32) float16_t pos_emb_h[kNodes][kMaxD]{};
    alignas(32) float16_t hopf_w_h[kHopfFeats][kMaxD]{};
    alignas(32) float16_t m_pin_mid_T_h[kMaxD][16]{};
    alignas(32) float16_t m_pin_s0_T_h[kMaxD][16]{};
    alignas(32) float16_t m_wup_T_h[16][32]{};
    alignas(32) float16_t m_bup_h[32]{};
    alignas(32) float16_t m_wdn_T_h[32][16]{};
    alignas(32) float16_t m_bdn_h[16]{};
    alignas(32) float16_t m_qout_T_h[16][kMaxD]{};
    alignas(32) float16_t m_bout_h[kMaxD]{};
#endif
    // Transposed L1-cached CirnoScreenV2 weights [176][12] (padded to 3x NEON width -> ~35 ns/move!)
    alignas(32) float scr_w1_T[kScrIn][12]{};
    alignas(16) float scr_b1[12]{};
    alignas(16) float scr_w2[kScrOut][12]{};
    float scr_b2[kScrOut]{};

    void Init(const CirnoSpec& spec, const std::vector<float>& params) {
        InitBgGeoTables();
        sp = spec;
        P = params;
        const auto& G = GeoTables();
        const int H = sp.H, D = sp.D;

        for (int s = 0; s < 2; ++s) {
            const auto& b = sp.blk[s];
            auto& ps = st[s];
            for (int h = 0; h < H; ++h) {
                float M[9];
                math_detail::BuildMqk(&P[size_t(b.mqk_abw + h * 5)], &P[size_t(b.mqk_ang + h * 2)], M);
                const float beta = 0.1f + 9.9f * math_detail::Sig(P[size_t(b.beta + h)]);
                const float bl = beta * kLog2E;
                for (int k = 0; k < 9; ++k) ps.Mqk_log2[h][k] = bl * M[k];
                float R[9];
                math_detail::CayleyRot3x3(&P[size_t(b.r_V + h * 3)], R);
                const float vs = P[size_t(b.v_scale + h)];
                for (int k = 0; k < 9; ++k) ps.Vmat[h][k] = vs * R[k];

                const float* ue  = &P[size_t(b.U_e + h * kAnaOps)];
                const float* upq = &P[size_t(b.U_pq + h * kNodes)];
                const float* upk = &P[size_t(b.U_pk + h * kNodes)];
                for (int i = 0; i < kNodes; ++i) {
                    for (int j = 0; j < kNodes; ++j) {
                        double acc = double(upq[i]) * double(upk[j]);
                        for (int r = 0; r < kAnaOps; ++r) acc += double(ue[r]) * G.ana26_f64[r][i * kNodes + j];
                        ps.Efull_log2[h][i * kNodes + j] = float(acc * double(kLog2E));
                    }
                }
                ps.wg_log2[h][0] = 0.0f;
                for (int g = 0; g < kGaugeLinks; ++g) ps.wg_log2[h][g + 1] = P[size_t(b.w_gauge + h * kGaugeLinks + g)] * kLog2E;
                ps.com_a[h] = 0.5f * math_detail::Sp(P[size_t(b.omega_a + h)]);
                ps.gam_a[h] = 0.8f * math_detail::Sig(P[size_t(b.gamma_a + h)]);
                ps.com_m[h] = 0.5f * math_detail::Sp(P[size_t(b.omega_m + h)]);
                ps.gam_m[h] = 0.8f * math_detail::Sig(P[size_t(b.gamma_m + h)]);
            }
            ps.pin_mid.resize(size_t(sp.R_ax * D));
            ps.pin_s0.resize(size_t(sp.R_ax * D));
            for (int r = 0; r < sp.R_ax; ++r) {
                std::memcpy(&ps.pin_mid[size_t(r * D)], &P[size_t(b.P_in + r * (2 * D))], size_t(D) * sizeof(float));
                std::memcpy(&ps.pin_s0[size_t(r * D)],  &P[size_t(b.P_in + r * (2 * D) + D)], size_t(D) * sizeof(float));
            }
        }
        for (int sl = 0; sl < kVcUntied; ++sl)
            for (int h = 0; h < H; ++h)
                math_detail::CayleyRot3x3(&P[size_t(sp.off_vrot_vc + (sl * H + h) * 3)], Rmat_vc[sl][h]);
        for (int sl = 0; sl < kNumSlots; ++sl)
            for (int h = 0; h < H; ++h)
                math_detail::CayleyRot3x3(&P[size_t(sp.off_vrot + (sl * H + h) * 3)], Rmat[sl][h]);
        for (int h = 0; h < H; ++h) {
            com_vc[h] = 0.5f * math_detail::Sp(P[size_t(sp.off_om_vc + h)]);
            gam_vc[h] = 0.8f * math_detail::Sig(P[size_t(sp.off_gam_vc + h)]);
        }

        for (int h = 0; h < H; ++h) {
            float M[9];
            math_detail::BuildMqk(&P[size_t(sp.off_m_mqk_abw + h * 5)], &P[size_t(sp.off_m_mqk_ang + h * 2)], M);
            const float bl = (0.1f + 9.9f * math_detail::Sig(P[size_t(sp.off_m_beta + h)])) * kLog2E;
            for (int k = 0; k < 9; ++k) m_Mqk_log2[h][k] = bl * M[k];
            float R[9];
            math_detail::CayleyRot3x3(&P[size_t(sp.off_m_rV + h * 3)], R);
            const float vs = P[size_t(sp.off_m_vscale + h)];
            for (int k = 0; k < 9; ++k) m_Vmat[h][k] = vs * R[k];
            for (int p = 0; p < kNumRegs * kNumRegs; ++p) {
                float v = P[size_t(sp.off_m_ebias + p)];
                for (int rk = 0; rk < sp.emacro_rank; ++rk)
                    v += P[size_t(sp.off_m_eU + h * sp.emacro_rank + rk)] * P[size_t(sp.off_m_eV + rk * 36 + p)];
                m_Emac_log2[h][p] = v * kLog2E;
            }
            m_com_a[h] = 0.5f * math_detail::Sp(P[size_t(sp.off_m_oma + h)]);
            m_gam_a[h] = 0.8f * math_detail::Sig(P[size_t(sp.off_m_gama + h)]);
            m_com_m[h] = 0.5f * math_detail::Sp(P[size_t(sp.off_m_omm + h)]);
            m_gam_m[h] = 0.8f * math_detail::Sig(P[size_t(sp.off_m_gamm + h)]);
        }
        // Pre-pack CirnoScreenV2 weights into L1-friendly transposed [176][12] layout
        std::memset(scr_w1_T, 0, sizeof(scr_w1_T));
        std::memset(scr_b1, 0, sizeof(scr_b1));
        std::memset(scr_w2, 0, sizeof(scr_w2));
        for (int h = 0; h < sp.scr_hid; ++h) {
            scr_b1[h] = P[size_t(sp.off_S_b1 + h)];
            for (int f = 0; f < sp.scr_in; ++f) scr_w1_T[f][h] = P[size_t(sp.off_S_w1 + h * sp.scr_in + f)];
        }
        for (int c = 0; c < sp.scr_out; ++c) {
            scr_b2[c] = P[size_t(sp.off_S_b2 + c)];
            for (int h = 0; h < sp.scr_hid; ++h) scr_w2[c][h] = P[size_t(sp.off_S_w2 + c * sp.scr_hid + h)];
        }
#if defined(CIRNO_ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (sp.id == 1) {
            for (int i = 0; i < kNodes; ++i)
                for (int d = 0; d < D; ++d) pos_emb_h[i][d] = float16_t(P[size_t(sp.off_pos_emb + i * D + d)]);
            for (int k = 0; k < kHopfFeats; ++k)
                for (int d = 0; d < D; ++d) hopf_w_h[k][d] = float16_t(P[size_t(sp.off_hopf_w + k * D + d)]);
            for (int s = 0; s < 2; ++s) {
                const auto& b = sp.blk[s];
                auto& ps = st[s];
                for (int h = 0; h < H; ++h) {
                    for (int i = 0; i < kNodes; ++i) {
                        for (int j = 0; j < kNodes; ++j) ps.Efull_h[h][i][j] = float16_t(ps.Efull_log2[h][i * kNodes + j]);
                        for (int j = kNodes; j < 32; ++j) ps.Efull_h[h][i][j] = float16_t(-1000.0f);
                    }
                    for (int g = 0; g < 4; ++g) ps.wg_h[h][g] = float16_t(ps.wg_log2[h][g]);
                }
                std::memset(ps.pin_s0_T_h, 0, sizeof(ps.pin_s0_T_h));
                std::memset(ps.pin_mid_T_h, 0, sizeof(ps.pin_mid_T_h));
                std::memset(ps.wup_T_h, 0, sizeof(ps.wup_T_h));
                std::memset(ps.wdn_T_h, 0, sizeof(ps.wdn_T_h));
                std::memset(ps.qout_T_h, 0, sizeof(ps.qout_T_h));
                for (int r = 0; r < sp.R_ax; ++r) {
                    for (int d = 0; d < D; ++d) {
                        ps.pin_s0_T_h[d][r]  = float16_t(ps.pin_s0[size_t(r * D + d)]);
                        ps.pin_mid_T_h[d][r] = float16_t(ps.pin_mid[size_t(r * D + d)]);
                    }
                    ps.bdn_h[r] = float16_t(P[size_t(b.b_dn + r)]);
                }
                for (int k = 0; k < sp.d_hid; ++k) {
                    ps.bup_h[k] = float16_t(P[size_t(b.b_up + k)]);
                    for (int r = 0; r < sp.R_ax; ++r) {
                        ps.wup_T_h[r][k] = float16_t(P[size_t(b.W_up + k * sp.R_ax + r)]);
                        ps.wdn_T_h[k][r] = float16_t(P[size_t(b.W_dn + r * sp.d_hid + k)]);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    ps.bout_h[d] = float16_t(P[size_t(b.b_out + d)]);
                    for (int r = 0; r < sp.R_ax; ++r)
                        ps.qout_T_h[r][d] = float16_t(P[size_t(b.Q_out + d * sp.R_ax + r)]);
                }
            }
            std::memset(m_pin_mid_T_h, 0, sizeof(m_pin_mid_T_h));
            std::memset(m_pin_s0_T_h, 0, sizeof(m_pin_s0_T_h));
            std::memset(m_wup_T_h, 0, sizeof(m_wup_T_h));
            std::memset(m_bup_h, 0, sizeof(m_bup_h));
            std::memset(m_wdn_T_h, 0, sizeof(m_wdn_T_h));
            std::memset(m_bdn_h, 0, sizeof(m_bdn_h));
            std::memset(m_qout_T_h, 0, sizeof(m_qout_T_h));
            std::memset(m_bout_h, 0, sizeof(m_bout_h));
            for (int r = 0; r < sp.R_ax_m; ++r) {
                for (int d = 0; d < D; ++d) {
                    m_pin_mid_T_h[d][r] = float16_t(P[size_t(sp.off_m_pin + r * (2 * D) + d)]);
                    m_pin_s0_T_h[d][r]  = float16_t(P[size_t(sp.off_m_pin + r * (2 * D) + D + d)]);
                }
                m_bdn_h[r] = float16_t(P[size_t(sp.off_m_bdn + r)]);
            }
            for (int k = 0; k < sp.d_hid_m; ++k) {
                m_bup_h[k] = float16_t(P[size_t(sp.off_m_bup + k)]);
                for (int r = 0; r < sp.R_ax_m; ++r) {
                    m_wup_T_h[r][k] = float16_t(P[size_t(sp.off_m_wup + k * sp.R_ax_m + r)]);
                    m_wdn_T_h[k][r] = float16_t(P[size_t(sp.off_m_wdn + r * sp.d_hid_m + k)]);
                }
            }
            for (int d = 0; d < D; ++d) {
                m_bout_h[d] = float16_t(P[size_t(sp.off_m_bout + d)]);
                for (int r = 0; r < sp.R_ax_m; ++r)
                    m_qout_T_h[r][d] = float16_t(P[size_t(sp.off_m_qout + d * sp.R_ax_m + r)]);
            }
        }
#endif
    }

    // Ultra-fast ~35 ns NEON sparse CirnoScreenV2 reply screener -> [cent_j, my_own, opp_own]
    inline void EvalScreen(const Board& b, float out3[3]) const {
        alignas(16) float acc[12];
#ifdef CIRNO_ARM_NEON
        float32x4_t a0 = vld1q_f32(scr_b1 + 0);
        float32x4_t a1 = vld1q_f32(scr_b1 + 4);
        float32x4_t a2 = vld1q_f32(scr_b1 + 8);
        auto add_row = [&](int f) {
            const float* w = scr_w1_T[f];
            a0 = vaddq_f32(a0, vld1q_f32(w + 0));
            a1 = vaddq_f32(a1, vld1q_f32(w + 4));
            a2 = vaddq_f32(a2, vld1q_f32(w + 8));
        };
        auto fma_row = [&](int f, float s) {
            const float* w = scr_w1_T[f];
            const float32x4_t vs = vdupq_n_f32(s);
            a0 = vfmaq_f32(a0, vs, vld1q_f32(w + 0));
            a1 = vfmaq_f32(a1, vs, vld1q_f32(w + 4));
            a2 = vfmaq_f32(a2, vs, vld1q_f32(w + 8));
        };
#else
        for (int h = 0; h < 12; ++h) acc[h] = scr_b1[h];
        auto add_row = [&](int f) { for (int h = 0; h < kScrHid; ++h) acc[h] += scr_w1_T[f][h]; };
        auto fma_row = [&](int f, float s) { for (int h = 0; h < kScrHid; ++h) acc[h] += s * scr_w1_T[f][h]; };
#endif
        uint32_t my_occ = 0u, op_occ = 0u, my_blot = 0u, op_blot = 0u, my_made = 0u, op_made = 0u;
        int my_on = int(b[25]), op_on = int(b[0]);
        int my_pips = int(b[25]) * 25, op_pips = int(b[0]) * 25;
        int my_max = (b[25] > 0) ? 25 : 0;
        int op_min = (b[0] > 0) ? 0 : 25;
        int my_pr = 0, op_pr = 0, c_mp = 0, c_op = 0;
        for (int p = 1; p <= 24; ++p) {
            const int v = int(b[p]);
            const int base = (p - 1) * 6;
            if (v > 0) {
                my_occ |= (1u << p); my_on += v; my_pips += v * p;
                if (p > my_max) my_max = p;
                if (v == 1) { add_row(base + 0); my_blot |= (1u << p); c_mp = 0; }
                else {
                    my_made |= (1u << p);
                    if (++c_mp > my_pr) my_pr = c_mp;
                    if (v == 2) add_row(base + 1);
                    else fma_row(base + 2, 0.75f + 0.25f * float(std::min(v - 2, 4)));
                }
                c_op = 0;
            } else if (v < 0) {
                const int av = -v;
                op_occ |= (1u << p); op_on += av; op_pips += av * (25 - p);
                if (p < op_min) op_min = p;
                if (av == 1) { add_row(base + 3); op_blot |= (1u << p); c_op = 0; }
                else {
                    op_made |= (1u << p);
                    if (++c_op > op_pr) op_pr = c_op;
                    if (av == 2) add_row(base + 4);
                    else fma_row(base + 5, 0.75f + 0.25f * float(std::min(av - 2, 4)));
                }
                c_mp = 0;
            } else { c_mp = 0; c_op = 0; }
        }
        const int my_bar = int(b[25]), op_bar = int(b[0]);
        const int my_off = 15 - my_on, op_off = 15 - op_on;
        if (my_bar >= 1) add_row(144);
        if (my_bar >= 2) add_row(145);
        if (my_bar > 2)  fma_row(146, float(std::min(my_bar - 2, 4)) * 0.25f);
        if (op_bar >= 1) add_row(147);
        if (op_bar >= 2) add_row(148);
        if (op_bar > 2)  fma_row(149, float(std::min(op_bar - 2, 4)) * 0.25f);
        static constexpr int kOffTh[6] = {1, 3, 6, 9, 12, 14};
        for (int k = 0; k < 6; ++k) {
            if (my_off >= kOffTh[k]) add_row(150 + k);
            if (op_off >= kOffTh[k]) add_row(156 + k);
        }
        float my_dshots = 0.0f, op_dshots = 0.0f;
        int my_home_hits = 0;
        for (int d = 1; d <= 6; ++d) {
            const uint32_t hm = my_blot & ((op_occ << d) & 0x01FFFFFEu);
            if (hm) my_dshots += 1.0f;
            if (op_bar > 0 && ((my_blot >> d) & 1u)) my_dshots += 1.5f;
            my_home_hits += __builtin_popcount(hm & 0x00001FFEu);
            const uint32_t ho = op_blot & ((my_occ >> d) & 0x01FFFFFEu);
            if (ho) op_dshots += 1.0f;
            if (my_bar > 0 && ((op_blot >> (25 - d)) & 1u)) op_dshots += 1.5f;
        }
        const uint32_t above_mask = (op_min >= 24) ? 0u : (0x01FFFFFEu & ~((1u << (op_min + 1)) - 1u));
        if (my_max < op_min) add_row(162);
        fma_row(163, std::clamp(float(op_pips - my_pips) / 80.0f, -2.0f, 2.0f));
        fma_row(164, float(my_pips) / 200.0f);
        fma_row(165, float(op_pips) / 200.0f);
        if (my_blot) fma_row(166, float(__builtin_popcount(my_blot)) / 6.0f);
        if (op_blot) fma_row(167, float(__builtin_popcount(op_blot)) / 6.0f);
        if (my_made & 0x0000007Eu) fma_row(168, float(__builtin_popcount(my_made & 0x0000007Eu)) / 6.0f);
        if (op_made & 0x01F80000u) fma_row(169, float(__builtin_popcount(op_made & 0x01F80000u)) / 6.0f);
        if (my_dshots > 0.0f) fma_row(170, std::min(my_dshots, 6.0f) / 6.0f);
        if (op_dshots > 0.0f) fma_row(171, std::min(op_dshots, 6.0f) / 6.0f);
        if (my_pr) fma_row(172, float(my_pr) / 6.0f);
        if (op_pr) fma_row(173, float(op_pr) / 6.0f);
        if (my_blot & above_mask) fma_row(174, float(__builtin_popcount(my_blot & above_mask)) / 5.0f);
        if (my_home_hits) fma_row(175, std::min(float(my_home_hits), 4.0f) / 4.0f);

#ifdef CIRNO_ARM_NEON
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vml2 = vdupq_n_f32(-kLog2E);
        a0 = vdivq_f32(a0, vaddq_f32(vone, neon_exp2_f32(vmulq_f32(a0, vml2))));
        a1 = vdivq_f32(a1, vaddq_f32(vone, neon_exp2_f32(vmulq_f32(a1, vml2))));
        a2 = vdivq_f32(a2, vaddq_f32(vone, neon_exp2_f32(vmulq_f32(a2, vml2))));
        vst1q_f32(acc + 0, a0); vst1q_f32(acc + 4, a1); vst1q_f32(acc + 8, a2);
#else
        for (int h = 0; h < sp.scr_hid; ++h) acc[h] = acc[h] / (1.0f + std::exp2(-acc[h] * kLog2E));
#endif
        for (int c = 0; c < 3; ++c) {
            float s = scr_b2[c];
            for (int h = 0; h < sp.scr_hid; ++h) s += scr_w2[c][h] * acc[h];
            out3[c] = s;
        }
    }

    inline float EvalScreenForCube(const Board& b, const CubeState& post_ci) const {
        float s[3];
        EvalScreen(b, s);
        if (post_ci.owner == CubeOwner::CENTERED) return s[0];
        return (post_ci.owner == CubeOwner::PLAYER) ? s[1] : s[2];
    }

    void Load(const std::string& path) {
        std::vector<float> p;
        CirnoSpec s = LoadCkpt(path, p);
        Init(s, p);
    }

    // Fast pre-folded CPU/NEON evaluation of a single post-move board
    BgEval Eval(const Board& board, const ExactBearoffSolver* bearoff = nullptr) const {
        BgEval out{};
        const int over = CheckGameOver(board);
        if (over != 0) {
            out.probs[0] = (over > 0) ? 1.0f : 0.0f;
            out.probs[1] = (over >= 2) ? 1.0f : 0.0f;
            out.probs[2] = (over == 3) ? 1.0f : 0.0f;
            out.probs[3] = (over <= -2) ? 1.0f : 0.0f;
            out.probs[4] = (over == -3) ? 1.0f : 0.0f;
            out.cl_equity = float(over);
            out.cf[0] = float(over);
            out.cf[1] = (over > 0) ? 1.0f : -1.0f;
            out.cf[2] = float(over);
            out.cf[3] = float(over);
            return out;
        }
        if (bearoff && bearoff->IsReady() && IsBearoff(board)) {
            bearoff->LookupProbs(board, true, out.probs);
            out.cl_equity = out.CubelessEq(false);
            CubeState c0{1, CubeOwner::CENTERED, false, false, 1024};
            CubeState c1{1, CubeOwner::CENTERED, true,  false, 1024};
            CubeState c2{1, CubeOwner::PLAYER,   false, false, 1024};
            CubeState c3{1, CubeOwner::OPPONENT, false, false, 1024};
            out.cf[0] = JanowskiCubefulPostMove(out.probs, c0, 0.72f);
            out.cf[1] = JanowskiCubefulPostMove(out.probs, c1, 0.72f);
            out.cf[2] = JanowskiCubefulPostMove(out.probs, c2, 0.72f);
            out.cf[3] = JanowskiCubefulPostMove(out.probs, c3, 0.72f);
            return out;
        }
        return EvalNeural(board);
    }

    BgEval EvalNeural(const Board& board) const {
        const auto& G = GeoTables();
        const int H = sp.H, D = sp.D;
        Layer0BgOut l0;
        RunLayer0Bg(board, l0);

        alignas(32) float S0[kNodes * kMaxD];
        alignas(32) float Scur[kNodes * kMaxD];
        alignas(32) float Smid[kNodes * kMaxD];

        // 1. S^2 Embedding (skipping zero Hopf features!)
        const float* pos_w = P.data() + sp.off_pos_emb;
        const float* hop_w = P.data() + sp.off_hopf_w;
        for (int i = 0; i < kNodes; ++i) {
            float* dst = S0 + i * D;
            std::memcpy(dst, pos_w + i * D, size_t(D) * sizeof(float));
            const float* f = l0.df + i * kHopfFeats;
            for (int k = 0; k < kHopfFeats; ++k) {
                const float fv = f[k];
                if (fv == 0.0f) continue;
                const float* hw = hop_w + k * D;
                for (int d = 0; d < D; ++d) dst[d] += fv * hw[d];
            }
            for (int h = 0; h < H; ++h) {
                float* s = dst + 3 * h;
                const float inv = 1.0f / std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2] + 1e-12f);
                s[0] *= inv; s[1] *= inv; s[2] *= inv;
            }
        }
        std::memcpy(Scur, S0, size_t(kNodes * D) * sizeof(float));

        auto run_stage = [&](int s_idx, int n_ticks) {
            if (n_ticks <= 0) return;
            const auto& b  = sp.blk[s_idx];
            const auto& ps = st[s_idx];
            const float* wup  = P.data() + b.W_up;
            const float* bup  = P.data() + b.b_up;
            const float* wdn  = P.data() + b.W_dn;
            const float* bdn  = P.data() + b.b_dn;
            const float* qout = P.data() + b.Q_out;
            const float* bout = P.data() + b.b_out;

            // Hoist S0 @ P_in_s0^T once per stage!
            alignas(32) float ax_s0[kNodes * 16];
            for (int i = 0; i < kNodes; ++i) {
                const float* s0i = S0 + i * D;
                for (int r = 0; r < sp.R_ax; ++r) {
                    const float* w = ps.pin_s0.data() + r * D;
#ifdef CIRNO_ARM_NEON
                    ax_s0[i * sp.R_ax + r] = neon_dot_f32(w, s0i, D);
#else
                    float acc = 0.0f;
                    for (int d = 0; d < D; ++d) acc += w[d] * s0i[d];
                    ax_s0[i * sp.R_ax + r] = acc;
#endif
                }
            }

            alignas(32) float Sx[28]{}, Sy[28]{}, Sz[28]{};
            for (int tk = 0; tk < n_ticks; ++tk) {
                // Attention (pre-folded log2(e) -> NEON vector exp2!)
                for (int h = 0; h < H; ++h) {
                    for (int j = 0; j < kNodes; ++j) {
                        Sx[j] = Scur[j * D + 3 * h + 0];
                        Sy[j] = Scur[j * D + 3 * h + 1];
                        Sz[j] = Scur[j * D + 3 * h + 2];
                    }
                    const float* M = ps.Mqk_log2[h];
                    const float* V = ps.Vmat[h];
                    const float* E = ps.Efull_log2[h];
                    const float* wg = ps.wg_log2[h];
                    const float c_om = ps.com_a[h], gam = ps.gam_a[h];
                    for (int i = 0; i < kNodes; ++i) {
                        const float s0 = Sx[i], s1 = Sy[i], s2 = Sz[i];
                        const float q0 = M[0]*s0 + M[1]*s1 + M[2]*s2;
                        const float q1 = M[3]*s0 + M[4]*s1 + M[5]*s2;
                        const float q2 = M[6]*s0 + M[7]*s1 + M[8]*s2;
                        const float* Ei = E + i * kNodes;
                        const uint64_t gm = l0.gmask[i];
                        alignas(16) float z[28];
                        float mx = -1e30f;
#ifdef CIRNO_ARM_NEON
                        const float32x4_t vq0 = vdupq_n_f32(q0);
                        const float32x4_t vq1 = vdupq_n_f32(q1);
                        const float32x4_t vq2 = vdupq_n_f32(q2);
                        float32x4_t vmx = vdupq_n_f32(-1e30f);
                        for (int j = 0; j < 24; j += 4) {
                            const float32x4_t vgw = (float32x4_t){
                                wg[(gm >> (2*(j+0))) & 3ULL], wg[(gm >> (2*(j+1))) & 3ULL],
                                wg[(gm >> (2*(j+2))) & 3ULL], wg[(gm >> (2*(j+3))) & 3ULL]
                            };
                            float32x4_t vz = vaddq_f32(vld1q_f32(Ei + j), vgw);
                            vz = vfmaq_f32(vz, vq0, vld1q_f32(Sx + j));
                            vz = vfmaq_f32(vz, vq1, vld1q_f32(Sy + j));
                            vz = vfmaq_f32(vz, vq2, vld1q_f32(Sz + j));
                            vst1q_f32(z + j, vz);
                            vmx = vmaxq_f32(vmx, vz);
                        }
                        mx = vmaxvq_f32(vmx);
                        for (int j = 24; j < kNodes; ++j) {
                            const float val = q0*Sx[j] + q1*Sy[j] + q2*Sz[j] + Ei[j] + wg[(gm >> (2*j)) & 3ULL];
                            z[j] = val;
                            if (val > mx) mx = val;
                        }
                        const float32x4_t vmx_b = vdupq_n_f32(mx);
                        float32x4_t vsm = vdupq_n_f32(0.0f);
                        float32x4_t vu0 = vdupq_n_f32(0.0f), vu1 = vdupq_n_f32(0.0f), vu2 = vdupq_n_f32(0.0f);
                        for (int j = 0; j < 24; j += 4) {
                            float32x4_t vw = neon_exp2_f32(vsubq_f32(vld1q_f32(z + j), vmx_b));
                            vsm = vaddq_f32(vsm, vw);
                            vu0 = vfmaq_f32(vu0, vw, vld1q_f32(Sx + j));
                            vu1 = vfmaq_f32(vu1, vw, vld1q_f32(Sy + j));
                            vu2 = vfmaq_f32(vu2, vw, vld1q_f32(Sz + j));
                        }
                        float sm = vaddvq_f32(vsm);
                        float u0 = vaddvq_f32(vu0), u1 = vaddvq_f32(vu1), u2 = vaddvq_f32(vu2);
                        for (int j = 24; j < kNodes; ++j) {
                            const float w = std::exp2(z[j] - mx);
                            sm += w;
                            u0 += w * Sx[j]; u1 += w * Sy[j]; u2 += w * Sz[j];
                        }
#else
                        for (int j = 0; j < kNodes; ++j) {
                            const float val = q0*Sx[j] + q1*Sy[j] + q2*Sz[j] + Ei[j] + wg[(gm >> (2 * j)) & 3ULL];
                            z[j] = val;
                            if (val > mx) mx = val;
                        }
                        float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
                        for (int j = 0; j < kNodes; ++j) {
                            const float w = std::exp2(z[j] - mx);
                            sm += w;
                            u0 += w * Sx[j]; u1 += w * Sy[j]; u2 += w * Sz[j];
                        }
#endif
                        const float inv_sm = 1.0f / sm;
                        u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
                        const float B[3] = {
                            V[0]*u0 + V[1]*u1 + V[2]*u2,
                            V[3]*u0 + V[4]*u1 + V[5]*u2,
                            V[6]*u0 + V[7]*u1 + V[8]*u2
                        };
                        const float si[3] = {s0, s1, s2};
                        math_detail::S2LlgFwd(si, B, c_om, gam, &Smid[i * D + 3 * h]);
                    }
                }
                // Axial Reaction MLP + Mix LLG (NEON vectorized dot products!)
                alignas(16) float ax[16], hid[48], dn[16];
                for (int i = 0; i < kNodes; ++i) {
                    const float* smi = Smid + i * D;
                    for (int r = 0; r < sp.R_ax; ++r) {
                        const float* w = ps.pin_mid.data() + r * D;
#ifdef CIRNO_ARM_NEON
                        ax[r] = ax_s0[i * sp.R_ax + r] + neon_dot_f32(w, smi, D);
#else
                        float acc = ax_s0[i * sp.R_ax + r];
                        for (int d = 0; d < D; ++d) acc += w[d] * smi[d];
                        ax[r] = acc;
#endif
                    }
                    for (int k = 0; k < sp.d_hid; ++k) {
                        const float* w = wup + k * sp.R_ax;
#ifdef CIRNO_ARM_NEON
                        const float acc = bup[k] + neon_dot_f32(w, ax, sp.R_ax);
#else
                        float acc = bup[k];
                        for (int r = 0; r < sp.R_ax; ++r) acc += w[r] * ax[r];
#endif
                        hid[k] = acc;
                    }
#ifdef CIRNO_ARM_NEON
                    const float32x4_t vml2 = vdupq_n_f32(-kLog2E);
                    const float32x4_t vone = vdupq_n_f32(1.0f);
                    for (int k = 0; k + 4 <= sp.d_hid; k += 4) {
                        float32x4_t vx = vld1q_f32(hid + k);
                        float32x4_t vd = vaddq_f32(vone, neon_exp2_f32(vmulq_f32(vx, vml2)));
                        vst1q_f32(hid + k, vdivq_f32(vx, vd));
                    }
#else
                    for (int k = 0; k < sp.d_hid; ++k) hid[k] = hid[k] / (1.0f + std::exp2(-hid[k] * kLog2E));
#endif
                    for (int r = 0; r < sp.R_ax; ++r) {
                        const float* w = wdn + r * sp.d_hid;
#ifdef CIRNO_ARM_NEON
                        dn[r] = ax[r] + bdn[r] + neon_dot_f32(w, hid, sp.d_hid);
#else
                        float acc = ax[r] + bdn[r];
                        for (int k = 0; k < sp.d_hid; ++k) acc += w[k] * hid[k];
                        dn[r] = acc;
#endif
                    }
                    for (int h = 0; h < H; ++h) {
                        float B[3];
                        for (int q = 0; q < 3; ++q) {
                            const int d = 3 * h + q;
                            const float* w = qout + d * sp.R_ax;
#ifdef CIRNO_ARM_NEON
                            B[q] = bout[d] + neon_dot_f32(w, dn, sp.R_ax);
#else
                            float acc = bout[d];
                            for (int r = 0; r < sp.R_ax; ++r) acc += w[r] * dn[r];
                            B[q] = acc;
#endif
                        }
                        math_detail::S2LlgFwd(&Smid[i * D + 3 * h], B, ps.com_m[h], ps.gam_m[h], &Scur[i * D + 3 * h]);
                    }
                }
            }
        };

        run_stage(0, sp.K1);

        // 2. Kadanoff V-Cycle (26 -> 8 -> 26)
        if (sp.K1 > 0 && sp.K2 > 0) {
            alignas(32) float M_vc[kVcNodes * kMaxD]{};
            for (int r = 0; r < kNumRegs; ++r) {
                const float inv_l = 1.0f / float(G.reg_len[r]);
                for (int t = 0; t < G.reg_len[r]; ++t) {
                    const int sq = G.reg_sq[r][t];
                    const int sl = G.reg_slot[r][t];
                    for (int h = 0; h < H; ++h) {
                        const float* R = (sl < kVcUntied) ? Rmat_vc[sl][h] : Rmat[sl][h];
                        const float* s = Scur + sq * D + 3 * h;
                        float* dst = M_vc + r * D + 3 * h;
                        dst[0] += inv_l * (R[0]*s[0] + R[1]*s[1] + R[2]*s[2]);
                        dst[1] += inv_l * (R[3]*s[0] + R[4]*s[1] + R[5]*s[2]);
                        dst[2] += inv_l * (R[6]*s[0] + R[7]*s[1] + R[8]*s[2]);
                    }
                }
            }
            int nb = 0;
            for (int i = 1; i <= 24; ++i) {
                if (board[i] == 1 || board[i] == -1) {
                    ++nb;
                    for (int d = 0; d < D; ++d) M_vc[6 * D + d] += Scur[i * D + d];
                }
            }
            if (nb > 0) {
                const float ib = 1.0f / float(nb);
                for (int d = 0; d < D; ++d) M_vc[6 * D + d] *= ib;
            }
            for (int i = 0; i < kNodes; ++i)
                for (int d = 0; d < D; ++d) M_vc[7 * D + d] += Scur[i * D + d] * (1.0f / float(kNodes));

            const float* wvc = P.data() + sp.off_wvc;
            for (int i = 0; i < kNodes; ++i) {
                for (int h = 0; h < H; ++h) {
                    float B[3]{};
                    for (int c = 0; c < kVcChans; ++c) {
                        const float wc = wvc[h * kVcChans + c];
                        const int i0 = G.vc_idx[i][c][0], i1 = G.vc_idx[i][c][1];
                        const float w0 = G.vc_wt[i][c][0], w1 = G.vc_wt[i][c][1];
                        for (int q = 0; q < 3; ++q)
                            B[q] += wc * (w0 * M_vc[i0 * D + 3 * h + q] + w1 * M_vc[i1 * D + 3 * h + q]);
                    }
                    math_detail::S2LlgFwd(&Scur[i * D + 3 * h], B, com_vc[h], gam_vc[h], &Smid[i * D + 3 * h]);
                }
            }
            std::memcpy(Scur, Smid, size_t(kNodes * D) * sizeof(float));
        }

        run_stage(1, sp.K2);

        // 3. Final Kadanoff Restriction + Coherence Norms
        alignas(32) float M_raw[kNumRegs * kMaxD]{};
        alignas(32) float M_glb[kMaxD]{};
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) M_glb[d] += Scur[i * D + d] * (1.0f / float(kNodes));
        for (int r = 0; r < kNumRegs; ++r) {
            const float inv_l = 1.0f / float(G.reg_len[r]);
            for (int t = 0; t < G.reg_len[r]; ++t) {
                const int sq = G.reg_sq[r][t];
                const int sl = G.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const float* R = Rmat[sl][h];
                    const float* s = Scur + sq * D + 3 * h;
                    float* dst = M_raw + r * D + 3 * h;
                    dst[0] += inv_l * (R[0]*s[0] + R[1]*s[1] + R[2]*s[2]);
                    dst[1] += inv_l * (R[3]*s[0] + R[4]*s[1] + R[5]*s[2]);
                    dst[2] += inv_l * (R[6]*s[0] + R[7]*s[1] + R[8]*s[2]);
                }
            }
        }
        float M_norm[16]{};
        const int gsize = H / sp.mnorm_grp;
        for (int g = 0; g < sp.mnorm_grp; ++g) {
            for (int r = 0; r < 4; ++r) {
                float acc = 0.0f;
                for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                    const float* m = M_raw + r * D + 3 * h;
                    acc += std::sqrt(m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + 1e-8f);
                }
                M_norm[g * 4 + r] = acc / float(gsize);
            }
        }

        // 4. 6-Region Front Macro-Spinor PDE
        alignas(32) float M0[kNumRegs * kMaxD], Mcur[kNumRegs * kMaxD], Mmid[kNumRegs * kMaxD];
        for (int r = 0; r < kNumRegs; ++r) {
            for (int h = 0; h < H; ++h) {
                float x[3];
                for (int q = 0; q < 3; ++q) x[q] = M_raw[r * D + 3 * h + q] + P[size_t(sp.off_m_tbias + r * D + 3 * h + q)];
                const float inv = 1.0f / std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + 1e-12f);
                for (int q = 0; q < 3; ++q) M0[r * D + 3 * h + q] = x[q] * inv;
            }
        }
        std::memcpy(Mcur, M0, size_t(kNumRegs * D) * sizeof(float));

        float ax_phi[16]{};
        for (int r = 0; r < sp.R_ax_m; ++r) {
            const float* w = P.data() + sp.off_m_pphi + r * kPhaseDim;
            float acc = 0.0f;
            for (int p = 0; p < kPhaseDim; ++p) acc += w[p] * l0.phi[p];
            ax_phi[r] = acc;
        }
        for (int km = 0; km < sp.Km; ++km) {
            for (int h = 0; h < H; ++h) {
                const float* M = m_Mqk_log2[h];
                const float* V = m_Vmat[h];
                const float* E = m_Emac_log2[h];
                for (int i = 0; i < kNumRegs; ++i) {
                    const float* si = Mcur + i * D + 3 * h;
                    const float q0 = M[0]*si[0] + M[1]*si[1] + M[2]*si[2];
                    const float q1 = M[3]*si[0] + M[4]*si[1] + M[5]*si[2];
                    const float q2 = M[6]*si[0] + M[7]*si[1] + M[8]*si[2];
                    float z[kNumRegs], mx = -1e30f;
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float* sj = Mcur + j * D + 3 * h;
                        z[j] = q0*sj[0] + q1*sj[1] + q2*sj[2] + E[i * kNumRegs + j];
                        if (z[j] > mx) mx = z[j];
                    }
                    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float w = std::exp2(z[j] - mx);
                        sm += w;
                        const float* sj = Mcur + j * D + 3 * h;
                        u0 += w * sj[0]; u1 += w * sj[1]; u2 += w * sj[2];
                    }
                    const float inv_sm = 1.0f / sm;
                    u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
                    const float B[3] = {
                        V[0]*u0 + V[1]*u1 + V[2]*u2,
                        V[3]*u0 + V[4]*u1 + V[5]*u2,
                        V[6]*u0 + V[7]*u1 + V[8]*u2
                    };
                    math_detail::S2LlgFwd(si, B, m_com_a[h], m_gam_a[h], &Mmid[i * D + 3 * h]);
                }
            }
            float ax[16], hid[32], dn[16];
            for (int i = 0; i < kNumRegs; ++i) {
                for (int r = 0; r < sp.R_ax_m; ++r) {
                    const float* pm = P.data() + sp.off_m_pin + r * (2 * D);
                    const float* p0 = pm + D;
                    float acc = ax_phi[r];
                    for (int d = 0; d < D; ++d) acc += pm[d] * Mmid[i * D + d] + p0[d] * M0[i * D + d];
                    ax[r] = acc;
                }
                for (int k = 0; k < sp.d_hid_m; ++k) {
                    const float* w = P.data() + sp.off_m_wup + k * sp.R_ax_m;
                    float acc = P[size_t(sp.off_m_bup + k)];
                    for (int r = 0; r < sp.R_ax_m; ++r) acc += w[r] * ax[r];
                    hid[k] = acc / (1.0f + std::exp2(-acc * kLog2E));
                }
                for (int r = 0; r < sp.R_ax_m; ++r) {
                    const float* w = P.data() + sp.off_m_wdn + r * sp.d_hid_m;
                    float acc = ax[r] + P[size_t(sp.off_m_bdn + r)];
                    for (int k = 0; k < sp.d_hid_m; ++k) acc += w[k] * hid[k];
                    dn[r] = acc;
                }
                for (int h = 0; h < H; ++h) {
                    float B[3];
                    for (int q = 0; q < 3; ++q) {
                        const int d = 3 * h + q;
                        const float* w = P.data() + sp.off_m_qout + d * sp.R_ax_m;
                        float acc = P[size_t(sp.off_m_bout + d)];
                        for (int r = 0; r < sp.R_ax_m; ++r) acc += w[r] * dn[r];
                        B[q] = acc;
                    }
                    math_detail::S2LlgFwd(&Mmid[i * D + 3 * h], B, m_com_m[h], m_gam_m[h], &Mcur[i * D + 3 * h]);
                }
            }
        }

        // 5. Thin Decoupled Readouts
        alignas(32) float zval[608]{};
        for (int r = 0; r < kNumRegs; ++r)
            std::memcpy(zval + r * D, Mcur + r * D, size_t(D) * sizeof(float));
        std::memcpy(zval + kNumRegs * D, M_glb, size_t(D) * sizeof(float));
        for (int d = 0; d < D; ++d) {
            const float mu = 0.25f * (Mcur[0*D+d] + Mcur[1*D+d] + Mcur[2*D+d] + Mcur[3*D+d]);
            float v2 = 0.0f;
            for (int r = 0; r < 4; ++r) { const float df_v = Mcur[r*D+d] - mu; v2 += df_v * df_v; }
            zval[(kNumRegs + 1) * D + d] = std::sqrt(0.25f * v2 + 1e-6f);
        }
        std::memcpy(zval + (kNumRegs + 2) * D, M_norm, size_t(sp.mnorm_dim) * sizeof(float));

        float u_ro[32], h_ro[32], lg6[6], craw[4];
        for (int r = 0; r < sp.R_ro; ++r) {
            const float* w = P.data() + sp.off_V_ro + r * sp.val_feat;
            float acc = 0.0f;
            for (int f = 0; f < sp.val_feat; ++f) acc += w[f] * zval[f];
            u_ro[r] = acc;
            float fg = 0.0f, fb = 0.0f;
            const float* wfg = P.data() + sp.off_W_fg + r * kPhaseDim;
            const float* wfb = P.data() + sp.off_W_fb + r * kPhaseDim;
            for (int p = 0; p < kPhaseDim; ++p) { fg += wfg[p] * l0.phi[p]; fb += wfb[p] * l0.phi[p]; }
            const float zf = (1.0f + std::tanh(fg)) * acc + fb;
            h_ro[r] = zf / (1.0f + std::exp2(-zf * kLog2E));
        }
        for (int c = 0; c < 6; ++c) {
            float acc = P[size_t(sp.off_b_p + c)];
            const float* wl = P.data() + sp.off_W_plin + c * sp.R_ro;
            const float* wr = P.data() + sp.off_W_pres + c * sp.R_ro;
            const float* wp = P.data() + sp.off_W_pphi + c * kPhaseDim;
            for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_ro[r] + wr[r] * h_ro[r];
            for (int p = 0; p < kPhaseDim; ++p) acc += wp[p] * l0.phi[p];
            lg6[c] = acc;
        }
        for (int c = 0; c < 4; ++c) {
            float acc = P[size_t(sp.off_b_c + c)];
            const float* wl = P.data() + sp.off_W_clin + c * sp.R_ro;
            const float* wr = P.data() + sp.off_W_cres + c * sp.R_ro;
            const float* wp = P.data() + sp.off_W_cphi + c * kPhaseDim;
            for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_ro[r] + wr[r] * h_ro[r];
            for (int p = 0; p < kPhaseDim; ++p) acc += wp[p] * l0.phi[p];
            craw[c] = acc;
        }

        BgEval out{};
        float p6[6];
        math_detail::ComputeReadoutOutputs(lg6, l0.outcome_mask, craw, p6, out.probs, out.cf, out.cl_equity);
        return out;
    }

#if defined(CIRNO_ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // Ultra-Fast Single-Board ARMv8.2 FP16 NEON Evaluator (Zero Horizontal Sums, Register-Resident Attention!)
    // Keeps exact FP32 Cayley-Mobius S^2 LLG & FP32 Readout (Metal 3.1 precision parity < 2e-3, ~4x faster!)
    BgEval EvalNeuralF16(const Board& board) const {
        if (sp.id != 1) return EvalNeural(board);
        const auto& G = GeoTables();
        constexpr int H = 24, D = 72;
        Layer0BgOut l0;
        RunLayer0Bg(board, l0);

        alignas(32) float S0[kNodes * D];
        alignas(32) float Scur[kNodes * D];
        alignas(32) float Smid[kNodes * D];
        alignas(32) float16_t S0_h[kNodes * D];
        alignas(32) float16_t Smid_h[kNodes * D];

        // 1. Vectorized S^2 Embedding (9 x float16x8_t per node, skipping zero Hopf features!)
        for (int i = 0; i < kNodes; ++i) {
            float16x8_t v0 = vld1q_f16(pos_emb_h[i] + 0),  v1 = vld1q_f16(pos_emb_h[i] + 8),  v2 = vld1q_f16(pos_emb_h[i] + 16);
            float16x8_t v3 = vld1q_f16(pos_emb_h[i] + 24), v4 = vld1q_f16(pos_emb_h[i] + 32), v5 = vld1q_f16(pos_emb_h[i] + 40);
            float16x8_t v6 = vld1q_f16(pos_emb_h[i] + 48), v7 = vld1q_f16(pos_emb_h[i] + 56), v8 = vld1q_f16(pos_emb_h[i] + 64);
            const float* f = l0.df + i * kHopfFeats;
            for (int k = 0; k < kHopfFeats; ++k) {
                const float fv = f[k];
                if (fv == 0.0f) continue;
                const float16x8_t vf = vdupq_n_f16(float16_t(fv));
                const float16_t* hw = hopf_w_h[k];
                v0 = vfmaq_f16(v0, vf, vld1q_f16(hw + 0));  v1 = vfmaq_f16(v1, vf, vld1q_f16(hw + 8));  v2 = vfmaq_f16(v2, vf, vld1q_f16(hw + 16));
                v3 = vfmaq_f16(v3, vf, vld1q_f16(hw + 24)); v4 = vfmaq_f16(v4, vf, vld1q_f16(hw + 32)); v5 = vfmaq_f16(v5, vf, vld1q_f16(hw + 40));
                v6 = vfmaq_f16(v6, vf, vld1q_f16(hw + 48)); v7 = vfmaq_f16(v7, vf, vld1q_f16(hw + 56)); v8 = vfmaq_f16(v8, vf, vld1q_f16(hw + 64));
            }
            float* dst = S0 + i * D;
            vst1q_f32(dst + 0,  vcvt_f32_f16(vget_low_f16(v0))); vst1q_f32(dst + 4,  vcvt_f32_f16(vget_high_f16(v0)));
            vst1q_f32(dst + 8,  vcvt_f32_f16(vget_low_f16(v1))); vst1q_f32(dst + 12, vcvt_f32_f16(vget_high_f16(v1)));
            vst1q_f32(dst + 16, vcvt_f32_f16(vget_low_f16(v2))); vst1q_f32(dst + 20, vcvt_f32_f16(vget_high_f16(v2)));
            vst1q_f32(dst + 24, vcvt_f32_f16(vget_low_f16(v3))); vst1q_f32(dst + 28, vcvt_f32_f16(vget_high_f16(v3)));
            vst1q_f32(dst + 32, vcvt_f32_f16(vget_low_f16(v4))); vst1q_f32(dst + 36, vcvt_f32_f16(vget_high_f16(v4)));
            vst1q_f32(dst + 40, vcvt_f32_f16(vget_low_f16(v5))); vst1q_f32(dst + 44, vcvt_f32_f16(vget_high_f16(v5)));
            vst1q_f32(dst + 48, vcvt_f32_f16(vget_low_f16(v6))); vst1q_f32(dst + 52, vcvt_f32_f16(vget_high_f16(v6)));
            vst1q_f32(dst + 56, vcvt_f32_f16(vget_low_f16(v7))); vst1q_f32(dst + 60, vcvt_f32_f16(vget_high_f16(v7)));
            vst1q_f32(dst + 64, vcvt_f32_f16(vget_low_f16(v8))); vst1q_f32(dst + 68, vcvt_f32_f16(vget_high_f16(v8)));
            float16_t* dh = S0_h + i * D;
            for (int h = 0; h < H; ++h) {
                float* s = dst + 3 * h;
                const float inv = 1.0f / std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2] + 1e-12f);
                s[0] *= inv; s[1] *= inv; s[2] *= inv;
                dh[3*h+0] = float16_t(s[0]); dh[3*h+1] = float16_t(s[1]); dh[3*h+2] = float16_t(s[2]);
            }
        }
        std::memcpy(Scur, S0, sizeof(S0));

        const float16x8_t mask3 = (float16x8_t){
            float16_t(1.0f), float16_t(1.0f), float16_t(0.0f), float16_t(0.0f),
            float16_t(0.0f), float16_t(0.0f), float16_t(0.0f), float16_t(0.0f)
        };

        // Pre-build vqtbl1q_u8 byte-shuffle indices for gauge weights ONCE per board (reused 96x across 4 ticks x 24 heads!)
        uint8x16_t gm_tbl[kNodes][4];
        uint8_t gm_active[kNodes]{};
        for (int i = 0; i < kNodes; ++i) {
            const uint64_t gm = l0.gmask[i];
            if (!gm) continue;
            uint8_t act = 0;
            for (int c = 0; c < 4; ++c) {
                const uint32_t bits = uint32_t((gm >> (16 * c)) & 0xFFFFu);
                if (!bits) continue;
                act |= uint8_t(1u << c);
                alignas(16) uint8_t idx[16];
                for (int l = 0; l < 8; ++l) {
                    const uint8_t code = uint8_t((bits >> (2 * l)) & 3u);
                    idx[2 * l + 0] = uint8_t(2 * code + 0);
                    idx[2 * l + 1] = uint8_t(2 * code + 1);
                }
                gm_tbl[i][c] = vld1q_u8(idx);
            }
            gm_active[i] = act;
        }

        // Hoist S0 @ pin_s0^T ONCE per board when Micro stages are weight-tied (v14)!
        float16x8_t ax_s0_0[kNodes], ax_s0_1[kNodes];
        auto precomp_axs0 = [&](const PreStage& ps) {
            for (int i = 0; i < kNodes; ++i) {
                const float16_t* s0i = S0_h + i * D;
                float16x8_t y0 = vdupq_n_f16(float16_t(0.0f)), y1 = vdupq_n_f16(float16_t(0.0f));
                for (int d = 0; d < D; ++d) {
                    const float16x8_t vd = vdupq_n_f16(s0i[d]);
                    y0 = vfmaq_f16(y0, vd, vld1q_f16(ps.pin_s0_T_h[d] + 0));
                    y1 = vfmaq_f16(y1, vd, vld1q_f16(ps.pin_s0_T_h[d] + 8));
                }
                ax_s0_0[i] = y0;
                ax_s0_1[i] = y1;
            }
        };
        if (sp.tie_micro) precomp_axs0(st[0]);

        auto run_stage_f16 = [&](int s_idx, int n_ticks) {
            if (n_ticks <= 0) return;
            const auto& ps = st[sp.tie_micro ? 0 : s_idx];
            if (!sp.tie_micro) precomp_axs0(ps);

            alignas(32) float16_t Sx[32]{}, Sy[32]{}, Sz[32]{};
            alignas(32) float Sx_f[28]{}, Sy_f[28]{}, Sz_f[28]{};
            alignas(32) float Bx_f[28]{}, By_f[28]{}, Bz_f[28]{};
            alignas(32) float Ox_f[28]{}, Oy_f[28]{}, Oz_f[28]{};
            for (int tk = 0; tk < n_ticks; ++tk) {
                // Micro Attention: 12-register resident Sx/Sy/Sz + single-op vqtbl1q_u8 gauge + 4-wide NEON LLG!
                for (int h = 0; h < H; ++h) {
                    for (int j = 0; j < kNodes; ++j) {
                        const float x = Scur[j * D + 3 * h + 0];
                        const float y = Scur[j * D + 3 * h + 1];
                        const float z = Scur[j * D + 3 * h + 2];
                        Sx_f[j] = x; Sy_f[j] = y; Sz_f[j] = z;
                        Sx[j] = float16_t(x); Sy[j] = float16_t(y); Sz[j] = float16_t(z);
                    }
                    const float16x8_t sx0 = vld1q_f16(Sx + 0),  sx1 = vld1q_f16(Sx + 8),  sx2 = vld1q_f16(Sx + 16), sx3 = vld1q_f16(Sx + 24);
                    const float16x8_t sy0 = vld1q_f16(Sy + 0),  sy1 = vld1q_f16(Sy + 8),  sy2 = vld1q_f16(Sy + 16), sy3 = vld1q_f16(Sy + 24);
                    const float16x8_t sz0 = vld1q_f16(Sz + 0),  sz1 = vld1q_f16(Sz + 8),  sz2 = vld1q_f16(Sz + 16), sz3 = vld1q_f16(Sz + 24);
                    const float* M  = ps.Mqk_log2[h];
                    const float* V  = ps.Vmat[h];
                    alignas(16) float16_t wg_pad[8]{ps.wg_h[h][0], ps.wg_h[h][1], ps.wg_h[h][2], ps.wg_h[h][3], 0, 0, 0, 0};
                    const uint8x16_t vwg_bytes = vld1q_u8(reinterpret_cast<const uint8_t*>(wg_pad));
                    for (int i = 0; i < kNodes; ++i) {
                        const float s0 = Sx_f[i], s1 = Sy_f[i], s2 = Sz_f[i];
                        const float16x8_t vq0 = vdupq_n_f16(float16_t(M[0]*s0 + M[1]*s1 + M[2]*s2));
                        const float16x8_t vq1 = vdupq_n_f16(float16_t(M[3]*s0 + M[4]*s1 + M[5]*s2));
                        const float16x8_t vq2 = vdupq_n_f16(float16_t(M[6]*s0 + M[7]*s1 + M[8]*s2));
                        const float16_t* Ei = ps.Efull_h[h][i];
                        float16x8_t z0 = vld1q_f16(Ei + 0);
                        float16x8_t z1 = vld1q_f16(Ei + 8);
                        float16x8_t z2 = vld1q_f16(Ei + 16);
                        float16x8_t z3 = vld1q_f16(Ei + 24);
                        const uint8_t act = gm_active[i];
                        if (act) {
                            if (act & 1u) z0 = vaddq_f16(z0, vreinterpretq_f16_u8(vqtbl1q_u8(vwg_bytes, gm_tbl[i][0])));
                            if (act & 2u) z1 = vaddq_f16(z1, vreinterpretq_f16_u8(vqtbl1q_u8(vwg_bytes, gm_tbl[i][1])));
                            if (act & 4u) z2 = vaddq_f16(z2, vreinterpretq_f16_u8(vqtbl1q_u8(vwg_bytes, gm_tbl[i][2])));
                            if (act & 8u) z3 = vaddq_f16(z3, vreinterpretq_f16_u8(vqtbl1q_u8(vwg_bytes, gm_tbl[i][3])));
                        }
                        z0 = vfmaq_f16(vfmaq_f16(vfmaq_f16(z0, vq0, sx0), vq1, sy0), vq2, sz0);
                        z1 = vfmaq_f16(vfmaq_f16(vfmaq_f16(z1, vq0, sx1), vq1, sy1), vq2, sz1);
                        z2 = vfmaq_f16(vfmaq_f16(vfmaq_f16(z2, vq0, sx2), vq1, sy2), vq2, sz2);
                        z3 = vfmaq_f16(vfmaq_f16(vfmaq_f16(z3, vq0, sx3), vq1, sy3), vq2, sz3);

                        const float mx = neon_hmax_f16(vmaxq_f16(vmaxq_f16(z0, z1), vmaxq_f16(z2, z3)));
                        const float16x8_t vmx = vdupq_n_f16(float16_t(mx));
                        const float16x8_t w0 = neon_exp2_f16(vsubq_f16(z0, vmx));
                        const float16x8_t w1 = neon_exp2_f16(vsubq_f16(z1, vmx));
                        const float16x8_t w2 = neon_exp2_f16(vsubq_f16(z2, vmx));
                        const float16x8_t w3 = vmulq_f16(neon_exp2_f16(vsubq_f16(z3, vmx)), mask3);

                        const float sm = neon_hsum_f16(vaddq_f16(vaddq_f16(w0, w1), vaddq_f16(w2, w3)));
                        const float inv_sm = 1.0f / sm;
                        const float u0 = inv_sm * neon_hsum_f16(vfmaq_f16(vfmaq_f16(vfmaq_f16(vmulq_f16(w0, sx0), w1, sx1), w2, sx2), w3, sx3));
                        const float u1 = inv_sm * neon_hsum_f16(vfmaq_f16(vfmaq_f16(vfmaq_f16(vmulq_f16(w0, sy0), w1, sy1), w2, sy2), w3, sy3));
                        const float u2 = inv_sm * neon_hsum_f16(vfmaq_f16(vfmaq_f16(vfmaq_f16(vmulq_f16(w0, sz0), w1, sz1), w2, sz2), w3, sz3));

                        Bx_f[i] = V[0]*u0 + V[1]*u1 + V[2]*u2;
                        By_f[i] = V[3]*u0 + V[4]*u1 + V[5]*u2;
                        Bz_f[i] = V[6]*u0 + V[7]*u1 + V[8]*u2;
                    }
                    // Vectorized 4-node-wide NEON LLG (7 vector calls instead of 26 scalar sqrts+divs!)
                    const float c_om = ps.com_a[h], gam = ps.gam_a[h];
                    for (int i = 0; i < 28; i += 4) {
                        float32x4_t o0, o1, o2;
                        neon_llg4(vld1q_f32(Sx_f + i), vld1q_f32(Sy_f + i), vld1q_f32(Sz_f + i),
                                  vld1q_f32(Bx_f + i), vld1q_f32(By_f + i), vld1q_f32(Bz_f + i),
                                  c_om, gam, o0, o1, o2);
                        vst1q_f32(Ox_f + i, o0); vst1q_f32(Oy_f + i, o1); vst1q_f32(Oz_f + i, o2);
                    }
                    for (int i = 0; i < kNodes; ++i) {
                        float* dst = Smid + i * D + 3 * h;
                        float16_t* dh = Smid_h + i * D + 3 * h;
                        dst[0] = Ox_f[i]; dst[1] = Oy_f[i]; dst[2] = Oz_f[i];
                        dh[0] = float16_t(Ox_f[i]); dh[1] = float16_t(Oy_f[i]); dh[2] = float16_t(Oz_f[i]);
                    }
                }

                // Reaction MLP + Mix LLG: Transposed FP16 NEON (ZERO horizontal sums!) + 4-head NEON LLG!
                const float16x8_t vbup0 = vld1q_f16(ps.bup_h + 0),  vbup1 = vld1q_f16(ps.bup_h + 8),  vbup2 = vld1q_f16(ps.bup_h + 16);
                const float16x8_t vbup3 = vld1q_f16(ps.bup_h + 24), vbup4 = vld1q_f16(ps.bup_h + 32), vbup5 = vld1q_f16(ps.bup_h + 40);
                const float16x8_t vbdn0 = vld1q_f16(ps.bdn_h + 0),  vbdn1 = vld1q_f16(ps.bdn_h + 8);
                const float16x8_t vbout0 = vld1q_f16(ps.bout_h + 0),  vbout1 = vld1q_f16(ps.bout_h + 8),  vbout2 = vld1q_f16(ps.bout_h + 16);
                const float16x8_t vbout3 = vld1q_f16(ps.bout_h + 24), vbout4 = vld1q_f16(ps.bout_h + 32), vbout5 = vld1q_f16(ps.bout_h + 40);
                const float16x8_t vbout6 = vld1q_f16(ps.bout_h + 48), vbout7 = vld1q_f16(ps.bout_h + 56), vbout8 = vld1q_f16(ps.bout_h + 64);

                alignas(32) float16_t ax_h[16], hid_h[48], dn_h[16];
                alignas(32) float B_f[D];
                for (int i = 0; i < kNodes; ++i) {
                    const float16_t* smi = Smid_h + i * D;
                    float16x8_t a0 = ax_s0_0[i], a1 = ax_s0_1[i];
                    for (int d = 0; d < D; ++d) {
                        const float16x8_t vd = vdupq_n_f16(smi[d]);
                        a0 = vfmaq_f16(a0, vd, vld1q_f16(ps.pin_mid_T_h[d] + 0));
                        a1 = vfmaq_f16(a1, vd, vld1q_f16(ps.pin_mid_T_h[d] + 8));
                    }
                    vst1q_f16(ax_h + 0, a0); vst1q_f16(ax_h + 8, a1);

                    float16x8_t h0 = vbup0, h1 = vbup1, h2 = vbup2, h3 = vbup3, h4 = vbup4, h5 = vbup5;
                    for (int r = 0; r < 16; ++r) {
                        const float16x8_t vr = vdupq_n_f16(ax_h[r]);
                        const float16_t* w = ps.wup_T_h[r];
                        h0 = vfmaq_f16(h0, vr, vld1q_f16(w + 0));  h1 = vfmaq_f16(h1, vr, vld1q_f16(w + 8));  h2 = vfmaq_f16(h2, vr, vld1q_f16(w + 16));
                        h3 = vfmaq_f16(h3, vr, vld1q_f16(w + 24)); h4 = vfmaq_f16(h4, vr, vld1q_f16(w + 32)); h5 = vfmaq_f16(h5, vr, vld1q_f16(w + 40));
                    }
                    vst1q_f16(hid_h + 0,  neon_silu_f16(h0)); vst1q_f16(hid_h + 8,  neon_silu_f16(h1)); vst1q_f16(hid_h + 16, neon_silu_f16(h2));
                    vst1q_f16(hid_h + 24, neon_silu_f16(h3)); vst1q_f16(hid_h + 32, neon_silu_f16(h4)); vst1q_f16(hid_h + 40, neon_silu_f16(h5));

                    float16x8_t d0 = vaddq_f16(a0, vbdn0), d1 = vaddq_f16(a1, vbdn1);
                    for (int k = 0; k < 48; ++k) {
                        const float16x8_t vk = vdupq_n_f16(hid_h[k]);
                        d0 = vfmaq_f16(d0, vk, vld1q_f16(ps.wdn_T_h[k] + 0));
                        d1 = vfmaq_f16(d1, vk, vld1q_f16(ps.wdn_T_h[k] + 8));
                    }
                    vst1q_f16(dn_h + 0, d0); vst1q_f16(dn_h + 8, d1);

                    float16x8_t b0 = vbout0, b1 = vbout1, b2 = vbout2, b3 = vbout3, b4 = vbout4, b5 = vbout5, b6 = vbout6, b7 = vbout7, b8 = vbout8;
                    for (int r = 0; r < 16; ++r) {
                        const float16x8_t vr = vdupq_n_f16(dn_h[r]);
                        const float16_t* w = ps.qout_T_h[r];
                        b0 = vfmaq_f16(b0, vr, vld1q_f16(w + 0));  b1 = vfmaq_f16(b1, vr, vld1q_f16(w + 8));  b2 = vfmaq_f16(b2, vr, vld1q_f16(w + 16));
                        b3 = vfmaq_f16(b3, vr, vld1q_f16(w + 24)); b4 = vfmaq_f16(b4, vr, vld1q_f16(w + 32)); b5 = vfmaq_f16(b5, vr, vld1q_f16(w + 40));
                        b6 = vfmaq_f16(b6, vr, vld1q_f16(w + 48)); b7 = vfmaq_f16(b7, vr, vld1q_f16(w + 56)); b8 = vfmaq_f16(b8, vr, vld1q_f16(w + 64));
                    }
                    vst1q_f32(B_f + 0,  vcvt_f32_f16(vget_low_f16(b0))); vst1q_f32(B_f + 4,  vcvt_f32_f16(vget_high_f16(b0)));
                    vst1q_f32(B_f + 8,  vcvt_f32_f16(vget_low_f16(b1))); vst1q_f32(B_f + 12, vcvt_f32_f16(vget_high_f16(b1)));
                    vst1q_f32(B_f + 16, vcvt_f32_f16(vget_low_f16(b2))); vst1q_f32(B_f + 20, vcvt_f32_f16(vget_high_f16(b2)));
                    vst1q_f32(B_f + 24, vcvt_f32_f16(vget_low_f16(b3))); vst1q_f32(B_f + 28, vcvt_f32_f16(vget_high_f16(b3)));
                    vst1q_f32(B_f + 32, vcvt_f32_f16(vget_low_f16(b4))); vst1q_f32(B_f + 36, vcvt_f32_f16(vget_high_f16(b4)));
                    vst1q_f32(B_f + 40, vcvt_f32_f16(vget_low_f16(b5))); vst1q_f32(B_f + 44, vcvt_f32_f16(vget_high_f16(b5)));
                    vst1q_f32(B_f + 48, vcvt_f32_f16(vget_low_f16(b6))); vst1q_f32(B_f + 52, vcvt_f32_f16(vget_high_f16(b6)));
                    vst1q_f32(B_f + 56, vcvt_f32_f16(vget_low_f16(b7))); vst1q_f32(B_f + 60, vcvt_f32_f16(vget_high_f16(b7)));
                    vst1q_f32(B_f + 64, vcvt_f32_f16(vget_low_f16(b8))); vst1q_f32(B_f + 68, vcvt_f32_f16(vget_high_f16(b8)));

                    for (int h = 0; h < H; h += 4) {
                        const float32x4x3_t sv = vld3q_f32(Smid + i * D + 3 * h);
                        const float32x4x3_t bv = vld3q_f32(B_f + 3 * h);
                        float32x4x3_t ov;
                        neon_llg4_v(sv.val[0], sv.val[1], sv.val[2],
                                    bv.val[0], bv.val[1], bv.val[2],
                                    vld1q_f32(ps.com_m + h), vld1q_f32(ps.gam_m + h),
                                    ov.val[0], ov.val[1], ov.val[2]);
                        vst3q_f32(Scur + i * D + 3 * h, ov);
                    }
                }
            }
        };

        run_stage_f16(0, sp.K1);

        // 2. Kadanoff V-Cycle (26 -> 8 -> 26)
        if (sp.K1 > 0 && sp.K2 > 0) {
            alignas(32) float M_vc[kVcNodes * D]{};
            for (int r = 0; r < kNumRegs; ++r) {
                const float inv_l = 1.0f / float(G.reg_len[r]);
                for (int t = 0; t < G.reg_len[r]; ++t) {
                    const int sq = G.reg_sq[r][t], sl = G.reg_slot[r][t];
                    for (int h = 0; h < H; ++h) {
                        const float* R = (sl < kVcUntied) ? Rmat_vc[sl][h] : Rmat[sl][h];
                        const float* s = Scur + sq * D + 3 * h;
                        float* dst = M_vc + r * D + 3 * h;
                        dst[0] += inv_l * (R[0]*s[0] + R[1]*s[1] + R[2]*s[2]);
                        dst[1] += inv_l * (R[3]*s[0] + R[4]*s[1] + R[5]*s[2]);
                        dst[2] += inv_l * (R[6]*s[0] + R[7]*s[1] + R[8]*s[2]);
                    }
                }
            }
            int nb = 0;
            for (int i = 1; i <= 24; ++i) {
                if (board[i] == 1 || board[i] == -1) {
                    ++nb;
                    for (int d = 0; d < D; ++d) M_vc[6 * D + d] += Scur[i * D + d];
                }
            }
            if (nb > 0) {
                const float ib = 1.0f / float(nb);
                for (int d = 0; d < D; ++d) M_vc[6 * D + d] *= ib;
            }
            for (int i = 0; i < kNodes; ++i)
                for (int d = 0; d < D; ++d) M_vc[7 * D + d] += Scur[i * D + d] * (1.0f / float(kNodes));

            const float* wvc = P.data() + sp.off_wvc;
            for (int i = 0; i < kNodes; ++i) {
                for (int h = 0; h < H; ++h) {
                    float B[3]{};
                    for (int c = 0; c < kVcChans; ++c) {
                        const float wc = wvc[h * kVcChans + c];
                        const int i0 = G.vc_idx[i][c][0], i1 = G.vc_idx[i][c][1];
                        const float w0 = G.vc_wt[i][c][0], w1 = G.vc_wt[i][c][1];
                        for (int q = 0; q < 3; ++q)
                            B[q] += wc * (w0 * M_vc[i0 * D + 3 * h + q] + w1 * M_vc[i1 * D + 3 * h + q]);
                    }
                    math_detail::S2LlgFwd(&Scur[i * D + 3 * h], B, com_vc[h], gam_vc[h], &Smid[i * D + 3 * h]);
                }
            }
            std::memcpy(Scur, Smid, sizeof(Scur));
        }

        run_stage_f16(1, sp.K2);

        // 3. Final Kadanoff Restriction + Coherence Norms
        alignas(32) float M_raw[kNumRegs * D]{};
        alignas(32) float M_glb[D]{};
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) M_glb[d] += Scur[i * D + d] * (1.0f / float(kNodes));
        for (int r = 0; r < kNumRegs; ++r) {
            const float inv_l = 1.0f / float(G.reg_len[r]);
            for (int t = 0; t < G.reg_len[r]; ++t) {
                const int sq = G.reg_sq[r][t], sl = G.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const float* R = Rmat[sl][h];
                    const float* s = Scur + sq * D + 3 * h;
                    float* dst = M_raw + r * D + 3 * h;
                    dst[0] += inv_l * (R[0]*s[0] + R[1]*s[1] + R[2]*s[2]);
                    dst[1] += inv_l * (R[3]*s[0] + R[4]*s[1] + R[5]*s[2]);
                    dst[2] += inv_l * (R[6]*s[0] + R[7]*s[1] + R[8]*s[2]);
                }
            }
        }
        float M_norm[16]{};
        const int gsize = H / sp.mnorm_grp;
        for (int g = 0; g < sp.mnorm_grp; ++g) {
            for (int r = 0; r < 4; ++r) {
                float acc = 0.0f;
                for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                    const float* m = M_raw + r * D + 3 * h;
                    acc += std::sqrt(m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + 1e-8f);
                }
                M_norm[g * 4 + r] = acc / float(gsize);
            }
        }

        // 4. 6-Region Front Macro-Spinor PDE (FP16 NEON MLP)
        alignas(32) float M0[kNumRegs * D], Mcur[kNumRegs * D], Mmid[kNumRegs * D];
        alignas(32) float16_t M0_h[kNumRegs * D], Mmid_h[kNumRegs * D];
        for (int r = 0; r < kNumRegs; ++r) {
            for (int h = 0; h < H; ++h) {
                float x[3];
                for (int q = 0; q < 3; ++q) x[q] = M_raw[r * D + 3 * h + q] + P[size_t(sp.off_m_tbias + r * D + 3 * h + q)];
                const float inv = 1.0f / std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + 1e-12f);
                for (int q = 0; q < 3; ++q) {
                    M0[r * D + 3 * h + q] = x[q] * inv;
                    M0_h[r * D + 3 * h + q] = float16_t(M0[r * D + 3 * h + q]);
                }
            }
        }
        std::memcpy(Mcur, M0, sizeof(M0));

        alignas(32) float16_t ax_phi_h[16]{};
        for (int r = 0; r < sp.R_ax_m; ++r) {
            ax_phi_h[r] = float16_t(neon_dot_f32(P.data() + sp.off_m_pphi + r * kPhaseDim, l0.phi, kPhaseDim));
        }
        const float16x8_t vaphi0 = vld1q_f16(ax_phi_h + 0), vaphi1 = vld1q_f16(ax_phi_h + 8);
        const float16x8_t vmbup0 = vld1q_f16(m_bup_h + 0), vmbup1 = vld1q_f16(m_bup_h + 8), vmbup2 = vld1q_f16(m_bup_h + 16), vmbup3 = vld1q_f16(m_bup_h + 24);
        const float16x8_t vmbdn0 = vld1q_f16(m_bdn_h + 0), vmbdn1 = vld1q_f16(m_bdn_h + 8);
        const float16x8_t vmbout0 = vld1q_f16(m_bout_h + 0),  vmbout1 = vld1q_f16(m_bout_h + 8),  vmbout2 = vld1q_f16(m_bout_h + 16);
        const float16x8_t vmbout3 = vld1q_f16(m_bout_h + 24), vmbout4 = vld1q_f16(m_bout_h + 32), vmbout5 = vld1q_f16(m_bout_h + 40);
        const float16x8_t vmbout6 = vld1q_f16(m_bout_h + 48), vmbout7 = vld1q_f16(m_bout_h + 56), vmbout8 = vld1q_f16(m_bout_h + 64);

        for (int km = 0; km < sp.Km; ++km) {
            for (int h = 0; h < H; ++h) {
                const float* M = m_Mqk_log2[h];
                const float* V = m_Vmat[h];
                const float* E = m_Emac_log2[h];
                for (int i = 0; i < kNumRegs; ++i) {
                    const float* si = Mcur + i * D + 3 * h;
                    const float q0 = M[0]*si[0] + M[1]*si[1] + M[2]*si[2];
                    const float q1 = M[3]*si[0] + M[4]*si[1] + M[5]*si[2];
                    const float q2 = M[6]*si[0] + M[7]*si[1] + M[8]*si[2];
                    float z[kNumRegs], mx = -1e30f;
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float* sj = Mcur + j * D + 3 * h;
                        z[j] = q0*sj[0] + q1*sj[1] + q2*sj[2] + E[i * kNumRegs + j];
                        if (z[j] > mx) mx = z[j];
                    }
                    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float w = std::exp2(z[j] - mx);
                        sm += w;
                        const float* sj = Mcur + j * D + 3 * h;
                        u0 += w * sj[0]; u1 += w * sj[1]; u2 += w * sj[2];
                    }
                    const float inv_sm = 1.0f / sm;
                    u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
                    const float B[3] = {
                        V[0]*u0 + V[1]*u1 + V[2]*u2,
                        V[3]*u0 + V[4]*u1 + V[5]*u2,
                        V[6]*u0 + V[7]*u1 + V[8]*u2
                    };
                    float* dst = Mmid + i * D + 3 * h;
                    math_detail::S2LlgFwd(si, B, m_com_a[h], m_gam_a[h], dst);
                    Mmid_h[i * D + 3 * h + 0] = float16_t(dst[0]);
                    Mmid_h[i * D + 3 * h + 1] = float16_t(dst[1]);
                    Mmid_h[i * D + 3 * h + 2] = float16_t(dst[2]);
                }
            }
            alignas(32) float16_t ax_h[16], hid_h[32], dn_h[16];
            alignas(32) float B_f[D];
            for (int i = 0; i < kNumRegs; ++i) {
                const float16_t* mm = Mmid_h + i * D;
                const float16_t* m0 = M0_h + i * D;
                float16x8_t a0 = vaphi0, a1 = vaphi1;
                for (int d = 0; d < D; ++d) {
                    const float16x8_t vm = vdupq_n_f16(mm[d]), v0 = vdupq_n_f16(m0[d]);
                    a0 = vfmaq_f16(vfmaq_f16(a0, vm, vld1q_f16(m_pin_mid_T_h[d] + 0)), v0, vld1q_f16(m_pin_s0_T_h[d] + 0));
                    a1 = vfmaq_f16(vfmaq_f16(a1, vm, vld1q_f16(m_pin_mid_T_h[d] + 8)), v0, vld1q_f16(m_pin_s0_T_h[d] + 8));
                }
                vst1q_f16(ax_h + 0, a0); vst1q_f16(ax_h + 8, a1);

                float16x8_t h0 = vmbup0, h1 = vmbup1, h2 = vmbup2, h3 = vmbup3;
                for (int r = 0; r < 12; ++r) {
                    const float16x8_t vr = vdupq_n_f16(ax_h[r]);
                    const float16_t* w = m_wup_T_h[r];
                    h0 = vfmaq_f16(h0, vr, vld1q_f16(w + 0));  h1 = vfmaq_f16(h1, vr, vld1q_f16(w + 8));
                    h2 = vfmaq_f16(h2, vr, vld1q_f16(w + 16)); h3 = vfmaq_f16(h3, vr, vld1q_f16(w + 24));
                }
                vst1q_f16(hid_h + 0,  neon_silu_f16(h0)); vst1q_f16(hid_h + 8,  neon_silu_f16(h1));
                vst1q_f16(hid_h + 16, neon_silu_f16(h2)); vst1q_f16(hid_h + 24, neon_silu_f16(h3));

                float16x8_t d0 = vaddq_f16(a0, vmbdn0), d1 = vaddq_f16(a1, vmbdn1);
                for (int k = 0; k < 32; ++k) {
                    const float16x8_t vk = vdupq_n_f16(hid_h[k]);
                    d0 = vfmaq_f16(d0, vk, vld1q_f16(m_wdn_T_h[k] + 0));
                    d1 = vfmaq_f16(d1, vk, vld1q_f16(m_wdn_T_h[k] + 8));
                }
                vst1q_f16(dn_h + 0, d0); vst1q_f16(dn_h + 8, d1);

                float16x8_t b0 = vmbout0, b1 = vmbout1, b2 = vmbout2, b3 = vmbout3, b4 = vmbout4, b5 = vmbout5, b6 = vmbout6, b7 = vmbout7, b8 = vmbout8;
                for (int r = 0; r < 12; ++r) {
                    const float16x8_t vr = vdupq_n_f16(dn_h[r]);
                    const float16_t* w = m_qout_T_h[r];
                    b0 = vfmaq_f16(b0, vr, vld1q_f16(w + 0));  b1 = vfmaq_f16(b1, vr, vld1q_f16(w + 8));  b2 = vfmaq_f16(b2, vr, vld1q_f16(w + 16));
                    b3 = vfmaq_f16(b3, vr, vld1q_f16(w + 24)); b4 = vfmaq_f16(b4, vr, vld1q_f16(w + 32)); b5 = vfmaq_f16(b5, vr, vld1q_f16(w + 40));
                    b6 = vfmaq_f16(b6, vr, vld1q_f16(w + 48)); b7 = vfmaq_f16(b7, vr, vld1q_f16(w + 56)); b8 = vfmaq_f16(b8, vr, vld1q_f16(w + 64));
                }
                vst1q_f32(B_f + 0,  vcvt_f32_f16(vget_low_f16(b0))); vst1q_f32(B_f + 4,  vcvt_f32_f16(vget_high_f16(b0)));
                vst1q_f32(B_f + 8,  vcvt_f32_f16(vget_low_f16(b1))); vst1q_f32(B_f + 12, vcvt_f32_f16(vget_high_f16(b1)));
                vst1q_f32(B_f + 16, vcvt_f32_f16(vget_low_f16(b2))); vst1q_f32(B_f + 20, vcvt_f32_f16(vget_high_f16(b2)));
                vst1q_f32(B_f + 24, vcvt_f32_f16(vget_low_f16(b3))); vst1q_f32(B_f + 28, vcvt_f32_f16(vget_high_f16(b3)));
                vst1q_f32(B_f + 32, vcvt_f32_f16(vget_low_f16(b4))); vst1q_f32(B_f + 36, vcvt_f32_f16(vget_high_f16(b4)));
                vst1q_f32(B_f + 40, vcvt_f32_f16(vget_low_f16(b5))); vst1q_f32(B_f + 44, vcvt_f32_f16(vget_high_f16(b5)));
                vst1q_f32(B_f + 48, vcvt_f32_f16(vget_low_f16(b6))); vst1q_f32(B_f + 52, vcvt_f32_f16(vget_high_f16(b6)));
                vst1q_f32(B_f + 56, vcvt_f32_f16(vget_low_f16(b7))); vst1q_f32(B_f + 60, vcvt_f32_f16(vget_high_f16(b7)));
                vst1q_f32(B_f + 64, vcvt_f32_f16(vget_low_f16(b8))); vst1q_f32(B_f + 68, vcvt_f32_f16(vget_high_f16(b8)));
                for (int h = 0; h < H; ++h) {
                    math_detail::S2LlgFwd(&Mmid[i * D + 3 * h], &B_f[3 * h], m_com_m[h], m_gam_m[h], &Mcur[i * D + 3 * h]);
                }
            }
        }

        // 5. High-Precision FP32 NEON Readout
        alignas(32) float zval[608]{};
        for (int r = 0; r < kNumRegs; ++r) std::memcpy(zval + r * D, Mcur + r * D, size_t(D) * sizeof(float));
        std::memcpy(zval + kNumRegs * D, M_glb, size_t(D) * sizeof(float));
        for (int d = 0; d < D; ++d) {
            const float mu = 0.25f * (Mcur[0*D+d] + Mcur[1*D+d] + Mcur[2*D+d] + Mcur[3*D+d]);
            float v2 = 0.0f;
            for (int r = 0; r < 4; ++r) { const float df_v = Mcur[r*D+d] - mu; v2 += df_v * df_v; }
            zval[(kNumRegs + 1) * D + d] = std::sqrt(0.25f * v2 + 1e-6f);
        }
        std::memcpy(zval + (kNumRegs + 2) * D, M_norm, size_t(sp.mnorm_dim) * sizeof(float));

        float u_ro[32], h_ro[32], lg6[6], craw[4];
        for (int r = 0; r < sp.R_ro; ++r) {
            const float acc = neon_dot_f32(P.data() + sp.off_V_ro + r * sp.val_feat, zval, sp.val_feat);
            u_ro[r] = acc;
            const float fg = neon_dot_f32(P.data() + sp.off_W_fg + r * kPhaseDim, l0.phi, kPhaseDim);
            const float fb = neon_dot_f32(P.data() + sp.off_W_fb + r * kPhaseDim, l0.phi, kPhaseDim);
            const float zf = (1.0f + std::tanh(fg)) * acc + fb;
            h_ro[r] = zf / (1.0f + std::exp2(-zf * kLog2E));
        }
        for (int c = 0; c < 6; ++c) {
            float acc = P[size_t(sp.off_b_p + c)] + neon_dot_f32(P.data() + sp.off_W_pphi + c * kPhaseDim, l0.phi, kPhaseDim);
            const float* wl = P.data() + sp.off_W_plin + c * sp.R_ro;
            const float* wr = P.data() + sp.off_W_pres + c * sp.R_ro;
            for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_ro[r] + wr[r] * h_ro[r];
            lg6[c] = acc;
        }
        for (int c = 0; c < 4; ++c) {
            float acc = P[size_t(sp.off_b_c + c)] + neon_dot_f32(P.data() + sp.off_W_cphi + c * kPhaseDim, l0.phi, kPhaseDim);
            const float* wl = P.data() + sp.off_W_clin + c * sp.R_ro;
            const float* wr = P.data() + sp.off_W_cres + c * sp.R_ro;
            for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_ro[r] + wr[r] * h_ro[r];
            craw[c] = acc;
        }

        BgEval out{};
        float p6[6];
        math_detail::ComputeReadoutOutputs(lg6, l0.outcome_mask, craw, p6, out.probs, out.cf, out.cl_equity);
        return out;
    }
#endif

    // 4-Board-Wide Lockstep ARM64 NEON Microkernel (4x Shared Weight Loads, 0 Horizontal Reductions!)
    void EvalNeural4(const Board* b4[4], BgEval out4[4]) const {
#ifndef CIRNO_ARM_NEON
        for (int k = 0; k < 4; ++k) out4[k] = EvalNeural(*b4[k]);
#else
        const auto& G = GeoTables();
        const int H = sp.H, D = sp.D;
        Layer0BgOut l0[4];
        for (int k = 0; k < 4; ++k) RunLayer0Bg(*b4[k], l0[k]);

        auto load4_f = [](float a, float b, float c, float d) -> float32x4_t {
            return (float32x4_t){a, b, c, d};
        };

        // 4-board-interleaved tensors: each float32x4_t holds [board0, board1, board2, board3]
        alignas(32) float32x4_t S0[kNodes * kMaxD];
        alignas(32) float32x4_t Scur[kNodes * kMaxD];
        alignas(32) float32x4_t Smid[kNodes * kMaxD];
        const float32x4_t veps12 = vdupq_n_f32(1e-12f);

        // 1. S^2 Embedding (4 boards simultaneously)
        const float* pos_w = P.data() + sp.off_pos_emb;
        const float* hop_w = P.data() + sp.off_hopf_w;
        for (int i = 0; i < kNodes; ++i) {
            float32x4_t* dst = S0 + i * D;
            for (int d = 0; d < D; ++d) dst[d] = vdupq_n_f32(pos_w[i * D + d]);
            for (int k = 0; k < kHopfFeats; ++k) {
                const float f0 = l0[0].df[i * kHopfFeats + k];
                const float f1 = l0[1].df[i * kHopfFeats + k];
                const float f2 = l0[2].df[i * kHopfFeats + k];
                const float f3 = l0[3].df[i * kHopfFeats + k];
                if (f0 == 0.0f && f1 == 0.0f && f2 == 0.0f && f3 == 0.0f) continue;
                const float32x4_t fv = load4_f(f0, f1, f2, f3);
                const float* hw = hop_w + k * D;
                for (int d = 0; d < D; ++d) dst[d] = vfmaq_f32(dst[d], fv, vdupq_n_f32(hw[d]));
            }
            for (int h = 0; h < H; ++h) {
                float32x4_t* s = dst + 3 * h;
                const float32x4_t n2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(veps12, s[0], s[0]), s[1], s[1]), s[2], s[2]);
                const float32x4_t inv = neon_rsqrt_f32(n2);
                s[0] = vmulq_f32(s[0], inv); s[1] = vmulq_f32(s[1], inv); s[2] = vmulq_f32(s[2], inv);
            }
        }
        std::memcpy(Scur, S0, size_t(kNodes * D) * sizeof(float32x4_t));

        // Helper: 4-row-unrolled 4-board-wide MatVec (100% shared weights, 0 horizontal sums!)
        auto matvec4 = [](const float* W, int M, int K, const float32x4_t* x,
                          const float32x4_t* bias_v, const float* bias_s, float32x4_t* y) {
            int r = 0;
            for (; r + 4 <= M; r += 4) {
                float32x4_t a0 = bias_v ? bias_v[r+0] : (bias_s ? vdupq_n_f32(bias_s[r+0]) : vdupq_n_f32(0.0f));
                float32x4_t a1 = bias_v ? bias_v[r+1] : (bias_s ? vdupq_n_f32(bias_s[r+1]) : vdupq_n_f32(0.0f));
                float32x4_t a2 = bias_v ? bias_v[r+2] : (bias_s ? vdupq_n_f32(bias_s[r+2]) : vdupq_n_f32(0.0f));
                float32x4_t a3 = bias_v ? bias_v[r+3] : (bias_s ? vdupq_n_f32(bias_s[r+3]) : vdupq_n_f32(0.0f));
                const float* w0 = W + (r + 0) * K;
                const float* w1 = W + (r + 1) * K;
                const float* w2 = W + (r + 2) * K;
                const float* w3 = W + (r + 3) * K;
                for (int k = 0; k < K; ++k) {
                    const float32x4_t xk = x[k];
                    a0 = vfmaq_f32(a0, vdupq_n_f32(w0[k]), xk);
                    a1 = vfmaq_f32(a1, vdupq_n_f32(w1[k]), xk);
                    a2 = vfmaq_f32(a2, vdupq_n_f32(w2[k]), xk);
                    a3 = vfmaq_f32(a3, vdupq_n_f32(w3[k]), xk);
                }
                y[r+0] = a0; y[r+1] = a1; y[r+2] = a2; y[r+3] = a3;
            }
            for (; r < M; ++r) {
                float32x4_t a = bias_v ? bias_v[r] : (bias_s ? vdupq_n_f32(bias_s[r]) : vdupq_n_f32(0.0f));
                const float* wr = W + r * K;
                for (int k = 0; k < K; ++k) a = vfmaq_f32(a, vdupq_n_f32(wr[k]), x[k]);
                y[r] = a;
            }
        };

        auto run_stage4 = [&](int s_idx, int n_ticks) {
            if (n_ticks <= 0) return;
            const auto& b  = sp.blk[s_idx];
            const auto& ps = st[s_idx];
            const float* wup  = P.data() + b.W_up;
            const float* bup  = P.data() + b.b_up;
            const float* wdn  = P.data() + b.W_dn;
            const float* bdn  = P.data() + b.b_dn;
            const float* qout = P.data() + b.Q_out;
            const float* bout = P.data() + b.b_out;

            // Hoist S0 @ pin_s0^T once per stage!
            alignas(32) float32x4_t ax_s0[kNodes * 16];
            for (int i = 0; i < kNodes; ++i) {
                matvec4(ps.pin_s0.data(), sp.R_ax, D, S0 + i * D, nullptr, nullptr, ax_s0 + i * sp.R_ax);
            }

            alignas(32) float32x4_t Sx[kNodes], Sy[kNodes], Sz[kNodes], z[kNodes];
            const float32x4_t vone = vdupq_n_f32(1.0f);
            const float32x4_t vml2 = vdupq_n_f32(-kLog2E);

            for (int tk = 0; tk < n_ticks; ++tk) {
                // Attention (4 boards lockstep, 100% shared M, E, V!)
                for (int h = 0; h < H; ++h) {
                    for (int j = 0; j < kNodes; ++j) {
                        Sx[j] = Scur[j * D + 3 * h + 0];
                        Sy[j] = Scur[j * D + 3 * h + 1];
                        Sz[j] = Scur[j * D + 3 * h + 2];
                    }
                    const float* M  = ps.Mqk_log2[h];
                    const float* V  = ps.Vmat[h];
                    const float* E  = ps.Efull_log2[h];
                    const float* wg = ps.wg_log2[h];
                    const float32x4_t m0 = vdupq_n_f32(M[0]), m1 = vdupq_n_f32(M[1]), m2 = vdupq_n_f32(M[2]);
                    const float32x4_t m3 = vdupq_n_f32(M[3]), m4 = vdupq_n_f32(M[4]), m5 = vdupq_n_f32(M[5]);
                    const float32x4_t m6 = vdupq_n_f32(M[6]), m7 = vdupq_n_f32(M[7]), m8 = vdupq_n_f32(M[8]);
                    const float32x4_t v0 = vdupq_n_f32(V[0]), v1 = vdupq_n_f32(V[1]), v2 = vdupq_n_f32(V[2]);
                    const float32x4_t v3 = vdupq_n_f32(V[3]), v4 = vdupq_n_f32(V[4]), v5 = vdupq_n_f32(V[5]);
                    const float32x4_t v6 = vdupq_n_f32(V[6]), v7 = vdupq_n_f32(V[7]), v8 = vdupq_n_f32(V[8]);
                    for (int i = 0; i < kNodes; ++i) {
                        const float32x4_t s0 = Sx[i], s1 = Sy[i], s2 = Sz[i];
                        const float32x4_t q0 = vfmaq_f32(vfmaq_f32(vmulq_f32(m0, s0), m1, s1), m2, s2);
                        const float32x4_t q1 = vfmaq_f32(vfmaq_f32(vmulq_f32(m3, s0), m4, s1), m5, s2);
                        const float32x4_t q2 = vfmaq_f32(vfmaq_f32(vmulq_f32(m6, s0), m7, s1), m8, s2);
                        const float* Ei = E + i * kNodes;
                        const uint64_t g0 = l0[0].gmask[i], g1 = l0[1].gmask[i], g2 = l0[2].gmask[i], g3 = l0[3].gmask[i];
                        float32x4_t mx = vdupq_n_f32(-1e30f);
                        for (int j = 0; j < kNodes; ++j) {
                            const int sh = 2 * j;
                            float32x4_t vz = vaddq_f32(vdupq_n_f32(Ei[j]),
                                load4_f(wg[(g0 >> sh) & 3ULL], wg[(g1 >> sh) & 3ULL],
                                        wg[(g2 >> sh) & 3ULL], wg[(g3 >> sh) & 3ULL]));
                            vz = vfmaq_f32(vz, q0, Sx[j]);
                            vz = vfmaq_f32(vz, q1, Sy[j]);
                            vz = vfmaq_f32(vz, q2, Sz[j]);
                            z[j] = vz;
                            mx = vmaxq_f32(mx, vz);
                        }
                        float32x4_t sm = vdupq_n_f32(0.0f);
                        float32x4_t u0 = vdupq_n_f32(0.0f), u1 = vdupq_n_f32(0.0f), u2 = vdupq_n_f32(0.0f);
                        for (int j = 0; j < kNodes; ++j) {
                            const float32x4_t w = neon_exp2_f32(vsubq_f32(z[j], mx));
                            sm = vaddq_f32(sm, w);
                            u0 = vfmaq_f32(u0, w, Sx[j]);
                            u1 = vfmaq_f32(u1, w, Sy[j]);
                            u2 = vfmaq_f32(u2, w, Sz[j]);
                        }
                        const float32x4_t inv_sm = vdivq_f32(vone, sm);
                        u0 = vmulq_f32(u0, inv_sm); u1 = vmulq_f32(u1, inv_sm); u2 = vmulq_f32(u2, inv_sm);
                        const float32x4_t b0 = vfmaq_f32(vfmaq_f32(vmulq_f32(v0, u0), v1, u1), v2, u2);
                        const float32x4_t b1 = vfmaq_f32(vfmaq_f32(vmulq_f32(v3, u0), v4, u1), v5, u2);
                        const float32x4_t b2 = vfmaq_f32(vfmaq_f32(vmulq_f32(v6, u0), v7, u1), v8, u2);
                        neon_llg4(s0, s1, s2, b0, b1, b2, ps.com_a[h], ps.gam_a[h],
                                  Smid[i * D + 3 * h + 0], Smid[i * D + 3 * h + 1], Smid[i * D + 3 * h + 2]);
                    }
                }
                // Reaction MLP + Mix LLG (4 boards lockstep!)
                alignas(32) float32x4_t ax[16], hid[48], dn[16], Bvec[kMaxD];
                for (int i = 0; i < kNodes; ++i) {
                    matvec4(ps.pin_mid.data(), sp.R_ax, D, Smid + i * D, ax_s0 + i * sp.R_ax, nullptr, ax);
                    matvec4(wup, sp.d_hid, sp.R_ax, ax, nullptr, bup, hid);
                    for (int k = 0; k < sp.d_hid; ++k) {
                        hid[k] = vdivq_f32(hid[k], vaddq_f32(vone, neon_exp2_f32(vmulq_f32(hid[k], vml2))));
                    }
                    matvec4(wdn, sp.R_ax, sp.d_hid, hid, ax, nullptr, dn);
                    for (int r = 0; r < sp.R_ax; ++r) dn[r] = vaddq_f32(dn[r], vdupq_n_f32(bdn[r]));
                    matvec4(qout, D, sp.R_ax, dn, nullptr, bout, Bvec);
                    for (int h = 0; h < H; ++h) {
                        neon_llg4(Smid[i*D+3*h+0], Smid[i*D+3*h+1], Smid[i*D+3*h+2],
                                  Bvec[3*h+0], Bvec[3*h+1], Bvec[3*h+2],
                                  ps.com_m[h], ps.gam_m[h],
                                  Scur[i*D+3*h+0], Scur[i*D+3*h+1], Scur[i*D+3*h+2]);
                    }
                }
            }
        };

        run_stage4(0, sp.K1);

        // 2. Kadanoff V-Cycle (4 boards lockstep)
        if (sp.K1 > 0 && sp.K2 > 0) {
            alignas(32) float32x4_t M_vc[kVcNodes * kMaxD];
            std::memset(M_vc, 0, sizeof(M_vc));
            for (int r = 0; r < kNumRegs; ++r) {
                const float32x4_t inv_l = vdupq_n_f32(1.0f / float(G.reg_len[r]));
                for (int t = 0; t < G.reg_len[r]; ++t) {
                    const int sq = G.reg_sq[r][t], sl = G.reg_slot[r][t];
                    for (int h = 0; h < H; ++h) {
                        const float* R = (sl < kVcUntied) ? Rmat_vc[sl][h] : Rmat[sl][h];
                        const float32x4_t s0 = Scur[sq*D+3*h+0], s1 = Scur[sq*D+3*h+1], s2 = Scur[sq*D+3*h+2];
                        float32x4_t* dst = M_vc + r * D + 3 * h;
                        dst[0] = vfmaq_f32(dst[0], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[0]), s0), vdupq_n_f32(R[1]), s1), vdupq_n_f32(R[2]), s2));
                        dst[1] = vfmaq_f32(dst[1], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[3]), s0), vdupq_n_f32(R[4]), s1), vdupq_n_f32(R[5]), s2));
                        dst[2] = vfmaq_f32(dst[2], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[6]), s0), vdupq_n_f32(R[7]), s1), vdupq_n_f32(R[8]), s2));
                    }
                }
            }
            int nb[4]{};
            for (int k = 0; k < 4; ++k)
                for (int i = 1; i <= 24; ++i)
                    if ((*b4[k])[i] == 1 || (*b4[k])[i] == -1) ++nb[k];
            const float ib[4] = {nb[0] ? 1.f/nb[0] : 0.f, nb[1] ? 1.f/nb[1] : 0.f, nb[2] ? 1.f/nb[2] : 0.f, nb[3] ? 1.f/nb[3] : 0.f};
            for (int i = 1; i <= 24; ++i) {
                const float w0 = ((*b4[0])[i] == 1 || (*b4[0])[i] == -1) ? ib[0] : 0.0f;
                const float w1 = ((*b4[1])[i] == 1 || (*b4[1])[i] == -1) ? ib[1] : 0.0f;
                const float w2 = ((*b4[2])[i] == 1 || (*b4[2])[i] == -1) ? ib[2] : 0.0f;
                const float w3 = ((*b4[3])[i] == 1 || (*b4[3])[i] == -1) ? ib[3] : 0.0f;
                if (w0 == 0.f && w1 == 0.f && w2 == 0.f && w3 == 0.f) continue;
                const float32x4_t vw = load4_f(w0, w1, w2, w3);
                for (int d = 0; d < D; ++d) M_vc[6 * D + d] = vfmaq_f32(M_vc[6 * D + d], vw, Scur[i * D + d]);
            }
            const float32x4_t inv_n = vdupq_n_f32(1.0f / float(kNodes));
            for (int i = 0; i < kNodes; ++i)
                for (int d = 0; d < D; ++d) M_vc[7 * D + d] = vfmaq_f32(M_vc[7 * D + d], inv_n, Scur[i * D + d]);

            const float* wvc = P.data() + sp.off_wvc;
            for (int i = 0; i < kNodes; ++i) {
                for (int h = 0; h < H; ++h) {
                    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                    for (int c = 0; c < kVcChans; ++c) {
                        const float wc = wvc[h * kVcChans + c];
                        const int i0 = G.vc_idx[i][c][0], i1 = G.vc_idx[i][c][1];
                        const float32x4_t w0 = vdupq_n_f32(wc * G.vc_wt[i][c][0]);
                        const float32x4_t w1 = vdupq_n_f32(wc * G.vc_wt[i][c][1]);
                        b0 = vfmaq_f32(b0, w0, M_vc[i0*D+3*h+0]);
                        b1 = vfmaq_f32(b1, w0, M_vc[i0*D+3*h+1]);
                        b2 = vfmaq_f32(b2, w0, M_vc[i0*D+3*h+2]);
                        if (G.vc_wt[i][c][1] != 0.0f) {
                            b0 = vfmaq_f32(b0, w1, M_vc[i1*D+3*h+0]);
                            b1 = vfmaq_f32(b1, w1, M_vc[i1*D+3*h+1]);
                            b2 = vfmaq_f32(b2, w1, M_vc[i1*D+3*h+2]);
                        }
                    }
                    neon_llg4(Scur[i*D+3*h+0], Scur[i*D+3*h+1], Scur[i*D+3*h+2],
                              b0, b1, b2, com_vc[h], gam_vc[h],
                              Smid[i*D+3*h+0], Smid[i*D+3*h+1], Smid[i*D+3*h+2]);
                }
            }
            std::memcpy(Scur, Smid, size_t(kNodes * D) * sizeof(float32x4_t));
        }

        run_stage4(1, sp.K2);

        // 3. Final Restriction + Macro PDE + Readout (4 boards lockstep!)
        alignas(32) float32x4_t M_raw[kNumRegs * kMaxD], M_glb[kMaxD];
        std::memset(M_raw, 0, sizeof(M_raw));
        std::memset(M_glb, 0, sizeof(M_glb));
        const float32x4_t inv_n = vdupq_n_f32(1.0f / float(kNodes));
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) M_glb[d] = vfmaq_f32(M_glb[d], inv_n, Scur[i * D + d]);
        for (int r = 0; r < kNumRegs; ++r) {
            const float32x4_t inv_l = vdupq_n_f32(1.0f / float(G.reg_len[r]));
            for (int t = 0; t < G.reg_len[r]; ++t) {
                const int sq = G.reg_sq[r][t], sl = G.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const float* R = Rmat[sl][h];
                    const float32x4_t s0 = Scur[sq*D+3*h+0], s1 = Scur[sq*D+3*h+1], s2 = Scur[sq*D+3*h+2];
                    float32x4_t* dst = M_raw + r * D + 3 * h;
                    dst[0] = vfmaq_f32(dst[0], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[0]), s0), vdupq_n_f32(R[1]), s1), vdupq_n_f32(R[2]), s2));
                    dst[1] = vfmaq_f32(dst[1], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[3]), s0), vdupq_n_f32(R[4]), s1), vdupq_n_f32(R[5]), s2));
                    dst[2] = vfmaq_f32(dst[2], inv_l, vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(R[6]), s0), vdupq_n_f32(R[7]), s1), vdupq_n_f32(R[8]), s2));
                }
            }
        }
        alignas(32) float32x4_t M_norm[16];
        const int gsize = H / sp.mnorm_grp;
        const float32x4_t veps8 = vdupq_n_f32(1e-8f);
        for (int g = 0; g < sp.mnorm_grp; ++g) {
            for (int r = 0; r < 4; ++r) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                    const float32x4_t* m = M_raw + r * D + 3 * h;
                    acc = vaddq_f32(acc, vsqrtq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(veps8, m[0], m[0]), m[1], m[1]), m[2], m[2])));
                }
                M_norm[g * 4 + r] = vmulq_f32(acc, vdupq_n_f32(1.0f / float(gsize)));
            }
        }

        alignas(32) float32x4_t M0[kNumRegs * kMaxD], Mcur[kNumRegs * kMaxD], Mmid[kNumRegs * kMaxD];
        for (int r = 0; r < kNumRegs; ++r) {
            for (int h = 0; h < H; ++h) {
                const float32x4_t x0 = vaddq_f32(M_raw[r*D+3*h+0], vdupq_n_f32(P[size_t(sp.off_m_tbias + r*D+3*h+0)]));
                const float32x4_t x1 = vaddq_f32(M_raw[r*D+3*h+1], vdupq_n_f32(P[size_t(sp.off_m_tbias + r*D+3*h+1)]));
                const float32x4_t x2 = vaddq_f32(M_raw[r*D+3*h+2], vdupq_n_f32(P[size_t(sp.off_m_tbias + r*D+3*h+2)]));
                const float32x4_t inv = neon_rsqrt_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(veps12, x0, x0), x1, x1), x2, x2));
                M0[r*D+3*h+0] = vmulq_f32(x0, inv);
                M0[r*D+3*h+1] = vmulq_f32(x1, inv);
                M0[r*D+3*h+2] = vmulq_f32(x2, inv);
            }
        }
        std::memcpy(Mcur, M0, size_t(kNumRegs * D) * sizeof(float32x4_t));

        alignas(32) float32x4_t phi4[kPhaseDim];
        for (int p = 0; p < kPhaseDim; ++p) phi4[p] = load4_f(l0[0].phi[p], l0[1].phi[p], l0[2].phi[p], l0[3].phi[p]);
        alignas(32) float32x4_t ax_phi[16];
        matvec4(P.data() + sp.off_m_pphi, sp.R_ax_m, kPhaseDim, phi4, nullptr, nullptr, ax_phi);

        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vml2 = vdupq_n_f32(-kLog2E);
        for (int km = 0; km < sp.Km; ++km) {
            for (int h = 0; h < H; ++h) {
                const float* M = m_Mqk_log2[h];
                const float* V = m_Vmat[h];
                const float* E = m_Emac_log2[h];
                for (int i = 0; i < kNumRegs; ++i) {
                    const float32x4_t s0 = Mcur[i*D+3*h+0], s1 = Mcur[i*D+3*h+1], s2 = Mcur[i*D+3*h+2];
                    const float32x4_t q0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(M[0]), s0), vdupq_n_f32(M[1]), s1), vdupq_n_f32(M[2]), s2);
                    const float32x4_t q1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(M[3]), s0), vdupq_n_f32(M[4]), s1), vdupq_n_f32(M[5]), s2);
                    const float32x4_t q2 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(M[6]), s0), vdupq_n_f32(M[7]), s1), vdupq_n_f32(M[8]), s2);
                    float32x4_t z[kNumRegs], mx = vdupq_n_f32(-1e30f);
                    for (int j = 0; j < kNumRegs; ++j) {
                        z[j] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vdupq_n_f32(E[i*kNumRegs+j]), q0, Mcur[j*D+3*h+0]), q1, Mcur[j*D+3*h+1]), q2, Mcur[j*D+3*h+2]);
                        mx = vmaxq_f32(mx, z[j]);
                    }
                    float32x4_t sm = vdupq_n_f32(0.0f), u0 = vdupq_n_f32(0.0f), u1 = vdupq_n_f32(0.0f), u2 = vdupq_n_f32(0.0f);
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float32x4_t w = neon_exp2_f32(vsubq_f32(z[j], mx));
                        sm = vaddq_f32(sm, w);
                        u0 = vfmaq_f32(u0, w, Mcur[j*D+3*h+0]);
                        u1 = vfmaq_f32(u1, w, Mcur[j*D+3*h+1]);
                        u2 = vfmaq_f32(u2, w, Mcur[j*D+3*h+2]);
                    }
                    const float32x4_t inv_sm = vdivq_f32(vone, sm);
                    u0 = vmulq_f32(u0, inv_sm); u1 = vmulq_f32(u1, inv_sm); u2 = vmulq_f32(u2, inv_sm);
                    const float32x4_t b0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(V[0]), u0), vdupq_n_f32(V[1]), u1), vdupq_n_f32(V[2]), u2);
                    const float32x4_t b1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(V[3]), u0), vdupq_n_f32(V[4]), u1), vdupq_n_f32(V[5]), u2);
                    const float32x4_t b2 = vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(V[6]), u0), vdupq_n_f32(V[7]), u1), vdupq_n_f32(V[8]), u2);
                    neon_llg4(s0, s1, s2, b0, b1, b2, m_com_a[h], m_gam_a[h],
                              Mmid[i*D+3*h+0], Mmid[i*D+3*h+1], Mmid[i*D+3*h+2]);
                }
            }
            alignas(32) float32x4_t ax[16], hid[32], dn[16], Bvec[kMaxD];
            for (int i = 0; i < kNumRegs; ++i) {
                for (int r = 0; r < sp.R_ax_m; ++r) {
                    const float* pm = P.data() + sp.off_m_pin + r * (2 * D);
                    const float* p0 = pm + D;
                    float32x4_t acc = ax_phi[r];
                    for (int d = 0; d < D; ++d) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(pm[d]), Mmid[i*D+d]);
                        acc = vfmaq_f32(acc, vdupq_n_f32(p0[d]), M0[i*D+d]);
                    }
                    ax[r] = acc;
                }
                matvec4(P.data() + sp.off_m_wup, sp.d_hid_m, sp.R_ax_m, ax, nullptr, P.data() + sp.off_m_bup, hid);
                for (int k = 0; k < sp.d_hid_m; ++k)
                    hid[k] = vdivq_f32(hid[k], vaddq_f32(vone, neon_exp2_f32(vmulq_f32(hid[k], vml2))));
                matvec4(P.data() + sp.off_m_wdn, sp.R_ax_m, sp.d_hid_m, hid, ax, nullptr, dn);
                for (int r = 0; r < sp.R_ax_m; ++r) dn[r] = vaddq_f32(dn[r], vdupq_n_f32(P[size_t(sp.off_m_bdn + r)]));
                matvec4(P.data() + sp.off_m_qout, D, sp.R_ax_m, dn, nullptr, P.data() + sp.off_m_bout, Bvec);
                for (int h = 0; h < H; ++h) {
                    neon_llg4(Mmid[i*D+3*h+0], Mmid[i*D+3*h+1], Mmid[i*D+3*h+2],
                              Bvec[3*h+0], Bvec[3*h+1], Bvec[3*h+2],
                              m_com_m[h], m_gam_m[h],
                              Mcur[i*D+3*h+0], Mcur[i*D+3*h+1], Mcur[i*D+3*h+2]);
                }
            }
        }

        // 5. Thin Decoupled Readouts (4 boards lockstep!)
        alignas(32) float32x4_t zval[608];
        for (int r = 0; r < kNumRegs; ++r)
            std::memcpy(zval + r * D, Mcur + r * D, size_t(D) * sizeof(float32x4_t));
        std::memcpy(zval + kNumRegs * D, M_glb, size_t(D) * sizeof(float32x4_t));
        const float32x4_t vq = vdupq_n_f32(0.25f);
        const float32x4_t veps6 = vdupq_n_f32(1e-6f);
        for (int d = 0; d < D; ++d) {
            const float32x4_t mu = vmulq_f32(vq, vaddq_f32(vaddq_f32(Mcur[0*D+d], Mcur[1*D+d]), vaddq_f32(Mcur[2*D+d], Mcur[3*D+d])));
            float32x4_t v2 = vdupq_n_f32(0.0f);
            for (int r = 0; r < 4; ++r) {
                const float32x4_t dfv = vsubq_f32(Mcur[r*D+d], mu);
                v2 = vfmaq_f32(v2, dfv, dfv);
            }
            zval[(kNumRegs + 1) * D + d] = vsqrtq_f32(vfmaq_f32(veps6, vq, v2));
        }
        std::memcpy(zval + (kNumRegs + 2) * D, M_norm, size_t(sp.mnorm_dim) * sizeof(float32x4_t));

        alignas(32) float32x4_t uro4[32], fg4[32], fb4[32];
        matvec4(P.data() + sp.off_V_ro, sp.R_ro, sp.val_feat, zval, nullptr, nullptr, uro4);
        matvec4(P.data() + sp.off_W_fg, sp.R_ro, kPhaseDim,   phi4, nullptr, nullptr, fg4);
        matvec4(P.data() + sp.off_W_fb, sp.R_ro, kPhaseDim,   phi4, nullptr, nullptr, fb4);

        float u_s[4][32], h_s[4][32];
        for (int r = 0; r < sp.R_ro; ++r) {
            alignas(16) float u[4], fg[4], fb[4];
            vst1q_f32(u, uro4[r]); vst1q_f32(fg, fg4[r]); vst1q_f32(fb, fb4[r]);
            for (int k = 0; k < 4; ++k) {
                u_s[k][r] = u[k];
                const float zf = (1.0f + std::tanh(fg[k])) * u[k] + fb[k];
                h_s[k][r] = zf / (1.0f + std::exp2(-zf * kLog2E));
            }
        }
        for (int k = 0; k < 4; ++k) {
            float lg6[6], craw[4], p6[6];
            for (int c = 0; c < 6; ++c) {
                float acc = P[size_t(sp.off_b_p + c)];
                const float* wl = P.data() + sp.off_W_plin + c * sp.R_ro;
                const float* wr = P.data() + sp.off_W_pres + c * sp.R_ro;
                const float* wp = P.data() + sp.off_W_pphi + c * kPhaseDim;
                for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_s[k][r] + wr[r] * h_s[k][r];
                for (int p = 0; p < kPhaseDim; ++p) acc += wp[p] * l0[k].phi[p];
                lg6[c] = acc;
            }
            for (int c = 0; c < 4; ++c) {
                float acc = P[size_t(sp.off_b_c + c)];
                const float* wl = P.data() + sp.off_W_clin + c * sp.R_ro;
                const float* wr = P.data() + sp.off_W_cres + c * sp.R_ro;
                const float* wp = P.data() + sp.off_W_cphi + c * kPhaseDim;
                for (int r = 0; r < sp.R_ro; ++r) acc += wl[r] * u_s[k][r] + wr[r] * h_s[k][r];
                for (int p = 0; p < kPhaseDim; ++p) acc += wp[p] * l0[k].phi[p];
                craw[c] = acc;
            }
            out4[k] = BgEval{};
            math_detail::ComputeReadoutOutputs(lg6, l0[k].outcome_mask, craw, p6,
                                               out4[k].probs, out4[k].cf, out4[k].cl_equity);
        }
#endif
    }
};

// -----------------------------------------------------------------------------
// Exact Analytic Backward Pass (CPU Multithreaded Trainer + Gate 3 Gradcheck)
// Zero-checkpoint in-register LLG recompute, exact BPTT across K1, V-Cycle, K2, Km
// -----------------------------------------------------------------------------
inline float ForwardBackwardSingle(const CirnoSpec& sp, const std::vector<float>& P,
                                   const BgTrainSample& smp, float* G_acc,
                                   float lam_eq = 2.0f, float lam_cf = 1.0f,
                                   float inv_batch = 1.0f) {
    const auto& Geo = GeoTables();
    const int H = sp.H, D = sp.D;
    const int K1 = sp.K1, K2 = sp.K2, Km = sp.Km;
    const int Ktot = K1 + K2;

    Layer0BgOut l0;
    RunLayer0Bg(smp.board, l0);

    // Precompute stage attention matrices
    float Mqk_st[2][kMaxH][9], beta_st[2][kMaxH], com_a_st[2][kMaxH], gam_a_st[2][kMaxH];
    float com_m_st[2][kMaxH], gam_m_st[2][kMaxH];
    float Efull_st[2][kMaxH][kNodes * kNodes];
    for (int s = 0; s < 2; ++s) {
        const auto& b = sp.blk[s];
        for (int h = 0; h < H; ++h) {
            math_detail::BuildMqk(&P[size_t(b.mqk_abw + h * 5)], &P[size_t(b.mqk_ang + h * 2)], Mqk_st[s][h]);
            beta_st[s][h]  = 0.1f + 9.9f * math_detail::Sig(P[size_t(b.beta + h)]);
            com_a_st[s][h] = 0.5f * math_detail::Sp(P[size_t(b.omega_a + h)]);
            gam_a_st[s][h] = 0.8f * math_detail::Sig(P[size_t(b.gamma_a + h)]);
            com_m_st[s][h] = 0.5f * math_detail::Sp(P[size_t(b.omega_m + h)]);
            gam_m_st[s][h] = 0.8f * math_detail::Sig(P[size_t(b.gamma_m + h)]);
            const float* ue  = &P[size_t(b.U_e + h * kAnaOps)];
            const float* upq = &P[size_t(b.U_pq + h * kNodes)];
            const float* upk = &P[size_t(b.U_pk + h * kNodes)];
            for (int i = 0; i < kNodes; ++i) {
                for (int j = 0; j < kNodes; ++j) {
                    float acc = upq[i] * upk[j];
                    for (int r = 0; r < kAnaOps; ++r) acc += ue[r] * Geo.ana26_f32[r][i * kNodes + j];
                    Efull_st[s][h][i * kNodes + j] = acc;
                }
            }
        }
    }

    // Forward tape
    std::vector<float> e_raw(kNodes * D), e_inv(kNodes * H);
    std::vector<float> S0(kNodes * D);
    for (int i = 0; i < kNodes; ++i) {
        for (int d = 0; d < D; ++d) {
            float acc = P[size_t(sp.off_pos_emb + i * D + d)];
            for (int f = 0; f < kHopfFeats; ++f) {
                const float fv = l0.df[i * kHopfFeats + f];
                if (fv != 0.0f) acc += P[size_t(sp.off_hopf_w + f * D + d)] * fv;
            }
            e_raw[i * D + d] = acc;
        }
        for (int h = 0; h < H; ++h) {
            const float* e = &e_raw[i * D + 3 * h];
            const float inv = 1.0f / std::sqrt(e[0]*e[0] + e[1]*e[1] + e[2]*e[2] + 1e-12f);
            e_inv[i * H + h] = inv;
            S0[i * D + 3 * h + 0] = e[0] * inv;
            S0[i * D + 3 * h + 1] = e[1] * inv;
            S0[i * D + 3 * h + 2] = e[2] * inv;
        }
    }

    // Per-tick saved activations
    struct MicroTape {
        std::vector<float> Sin, Smid, Battn, attn_u, attn_A;
        std::vector<float> ax, up_pre, hid, dn, Bmix;
    };
    std::vector<MicroTape> mtape(static_cast<size_t>(Ktot));
    std::vector<float> Scur = S0;
    std::vector<float> S_pre_vc, M_vc, B_vc;

    auto fwd_micro = [&](int tk, int s) {
        auto& tp = mtape[size_t(tk)];
        const auto& b = sp.blk[s];
        tp.Sin = Scur;
        tp.Smid.resize(kNodes * D);
        tp.Battn.resize(kNodes * D);
        tp.attn_u.resize(kNodes * D);
        tp.attn_A.resize(size_t(H * kNodes * kNodes));
        tp.ax.resize(size_t(kNodes * sp.R_ax));
        tp.up_pre.resize(size_t(kNodes * sp.d_hid));
        tp.hid.resize(size_t(kNodes * sp.d_hid));
        tp.dn.resize(size_t(kNodes * sp.R_ax));
        tp.Bmix.resize(kNodes * D);

        for (int h = 0; h < H; ++h) {
            const float* M = Mqk_st[s][h];
            const float beta = beta_st[s][h];
            const float c_om = com_a_st[s][h], gam = gam_a_st[s][h];
            const float vs = P[size_t(b.v_scale + h)];
            const float* rV = &P[size_t(b.r_V + h * 3)];
            const float* wg = &P[size_t(b.w_gauge + h * kGaugeLinks)];
            for (int i = 0; i < kNodes; ++i) {
                const float* si = &tp.Sin[i * D + 3 * h];
                const float qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                float z[kNodes], mx = -1e30f;
                const uint64_t gm = l0.gmask[i];
                for (int j = 0; j < kNodes; ++j) {
                    const float* sj = &tp.Sin[j * D + 3 * h];
                    float val = beta * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) + Efull_st[s][h][i * kNodes + j];
                    const int gc = int((gm >> (2 * j)) & 3ULL);
                    if (gc > 0) val += wg[gc - 1];
                    z[j] = val;
                    if (val > mx) mx = val;
                }
                float sm = 0.0f;
                float* Ai = &tp.attn_A[size_t((h * kNodes + i) * kNodes)];
                for (int j = 0; j < kNodes; ++j) { Ai[j] = std::exp(z[j] - mx); sm += Ai[j]; }
                const float inv_sm = 1.0f / sm;
                float u[3]{};
                for (int j = 0; j < kNodes; ++j) {
                    Ai[j] *= inv_sm;
                    const float* sj = &tp.Sin[j * D + 3 * h];
                    u[0] += Ai[j]*sj[0]; u[1] += Ai[j]*sj[1]; u[2] += Ai[j]*sj[2];
                }
                tp.attn_u[i * D + 3*h + 0] = u[0];
                tp.attn_u[i * D + 3*h + 1] = u[1];
                tp.attn_u[i * D + 3*h + 2] = u[2];
                float ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                float* Ba = &tp.Battn[i * D + 3 * h];
                Ba[0] = vs * ru[0]; Ba[1] = vs * ru[1]; Ba[2] = vs * ru[2];
                math_detail::S2LlgFwd(si, Ba, c_om, gam, &tp.Smid[i * D + 3 * h]);
            }
        }
        for (int i = 0; i < kNodes; ++i) {
            for (int r = 0; r < sp.R_ax; ++r) {
                const float* pm = &P[size_t(b.P_in + r * (2 * D))];
                const float* p0 = pm + D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += pm[d] * tp.Smid[i * D + d] + p0[d] * S0[i * D + d];
                tp.ax[size_t(i * sp.R_ax + r)] = acc;
            }
            for (int k = 0; k < sp.d_hid; ++k) {
                float acc = P[size_t(b.b_up + k)];
                for (int r = 0; r < sp.R_ax; ++r) acc += P[size_t(b.W_up + k * sp.R_ax + r)] * tp.ax[size_t(i * sp.R_ax + r)];
                tp.up_pre[size_t(i * sp.d_hid + k)] = acc;
                tp.hid[size_t(i * sp.d_hid + k)] = math_detail::SiLU(acc);
            }
            for (int r = 0; r < sp.R_ax; ++r) {
                float acc = tp.ax[size_t(i * sp.R_ax + r)] + P[size_t(b.b_dn + r)];
                for (int k = 0; k < sp.d_hid; ++k) acc += P[size_t(b.W_dn + r * sp.d_hid + k)] * tp.hid[size_t(i * sp.d_hid + k)];
                tp.dn[size_t(i * sp.R_ax + r)] = acc;
            }
            for (int h = 0; h < H; ++h) {
                float* Bm = &tp.Bmix[i * D + 3 * h];
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    float acc = P[size_t(b.b_out + d)];
                    for (int r = 0; r < sp.R_ax; ++r) acc += P[size_t(b.Q_out + d * sp.R_ax + r)] * tp.dn[size_t(i * sp.R_ax + r)];
                    Bm[q] = acc;
                }
                math_detail::S2LlgFwd(&tp.Smid[i * D + 3 * h], Bm, com_m_st[s][h], gam_m_st[s][h], &Scur[i * D + 3 * h]);
            }
        }
    };

    for (int k = 0; k < K1; ++k) fwd_micro(k, 0);

    // V-Cycle forward
    const bool has_vc = (K1 > 0 && K2 > 0);
    int n_blots = 0;
    if (has_vc) {
        S_pre_vc = Scur;
        M_vc.assign(kVcNodes * D, 0.0f);
        B_vc.assign(kNodes * D, 0.0f);
        for (int r = 0; r < kNumRegs; ++r) {
            const float inv_l = 1.0f / float(Geo.reg_len[r]);
            for (int t = 0; t < Geo.reg_len[r]; ++t) {
                const int sq = Geo.reg_sq[r][t], sl = Geo.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const float* rv = (sl < kVcUntied)
                        ? &P[size_t(sp.off_vrot_vc + (sl * H + h) * 3)]
                        : &P[size_t(sp.off_vrot + (sl * H + h) * 3)];
                    float rot[3];
                    math_detail::Rot3Fwd(rv, &S_pre_vc[sq * D + 3 * h], rot);
                    for (int q = 0; q < 3; ++q) M_vc[r * D + 3 * h + q] += inv_l * rot[q];
                }
            }
        }
        for (int i = 1; i <= 24; ++i) {
            if (smp.board[i] == 1 || smp.board[i] == -1) {
                ++n_blots;
                for (int d = 0; d < D; ++d) M_vc[6 * D + d] += S_pre_vc[i * D + d];
            }
        }
        if (n_blots > 0) for (int d = 0; d < D; ++d) M_vc[6 * D + d] /= float(n_blots);
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) M_vc[7 * D + d] += S_pre_vc[i * D + d] / float(kNodes);

        for (int i = 0; i < kNodes; ++i) {
            for (int h = 0; h < H; ++h) {
                float* B = &B_vc[i * D + 3 * h];
                for (int c = 0; c < kVcChans; ++c) {
                    const float wc = P[size_t(sp.off_wvc + h * kVcChans + c)];
                    const int i0 = Geo.vc_idx[i][c][0], i1 = Geo.vc_idx[i][c][1];
                    const float w0 = Geo.vc_wt[i][c][0], w1 = Geo.vc_wt[i][c][1];
                    for (int q = 0; q < 3; ++q)
                        B[q] += wc * (w0 * M_vc[i0 * D + 3 * h + q] + w1 * M_vc[i1 * D + 3 * h + q]);
                }
                const float c_om = 0.5f * math_detail::Sp(P[size_t(sp.off_om_vc + h)]);
                const float gam  = 0.8f * math_detail::Sig(P[size_t(sp.off_gam_vc + h)]);
                math_detail::S2LlgFwd(&S_pre_vc[i * D + 3 * h], B, c_om, gam, &Scur[i * D + 3 * h]);
            }
        }
    }

    for (int k = 0; k < K2; ++k) fwd_micro(K1 + k, 1);

    // Final Kadanoff Restriction
    std::vector<float> S_fin = Scur;
    std::vector<float> M_raw(kNumRegs * D, 0.0f), M_glb(D, 0.0f);
    for (int i = 0; i < kNodes; ++i)
        for (int d = 0; d < D; ++d) M_glb[d] += S_fin[i * D + d] / float(kNodes);
    for (int r = 0; r < kNumRegs; ++r) {
        const float inv_l = 1.0f / float(Geo.reg_len[r]);
        for (int t = 0; t < Geo.reg_len[r]; ++t) {
            const int sq = Geo.reg_sq[r][t], sl = Geo.reg_slot[r][t];
            for (int h = 0; h < H; ++h) {
                const float* rv = &P[size_t(sp.off_vrot + (sl * H + h) * 3)];
                float rot[3];
                math_detail::Rot3Fwd(rv, &S_fin[sq * D + 3 * h], rot);
                for (int q = 0; q < 3; ++q) M_raw[r * D + 3 * h + q] += inv_l * rot[q];
            }
        }
    }
    std::vector<float> M_norm(size_t(sp.mnorm_dim), 0.0f);
    std::vector<float> M_raw_nrm(4 * H);
    const int gsize = H / sp.mnorm_grp;
    for (int g = 0; g < sp.mnorm_grp; ++g) {
        for (int r = 0; r < 4; ++r) {
            float acc = 0.0f;
            for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                const float* m = &M_raw[r * D + 3 * h];
                const float nrm = std::sqrt(m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + 1e-8f);
                M_raw_nrm[r * H + h] = nrm;
                acc += nrm;
            }
            M_norm[size_t(g * 4 + r)] = acc / float(gsize);
        }
    }

    // Macro Init + Macro PDE forward
    std::vector<float> M0(kNumRegs * D), M0_inv(kNumRegs * H);
    for (int r = 0; r < kNumRegs; ++r) {
        for (int h = 0; h < H; ++h) {
            float x[3];
            for (int q = 0; q < 3; ++q) x[q] = M_raw[r * D + 3 * h + q] + P[size_t(sp.off_m_tbias + r * D + 3 * h + q)];
            const float inv = 1.0f / std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + 1e-12f);
            M0_inv[r * H + h] = inv;
            for (int q = 0; q < 3; ++q) M0[r * D + 3 * h + q] = x[q] * inv;
        }
    }
    float m_Mqk[kMaxH][9], m_beta[kMaxH], m_coma[kMaxH], m_gama[kMaxH], m_comm[kMaxH], m_gamm[kMaxH];
    float m_Emac[kMaxH][36];
    for (int h = 0; h < H; ++h) {
        math_detail::BuildMqk(&P[size_t(sp.off_m_mqk_abw + h * 5)], &P[size_t(sp.off_m_mqk_ang + h * 2)], m_Mqk[h]);
        m_beta[h] = 0.1f + 9.9f * math_detail::Sig(P[size_t(sp.off_m_beta + h)]);
        m_coma[h] = 0.5f * math_detail::Sp(P[size_t(sp.off_m_oma + h)]);
        m_gama[h] = 0.8f * math_detail::Sig(P[size_t(sp.off_m_gama + h)]);
        m_comm[h] = 0.5f * math_detail::Sp(P[size_t(sp.off_m_omm + h)]);
        m_gamm[h] = 0.8f * math_detail::Sig(P[size_t(sp.off_m_gamm + h)]);
        for (int p = 0; p < 36; ++p) {
            float v = P[size_t(sp.off_m_ebias + p)];
            for (int rk = 0; rk < sp.emacro_rank; ++rk)
                v += P[size_t(sp.off_m_eU + h * sp.emacro_rank + rk)] * P[size_t(sp.off_m_eV + rk * 36 + p)];
            m_Emac[h][p] = v;
        }
    }
    std::vector<float> ax_phi(size_t(sp.R_ax_m), 0.0f);
    for (int r = 0; r < sp.R_ax_m; ++r)
        for (int p = 0; p < kPhaseDim; ++p) ax_phi[size_t(r)] += P[size_t(sp.off_m_pphi + r * kPhaseDim + p)] * l0.phi[p];

    struct MacroTape {
        std::vector<float> Min, Mmid, Battn, attn_u, attn_A;
        std::vector<float> ax, up_pre, hid, dn, Bmix;
    };
    std::vector<MacroTape> mac_tape(static_cast<size_t>(Km));
    std::vector<float> Mcur = M0;
    for (int km = 0; km < Km; ++km) {
        auto& tp = mac_tape[size_t(km)];
        tp.Min = Mcur;
        tp.Mmid.resize(kNumRegs * D);
        tp.Battn.resize(kNumRegs * D);
        tp.attn_u.resize(kNumRegs * D);
        tp.attn_A.resize(size_t(H * 36));
        tp.ax.resize(size_t(kNumRegs * sp.R_ax_m));
        tp.up_pre.resize(size_t(kNumRegs * sp.d_hid_m));
        tp.hid.resize(size_t(kNumRegs * sp.d_hid_m));
        tp.dn.resize(size_t(kNumRegs * sp.R_ax_m));
        tp.Bmix.resize(kNumRegs * D);

        for (int h = 0; h < H; ++h) {
            const float* M = m_Mqk[h];
            const float vs = P[size_t(sp.off_m_vscale + h)];
            const float* rV = &P[size_t(sp.off_m_rV + h * 3)];
            for (int i = 0; i < kNumRegs; ++i) {
                const float* si = &tp.Min[i * D + 3 * h];
                const float qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                float z[kNumRegs], mx = -1e30f;
                for (int j = 0; j < kNumRegs; ++j) {
                    const float* sj = &tp.Min[j * D + 3 * h];
                    z[j] = m_beta[h] * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) + m_Emac[h][i * kNumRegs + j];
                    if (z[j] > mx) mx = z[j];
                }
                float sm = 0.0f;
                float* Ai = &tp.attn_A[size_t((h * kNumRegs + i) * kNumRegs)];
                for (int j = 0; j < kNumRegs; ++j) { Ai[j] = std::exp(z[j] - mx); sm += Ai[j]; }
                const float inv_sm = 1.0f / sm;
                float u[3]{};
                for (int j = 0; j < kNumRegs; ++j) {
                    Ai[j] *= inv_sm;
                    const float* sj = &tp.Min[j * D + 3 * h];
                    u[0] += Ai[j]*sj[0]; u[1] += Ai[j]*sj[1]; u[2] += Ai[j]*sj[2];
                }
                tp.attn_u[i * D + 3*h + 0] = u[0];
                tp.attn_u[i * D + 3*h + 1] = u[1];
                tp.attn_u[i * D + 3*h + 2] = u[2];
                float ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                float* Ba = &tp.Battn[i * D + 3 * h];
                Ba[0] = vs * ru[0]; Ba[1] = vs * ru[1]; Ba[2] = vs * ru[2];
                math_detail::S2LlgFwd(si, Ba, m_coma[h], m_gama[h], &tp.Mmid[i * D + 3 * h]);
            }
        }
        for (int i = 0; i < kNumRegs; ++i) {
            for (int r = 0; r < sp.R_ax_m; ++r) {
                const float* pm = &P[size_t(sp.off_m_pin + r * (2 * D))];
                const float* p0 = pm + D;
                float acc = ax_phi[size_t(r)];
                for (int d = 0; d < D; ++d) acc += pm[d] * tp.Mmid[i * D + d] + p0[d] * M0[i * D + d];
                tp.ax[size_t(i * sp.R_ax_m + r)] = acc;
            }
            for (int k = 0; k < sp.d_hid_m; ++k) {
                float acc = P[size_t(sp.off_m_bup + k)];
                for (int r = 0; r < sp.R_ax_m; ++r) acc += P[size_t(sp.off_m_wup + k * sp.R_ax_m + r)] * tp.ax[size_t(i * sp.R_ax_m + r)];
                tp.up_pre[size_t(i * sp.d_hid_m + k)] = acc;
                tp.hid[size_t(i * sp.d_hid_m + k)] = math_detail::SiLU(acc);
            }
            for (int r = 0; r < sp.R_ax_m; ++r) {
                float acc = tp.ax[size_t(i * sp.R_ax_m + r)] + P[size_t(sp.off_m_bdn + r)];
                for (int k = 0; k < sp.d_hid_m; ++k) acc += P[size_t(sp.off_m_wdn + r * sp.d_hid_m + k)] * tp.hid[size_t(i * sp.d_hid_m + k)];
                tp.dn[size_t(i * sp.R_ax_m + r)] = acc;
            }
            for (int h = 0; h < H; ++h) {
                float* Bm = &tp.Bmix[i * D + 3 * h];
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    float acc = P[size_t(sp.off_m_bout + d)];
                    for (int r = 0; r < sp.R_ax_m; ++r) acc += P[size_t(sp.off_m_qout + d * sp.R_ax_m + r)] * tp.dn[size_t(i * sp.R_ax_m + r)];
                    Bm[q] = acc;
                }
                math_detail::S2LlgFwd(&tp.Mmid[i * D + 3 * h], Bm, m_comm[h], m_gamm[h], &Mcur[i * D + 3 * h]);
            }
        }
    }

    // Readout Forward
    std::vector<float> zval(size_t(sp.val_feat), 0.0f);
    std::vector<float> q_mu(D), q_std(D);
    for (int r = 0; r < kNumRegs; ++r)
        for (int d = 0; d < D; ++d) zval[size_t(r * D + d)] = Mcur[r * D + d];
    for (int d = 0; d < D; ++d) zval[size_t(kNumRegs * D + d)] = M_glb[d];
    for (int d = 0; d < D; ++d) {
        const float mu = 0.25f * (Mcur[0*D+d] + Mcur[1*D+d] + Mcur[2*D+d] + Mcur[3*D+d]);
        q_mu[d] = mu;
        float v2 = 0.0f;
        for (int r = 0; r < 4; ++r) { const float df_v = Mcur[r*D+d] - mu; v2 += df_v * df_v; }
        q_std[d] = std::sqrt(0.25f * v2 + 1e-6f);
        zval[size_t((kNumRegs + 1) * D + d)] = q_std[d];
    }
    for (int m = 0; m < sp.mnorm_dim; ++m) zval[size_t((kNumRegs + 2) * D + m)] = M_norm[size_t(m)];

    std::vector<float> u_ro(sp.R_ro), fg_ro(sp.R_ro), zf_ro(sp.R_ro), h_ro(sp.R_ro);
    for (int r = 0; r < sp.R_ro; ++r) {
        float acc = 0.0f;
        for (int f = 0; f < sp.val_feat; ++f) acc += P[size_t(sp.off_V_ro + r * sp.val_feat + f)] * zval[size_t(f)];
        u_ro[r] = acc;
        float fg = 0.0f, fb = 0.0f;
        for (int p = 0; p < kPhaseDim; ++p) {
            fg += P[size_t(sp.off_W_fg + r * kPhaseDim + p)] * l0.phi[p];
            fb += P[size_t(sp.off_W_fb + r * kPhaseDim + p)] * l0.phi[p];
        }
        fg_ro[r] = fg;
        zf_ro[r] = (1.0f + std::tanh(fg)) * acc + fb;
        h_ro[r]  = math_detail::SiLU(zf_ro[r]);
    }
    float lg6[6], craw[4];
    for (int c = 0; c < 6; ++c) {
        float acc = P[size_t(sp.off_b_p + c)];
        for (int r = 0; r < sp.R_ro; ++r)
            acc += P[size_t(sp.off_W_plin + c * sp.R_ro + r)] * u_ro[r] + P[size_t(sp.off_W_pres + c * sp.R_ro + r)] * h_ro[r];
        for (int p = 0; p < kPhaseDim; ++p) acc += P[size_t(sp.off_W_pphi + c * kPhaseDim + p)] * l0.phi[p];
        lg6[c] = acc;
    }
    for (int c = 0; c < 4; ++c) {
        float acc = P[size_t(sp.off_b_c + c)];
        for (int r = 0; r < sp.R_ro; ++r)
            acc += P[size_t(sp.off_W_clin + c * sp.R_ro + r)] * u_ro[r] + P[size_t(sp.off_W_cres + c * sp.R_ro + r)] * h_ro[r];
        for (int p = 0; p < kPhaseDim; ++p) acc += P[size_t(sp.off_W_cphi + c * kPhaseDim + p)] * l0.phi[p];
        craw[c] = acc;
    }

    // Auxiliary CirnoScreenV2 forward + backward (verifies all 83 spans in Gate 4 gradcheck!)
    float x_scr[kScrIn], scr_pre[kScrHid]{}, scr_h[kScrHid]{}, scr_out[kScrOut]{};
    EncodeScreenV2(smp.board, x_scr);
    for (int h = 0; h < sp.scr_hid; ++h) {
        float a = P[size_t(sp.off_S_b1 + h)];
        for (int f = 0; f < sp.scr_in; ++f) a += P[size_t(sp.off_S_w1 + h * sp.scr_in + f)] * x_scr[f];
        scr_pre[h] = a;
        scr_h[h] = math_detail::SiLU(a);
    }
    for (int c = 0; c < sp.scr_out; ++c) {
        float a = P[size_t(sp.off_S_b2 + c)];
        for (int h = 0; h < sp.scr_hid; ++h) a += P[size_t(sp.off_S_w2 + c * sp.scr_hid + h)] * scr_h[h];
        scr_out[c] = a;
    }

    float p6[6], probs5[5], cf4[4], eq_cl = 0.0f;
    math_detail::ComputeReadoutOutputs(lg6, l0.outcome_mask, craw, p6, probs5, cf4, eq_cl);

    float t6[6];
    Probs5To6(smp.probs, l0.outcome_mask, t6);
    float ce = 0.0f;
    for (int c = 0; c < 6; ++c) if (t6[c] > 1e-12f && l0.outcome_mask[c]) ce -= t6[c] * std::log(std::max(1e-30f, p6[c]));
    const float t_eq = (2.0f * smp.probs[0] - 1.0f) + (smp.probs[1] - smp.probs[3]) + (smp.probs[2] - smp.probs[4]);
    const float deq = eq_cl - t_eq;
    float l_cf = 0.0f, l_scr = 0.0f;
    if (smp.has_cf) {
        for (int c = 0; c < 4; ++c) { const float d = cf4[c] - smp.cf[c]; l_cf += 0.25f * d * d; }
        for (int c = 0; c < sp.scr_out; ++c) { const float d = scr_out[c] - smp.cf[1 + c]; l_scr += (1.0f / float(sp.scr_out)) * d * d; }
    }
    const float wt = smp.weight * inv_batch;
    const float total_loss = smp.weight * (ce + lam_eq * deq * deq + lam_cf * l_cf + 0.05f * l_scr);

    if (smp.has_cf) {
        float gsh[kScrHid]{};
        for (int c = 0; c < sp.scr_out; ++c) {
            const float go = wt * 0.05f * (2.0f / float(sp.scr_out)) * (scr_out[c] - smp.cf[1 + c]);
            G_acc[sp.off_S_b2 + c] += go;
            for (int h = 0; h < sp.scr_hid; ++h) {
                G_acc[sp.off_S_w2 + c * sp.scr_hid + h] += go * scr_h[h];
                gsh[h] += go * P[size_t(sp.off_S_w2 + c * sp.scr_hid + h)];
            }
        }
        for (int h = 0; h < sp.scr_hid; ++h) {
            const float gp = gsh[h] * math_detail::SiLUDeriv(scr_pre[h]);
            G_acc[sp.off_S_b1 + h] += gp;
            for (int f = 0; f < sp.scr_in; ++f) {
                if (x_scr[f] != 0.0f) G_acc[sp.off_S_w1 + h * sp.scr_in + f] += gp * x_scr[f];
            }
        }
    }

    // ==================== BACKWARD PASS ====================
    // 1. Gradients at outputs -> glg6[6] and gcraw[4] (exact Dual6 d(Janowski)/d(p6)!)
    static constexpr float kClCoef[6] = {+3.0f, +2.0f, +1.0f, -1.0f, -2.0f, -3.0f};
    float gp6[6]{}, gcraw[4]{};
    const float geq_cl = wt * 2.0f * lam_eq * deq;
    for (int c = 0; c < 6; ++c) gp6[c] = geq_cl * kClCoef[c];
    if (smp.has_cf) {
        math_detail::Dual6 dp6[6], dJ4[4];
        for (int j = 0; j < 6; ++j) { dp6[j] = math_detail::Dual6(double(p6[j])); dp6[j].d[j] = 1.0; }
        math_detail::JanowskiPostMoveFromP6<math_detail::Dual6>(dp6, dJ4);
        for (int c = 0; c < 4; ++c) {
            const float gcf = wt * lam_cf * 0.5f * (cf4[c] - smp.cf[c]);
            const float th = std::tanh(craw[c]);
            gcraw[c] = gcf * 0.75f * (1.0f - th * th);
            for (int j = 0; j < 6; ++j) gp6[j] += float(double(gcf) * dJ4[c].d[j]);
        }
    }

    // Softmax VJP: g_lg = wt * (p6 - t6) + p6 * (gp6 - sum_k p6[k]*gp6[k])
    float dot_pg = 0.0f;
    for (int c = 0; c < 6; ++c) dot_pg += p6[c] * gp6[c];
    float glg6[6]{};
    for (int c = 0; c < 6; ++c) {
        if (!l0.outcome_mask[c]) continue;
        glg6[c] = wt * (p6[c] - t6[c]) + p6[c] * (gp6[c] - dot_pg);
    }

    // 2. Shared High-Rank Readout backward -> gzval[val_feat]
    std::vector<float> gzval(size_t(sp.val_feat), 0.0f);
    std::vector<float> gu_ro(sp.R_ro, 0.0f), gh_ro(sp.R_ro, 0.0f);
    for (int c = 0; c < 6; ++c) {
        const float gl = glg6[c];
        G_acc[sp.off_b_p + c] += gl;
        for (int r = 0; r < sp.R_ro; ++r) {
            G_acc[sp.off_W_plin + c * sp.R_ro + r] += gl * u_ro[r];
            G_acc[sp.off_W_pres + c * sp.R_ro + r] += gl * h_ro[r];
            gu_ro[r] += gl * P[size_t(sp.off_W_plin + c * sp.R_ro + r)];
            gh_ro[r] += gl * P[size_t(sp.off_W_pres + c * sp.R_ro + r)];
        }
        for (int p = 0; p < kPhaseDim; ++p) G_acc[sp.off_W_pphi + c * kPhaseDim + p] += gl * l0.phi[p];
    }
    for (int c = 0; c < 4; ++c) {
        const float gl = gcraw[c];
        G_acc[sp.off_b_c + c] += gl;
        for (int r = 0; r < sp.R_ro; ++r) {
            G_acc[sp.off_W_clin + c * sp.R_ro + r] += gl * u_ro[r];
            G_acc[sp.off_W_cres + c * sp.R_ro + r] += gl * h_ro[r];
            gu_ro[r] += gl * P[size_t(sp.off_W_clin + c * sp.R_ro + r)];
            gh_ro[r] += gl * P[size_t(sp.off_W_cres + c * sp.R_ro + r)];
        }
        for (int p = 0; p < kPhaseDim; ++p) G_acc[sp.off_W_cphi + c * kPhaseDim + p] += gl * l0.phi[p];
    }
    for (int r = 0; r < sp.R_ro; ++r) {
        const float gzf = gh_ro[r] * math_detail::SiLUDeriv(zf_ro[r]);
        const float th = std::tanh(fg_ro[r]);
        const float gfg = gzf * u_ro[r] * (1.0f - th * th);
        const float gu  = gu_ro[r] + gzf * (1.0f + th);
        for (int p = 0; p < kPhaseDim; ++p) {
            G_acc[sp.off_W_fg + r * kPhaseDim + p] += gfg * l0.phi[p];
            G_acc[sp.off_W_fb + r * kPhaseDim + p] += gzf * l0.phi[p];
        }
        for (int f = 0; f < sp.val_feat; ++f) {
            G_acc[sp.off_V_ro + r * sp.val_feat + f] += gu * zval[size_t(f)];
            gzval[size_t(f)] += gu * P[size_t(sp.off_V_ro + r * sp.val_feat + f)];
        }
    }

    // 3. Unpack gzval -> gMcur, gM_glb, gM_norm
    std::vector<float> gMcur(kNumRegs * D, 0.0f), gM_glb(D, 0.0f), gM0(kNumRegs * D, 0.0f);
    for (int r = 0; r < kNumRegs; ++r)
        for (int d = 0; d < D; ++d) gMcur[r * D + d] = gzval[size_t(r * D + d)];
    for (int d = 0; d < D; ++d) gM_glb[d] = gzval[size_t(kNumRegs * D + d)];
    for (int d = 0; d < D; ++d) {
        const float gs = gzval[size_t((kNumRegs + 1) * D + d)] / (4.0f * q_std[d]);
        for (int r = 0; r < 4; ++r) gMcur[r * D + d] += gs * (Mcur[r * D + d] - q_mu[d]);
    }

    // 4. Macro-Spinor PDE Backward (BPTT over Km..1)
    float gm_Emac[kMaxH][36]{};
    float gm_Mqk[kMaxH][9]{};
    std::vector<float> gax_phi(sp.R_ax_m, 0.0f);
    for (int km = Km - 1; km >= 0; --km) {
        const auto& tp = mac_tape[size_t(km)];
        std::vector<float> gMmid(kNumRegs * D, 0.0f);
        for (int i = 0; i < kNumRegs; ++i) {
            std::vector<float> gdn(sp.R_ax_m, 0.0f), ghid(sp.d_hid_m, 0.0f), gax(sp.R_ax_m, 0.0f);
            for (int h = 0; h < H; ++h) {
                float gBm[3]{}, gcom = 0.0f, ggam = 0.0f;
                math_detail::S2LlgBwdAdd(&tp.Mmid[i*D+3*h], &tp.Bmix[i*D+3*h], m_comm[h], m_gamm[h],
                                         &gMcur[i*D+3*h], &gMmid[i*D+3*h], gBm, gcom, ggam);
                G_acc[sp.off_m_omm + h]  += gcom * 0.5f * math_detail::Sig(P[size_t(sp.off_m_omm + h)]);
                const float sg = math_detail::Sig(P[size_t(sp.off_m_gamm + h)]);
                G_acc[sp.off_m_gamm + h] += ggam * 0.8f * sg * (1.0f - sg);
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    G_acc[sp.off_m_bout + d] += gBm[q];
                    for (int r = 0; r < sp.R_ax_m; ++r) {
                        G_acc[sp.off_m_qout + d * sp.R_ax_m + r] += gBm[q] * tp.dn[size_t(i * sp.R_ax_m + r)];
                        gdn[r] += gBm[q] * P[size_t(sp.off_m_qout + d * sp.R_ax_m + r)];
                    }
                }
            }
            for (int r = 0; r < sp.R_ax_m; ++r) {
                gax[r] += gdn[r];
                G_acc[sp.off_m_bdn + r] += gdn[r];
                for (int k = 0; k < sp.d_hid_m; ++k) {
                    G_acc[sp.off_m_wdn + r * sp.d_hid_m + k] += gdn[r] * tp.hid[size_t(i * sp.d_hid_m + k)];
                    ghid[k] += gdn[r] * P[size_t(sp.off_m_wdn + r * sp.d_hid_m + k)];
                }
            }
            for (int k = 0; k < sp.d_hid_m; ++k) {
                const float gup = ghid[k] * math_detail::SiLUDeriv(tp.up_pre[size_t(i * sp.d_hid_m + k)]);
                G_acc[sp.off_m_bup + k] += gup;
                for (int r = 0; r < sp.R_ax_m; ++r) {
                    G_acc[sp.off_m_wup + k * sp.R_ax_m + r] += gup * tp.ax[size_t(i * sp.R_ax_m + r)];
                    gax[r] += gup * P[size_t(sp.off_m_wup + k * sp.R_ax_m + r)];
                }
            }
            for (int r = 0; r < sp.R_ax_m; ++r) {
                gax_phi[r] += gax[r];
                const int base = sp.off_m_pin + r * (2 * D);
                for (int d = 0; d < D; ++d) {
                    G_acc[base + d]     += gax[r] * tp.Mmid[i * D + d];
                    G_acc[base + D + d] += gax[r] * M0[i * D + d];
                    gMmid[i * D + d]    += gax[r] * P[size_t(base + d)];
                    gM0[i * D + d]      += gax[r] * P[size_t(base + D + d)];
                }
            }
        }

        // Macro Attention Backward -> gMin
        std::vector<float> gMin(kNumRegs * D, 0.0f);
        for (int h = 0; h < H; ++h) {
            const float* M = m_Mqk[h];
            const float vs = P[size_t(sp.off_m_vscale + h)];
            const float* rV = &P[size_t(sp.off_m_rV + h * 3)];
            float gu_all[kNumRegs][3]{};
            for (int i = 0; i < kNumRegs; ++i) {
                float gBa[3]{}, gcom = 0.0f, ggam = 0.0f;
                math_detail::S2LlgBwdAdd(&tp.Min[i*D+3*h], &tp.Battn[i*D+3*h], m_coma[h], m_gama[h],
                                         &gMmid[i*D+3*h], &gMin[i*D+3*h], gBa, gcom, ggam);
                G_acc[sp.off_m_oma + h] += gcom * 0.5f * math_detail::Sig(P[size_t(sp.off_m_oma + h)]);
                const float sg = math_detail::Sig(P[size_t(sp.off_m_gama + h)]);
                G_acc[sp.off_m_gama + h] += ggam * 0.8f * sg * (1.0f - sg);
                const float* u = &tp.attn_u[i * D + 3 * h];
                float ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                G_acc[sp.off_m_vscale + h] += gBa[0]*ru[0] + gBa[1]*ru[1] + gBa[2]*ru[2];
                const float gru[3] = {vs * gBa[0], vs * gBa[1], vs * gBa[2]};
                math_detail::Rot3BwdAdd(rV, u, gru, &G_acc[sp.off_m_rV + h * 3], gu_all[i]);
            }
            const float sb = math_detail::Sig(P[size_t(sp.off_m_beta + h)]);
            const float dbeta = 9.9f * sb * (1.0f - sb);
            for (int i = 0; i < kNumRegs; ++i) {
                const float* si = &tp.Min[i * D + 3 * h];
                const float qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                const float* Ai = &tp.attn_A[size_t((h * kNumRegs + i) * kNumRegs)];
                float gA[kNumRegs], dot_AgA = 0.0f;
                for (int j = 0; j < kNumRegs; ++j) {
                    const float* sj = &tp.Min[j * D + 3 * h];
                    gA[j] = gu_all[i][0]*sj[0] + gu_all[i][1]*sj[1] + gu_all[i][2]*sj[2];
                    dot_AgA += Ai[j] * gA[j];
                    for (int q = 0; q < 3; ++q) gMin[j * D + 3 * h + q] += Ai[j] * gu_all[i][q];
                }
                float gqi[3]{};
                for (int j = 0; j < kNumRegs; ++j) {
                    const float gz = Ai[j] * (gA[j] - dot_AgA);
                    gm_Emac[h][i * kNumRegs + j] += gz;
                    const float* sj = &tp.Min[j * D + 3 * h];
                    G_acc[sp.off_m_beta + h] += gz * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) * dbeta;
                    const float bgz = m_beta[h] * gz;
                    gqi[0] += bgz * sj[0]; gqi[1] += bgz * sj[1]; gqi[2] += bgz * sj[2];
                    gMin[j * D + 3*h + 0] += bgz * qi[0];
                    gMin[j * D + 3*h + 1] += bgz * qi[1];
                    gMin[j * D + 3*h + 2] += bgz * qi[2];
                }
                for (int a = 0; a < 3; ++a) {
                    for (int c = 0; c < 3; ++c) {
                        gm_Mqk[h][a * 3 + c] += gqi[a] * si[c];
                        gMin[i * D + 3 * h + c] += M[a * 3 + c] * gqi[a];
                    }
                }
            }
        }
        gMcur = std::move(gMin);
    }
    // Collapse macro stage-end grads
    for (int r = 0; r < sp.R_ax_m; ++r)
        for (int p = 0; p < kPhaseDim; ++p) G_acc[sp.off_m_pphi + r * kPhaseDim + p] += gax_phi[r] * l0.phi[p];
    for (int h = 0; h < H; ++h) {
        math_detail::MqkBwdAdd(&P[size_t(sp.off_m_mqk_abw + h * 5)], &P[size_t(sp.off_m_mqk_ang + h * 2)],
                               gm_Mqk[h], &G_acc[sp.off_m_mqk_abw + h * 5], &G_acc[sp.off_m_mqk_ang + h * 2]);
        for (int p = 0; p < 36; ++p) {
            const float ge = gm_Emac[h][p];
            G_acc[sp.off_m_ebias + p] += ge;
            for (int rk = 0; rk < sp.emacro_rank; ++rk) {
                G_acc[sp.off_m_eU + h * sp.emacro_rank + rk] += ge * P[size_t(sp.off_m_eV + rk * 36 + p)];
                G_acc[sp.off_m_eV + rk * 36 + p] += ge * P[size_t(sp.off_m_eU + h * sp.emacro_rank + rk)];
            }
        }
    }

    // 5. Macro Init S^2 projection backward + M_norm backward -> gM_raw
    for (int i = 0; i < kNumRegs * D; ++i) gM0[i] += gMcur[i];
    std::vector<float> gM_raw(kNumRegs * D, 0.0f);
    for (int r = 0; r < kNumRegs; ++r) {
        for (int h = 0; h < H; ++h) {
            const float* m0 = &M0[r * D + 3 * h];
            const float* gm = &gM0[r * D + 3 * h];
            const float dot = gm[0]*m0[0] + gm[1]*m0[1] + gm[2]*m0[2];
            const float inv = M0_inv[r * H + h];
            for (int q = 0; q < 3; ++q) {
                const float gx = (gm[q] - dot * m0[q]) * inv;
                gM_raw[r * D + 3 * h + q] += gx;
                G_acc[sp.off_m_tbias + r * D + 3 * h + q] += gx;
            }
        }
    }
    for (int g = 0; g < sp.mnorm_grp; ++g) {
        for (int r = 0; r < 4; ++r) {
            const float gn = gzval[size_t((kNumRegs + 2) * D + g * 4 + r)] / float(gsize);
            for (int h = g * gsize; h < (g + 1) * gsize; ++h) {
                const float sc = gn / M_raw_nrm[r * H + h];
                for (int q = 0; q < 3; ++q) gM_raw[r * D + 3 * h + q] += sc * M_raw[r * D + 3 * h + q];
            }
        }
    }

    // 6. Final Kadanoff Restriction Backward -> gScur
    std::vector<float> gScur(kNodes * D, 0.0f), gS0(kNodes * D, 0.0f);
    for (int i = 0; i < kNodes; ++i)
        for (int d = 0; d < D; ++d) gScur[i * D + d] += gM_glb[d] / float(kNodes);
    for (int r = 0; r < kNumRegs; ++r) {
        const float inv_l = 1.0f / float(Geo.reg_len[r]);
        for (int t = 0; t < Geo.reg_len[r]; ++t) {
            const int sq = Geo.reg_sq[r][t], sl = Geo.reg_slot[r][t];
            for (int h = 0; h < H; ++h) {
                const float* rv = &P[size_t(sp.off_vrot + (sl * H + h) * 3)];
                const float gy[3] = {
                    inv_l * gM_raw[r * D + 3*h + 0],
                    inv_l * gM_raw[r * D + 3*h + 1],
                    inv_l * gM_raw[r * D + 3*h + 2]
                };
                math_detail::Rot3BwdAdd(rv, &S_fin[sq * D + 3 * h], gy,
                                        &G_acc[sp.off_vrot + (sl * H + h) * 3],
                                        &gScur[sq * D + 3 * h]);
            }
        }
    }

    // Helper for micro-stage backward
    float gEfull_st[2][kMaxH][kNodes * kNodes]{};
    float gMqk_st[2][kMaxH][9]{};
    auto bwd_micro = [&](int tk, int s) {
        const auto& tp = mtape[size_t(tk)];
        const auto& b = sp.blk[s];
        std::vector<float> gSmid(kNodes * D, 0.0f);
        for (int i = 0; i < kNodes; ++i) {
            std::vector<float> gdn(sp.R_ax, 0.0f), ghid(sp.d_hid, 0.0f), gax(sp.R_ax, 0.0f);
            for (int h = 0; h < H; ++h) {
                float gBm[3]{}, gcom = 0.0f, ggam = 0.0f;
                math_detail::S2LlgBwdAdd(&tp.Smid[i*D+3*h], &tp.Bmix[i*D+3*h], com_m_st[s][h], gam_m_st[s][h],
                                         &gScur[i*D+3*h], &gSmid[i*D+3*h], gBm, gcom, ggam);
                G_acc[b.omega_m + h] += gcom * 0.5f * math_detail::Sig(P[size_t(b.omega_m + h)]);
                const float sg = math_detail::Sig(P[size_t(b.gamma_m + h)]);
                G_acc[b.gamma_m + h] += ggam * 0.8f * sg * (1.0f - sg);
                for (int q = 0; q < 3; ++q) {
                    const int d = 3 * h + q;
                    G_acc[b.b_out + d] += gBm[q];
                    for (int r = 0; r < sp.R_ax; ++r) {
                        G_acc[b.Q_out + d * sp.R_ax + r] += gBm[q] * tp.dn[size_t(i * sp.R_ax + r)];
                        gdn[r] += gBm[q] * P[size_t(b.Q_out + d * sp.R_ax + r)];
                    }
                }
            }
            for (int r = 0; r < sp.R_ax; ++r) {
                gax[r] += gdn[r];
                G_acc[b.b_dn + r] += gdn[r];
                for (int k = 0; k < sp.d_hid; ++k) {
                    G_acc[b.W_dn + r * sp.d_hid + k] += gdn[r] * tp.hid[size_t(i * sp.d_hid + k)];
                    ghid[k] += gdn[r] * P[size_t(b.W_dn + r * sp.d_hid + k)];
                }
            }
            for (int k = 0; k < sp.d_hid; ++k) {
                const float gup = ghid[k] * math_detail::SiLUDeriv(tp.up_pre[size_t(i * sp.d_hid + k)]);
                G_acc[b.b_up + k] += gup;
                for (int r = 0; r < sp.R_ax; ++r) {
                    G_acc[b.W_up + k * sp.R_ax + r] += gup * tp.ax[size_t(i * sp.R_ax + r)];
                    gax[r] += gup * P[size_t(b.W_up + k * sp.R_ax + r)];
                }
            }
            for (int r = 0; r < sp.R_ax; ++r) {
                const int base = b.P_in + r * (2 * D);
                for (int d = 0; d < D; ++d) {
                    G_acc[base + d]     += gax[r] * tp.Smid[i * D + d];
                    G_acc[base + D + d] += gax[r] * S0[i * D + d];
                    gSmid[i * D + d]    += gax[r] * P[size_t(base + d)];
                    gS0[i * D + d]      += gax[r] * P[size_t(base + D + d)];
                }
            }
        }
        std::vector<float> gSin(kNodes * D, 0.0f);
        for (int h = 0; h < H; ++h) {
            const float* M = Mqk_st[s][h];
            const float vs = P[size_t(b.v_scale + h)];
            const float* rV = &P[size_t(b.r_V + h * 3)];
            float gu_all[kNodes][3]{};
            for (int i = 0; i < kNodes; ++i) {
                float gBa[3]{}, gcom = 0.0f, ggam = 0.0f;
                math_detail::S2LlgBwdAdd(&tp.Sin[i*D+3*h], &tp.Battn[i*D+3*h], com_a_st[s][h], gam_a_st[s][h],
                                         &gSmid[i*D+3*h], &gSin[i*D+3*h], gBa, gcom, ggam);
                G_acc[b.omega_a + h] += gcom * 0.5f * math_detail::Sig(P[size_t(b.omega_a + h)]);
                const float sg = math_detail::Sig(P[size_t(b.gamma_a + h)]);
                G_acc[b.gamma_a + h] += ggam * 0.8f * sg * (1.0f - sg);
                const float* u = &tp.attn_u[i * D + 3 * h];
                float ru[3];
                math_detail::Rot3Fwd(rV, u, ru);
                G_acc[b.v_scale + h] += gBa[0]*ru[0] + gBa[1]*ru[1] + gBa[2]*ru[2];
                const float gru[3] = {vs * gBa[0], vs * gBa[1], vs * gBa[2]};
                math_detail::Rot3BwdAdd(rV, u, gru, &G_acc[b.r_V + h * 3], gu_all[i]);
            }
            const float sb = math_detail::Sig(P[size_t(b.beta + h)]);
            const float dbeta = 9.9f * sb * (1.0f - sb);
            for (int i = 0; i < kNodes; ++i) {
                const float* si = &tp.Sin[i * D + 3 * h];
                const float qi[3] = {
                    M[0]*si[0] + M[1]*si[1] + M[2]*si[2],
                    M[3]*si[0] + M[4]*si[1] + M[5]*si[2],
                    M[6]*si[0] + M[7]*si[1] + M[8]*si[2]
                };
                const float* Ai = &tp.attn_A[size_t((h * kNodes + i) * kNodes)];
                float gA[kNodes], dot_AgA = 0.0f;
                for (int j = 0; j < kNodes; ++j) {
                    const float* sj = &tp.Sin[j * D + 3 * h];
                    gA[j] = gu_all[i][0]*sj[0] + gu_all[i][1]*sj[1] + gu_all[i][2]*sj[2];
                    dot_AgA += Ai[j] * gA[j];
                    for (int q = 0; q < 3; ++q) gSin[j * D + 3 * h + q] += Ai[j] * gu_all[i][q];
                }
                float gqi[3]{};
                const uint64_t gm = l0.gmask[i];
                for (int j = 0; j < kNodes; ++j) {
                    const float gz = Ai[j] * (gA[j] - dot_AgA);
                    gEfull_st[s][h][i * kNodes + j] += gz;
                    const int gc = int((gm >> (2 * j)) & 3ULL);
                    if (gc > 0) G_acc[b.w_gauge + h * kGaugeLinks + (gc - 1)] += gz;
                    const float* sj = &tp.Sin[j * D + 3 * h];
                    G_acc[b.beta + h] += gz * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) * dbeta;
                    const float bgz = beta_st[s][h] * gz;
                    gqi[0] += bgz * sj[0]; gqi[1] += bgz * sj[1]; gqi[2] += bgz * sj[2];
                    gSin[j * D + 3*h + 0] += bgz * qi[0];
                    gSin[j * D + 3*h + 1] += bgz * qi[1];
                    gSin[j * D + 3*h + 2] += bgz * qi[2];
                }
                for (int a = 0; a < 3; ++a) {
                    for (int c = 0; c < 3; ++c) {
                        gMqk_st[s][h][a * 3 + c] += gqi[a] * si[c];
                        gSin[i * D + 3 * h + c] += M[a * 3 + c] * gqi[a];
                    }
                }
            }
        }
        gScur = std::move(gSin);
    };

    for (int k = K2 - 1; k >= 0; --k) bwd_micro(K1 + k, 1);

    // 7. V-Cycle Backward
    if (has_vc) {
        std::vector<float> gS_pre(kNodes * D, 0.0f);
        std::vector<float> gM_vc(kVcNodes * D, 0.0f);
        for (int i = 0; i < kNodes; ++i) {
            for (int h = 0; h < H; ++h) {
                const float c_om = 0.5f * math_detail::Sp(P[size_t(sp.off_om_vc + h)]);
                const float gam  = 0.8f * math_detail::Sig(P[size_t(sp.off_gam_vc + h)]);
                float gB[3]{}, gcom = 0.0f, ggam = 0.0f;
                math_detail::S2LlgBwdAdd(&S_pre_vc[i*D+3*h], &B_vc[i*D+3*h], c_om, gam,
                                         &gScur[i*D+3*h], &gS_pre[i*D+3*h], gB, gcom, ggam);
                G_acc[sp.off_om_vc + h] += gcom * 0.5f * math_detail::Sig(P[size_t(sp.off_om_vc + h)]);
                const float sg = math_detail::Sig(P[size_t(sp.off_gam_vc + h)]);
                G_acc[sp.off_gam_vc + h] += ggam * 0.8f * sg * (1.0f - sg);
                for (int c = 0; c < kVcChans; ++c) {
                    const float wc = P[size_t(sp.off_wvc + h * kVcChans + c)];
                    const int i0 = Geo.vc_idx[i][c][0], i1 = Geo.vc_idx[i][c][1];
                    const float w0 = Geo.vc_wt[i][c][0], w1 = Geo.vc_wt[i][c][1];
                    for (int q = 0; q < 3; ++q) {
                        const float mv = w0 * M_vc[i0 * D + 3 * h + q] + w1 * M_vc[i1 * D + 3 * h + q];
                        G_acc[sp.off_wvc + h * kVcChans + c] += gB[q] * mv;
                        gM_vc[i0 * D + 3 * h + q] += gB[q] * wc * w0;
                        gM_vc[i1 * D + 3 * h + q] += gB[q] * wc * w1;
                    }
                }
            }
        }
        // Global & blot pool reverse
        for (int i = 0; i < kNodes; ++i)
            for (int d = 0; d < D; ++d) gS_pre[i * D + d] += gM_vc[7 * D + d] / float(kNodes);
        if (n_blots > 0) {
            const float ib = 1.0f / float(n_blots);
            for (int i = 1; i <= 24; ++i)
                if (smp.board[i] == 1 || smp.board[i] == -1)
                    for (int d = 0; d < D; ++d) gS_pre[i * D + d] += ib * gM_vc[6 * D + d];
        }
        for (int r = 0; r < kNumRegs; ++r) {
            const float inv_l = 1.0f / float(Geo.reg_len[r]);
            for (int t = 0; t < Geo.reg_len[r]; ++t) {
                const int sq = Geo.reg_sq[r][t], sl = Geo.reg_slot[r][t];
                for (int h = 0; h < H; ++h) {
                    const int roff = (sl < kVcUntied)
                        ? (sp.off_vrot_vc + (sl * H + h) * 3)
                        : (sp.off_vrot + (sl * H + h) * 3);
                    const float gy[3] = {
                        inv_l * gM_vc[r * D + 3*h + 0],
                        inv_l * gM_vc[r * D + 3*h + 1],
                        inv_l * gM_vc[r * D + 3*h + 2]
                    };
                    math_detail::Rot3BwdAdd(&P[size_t(roff)], &S_pre_vc[sq * D + 3 * h], gy,
                                            &G_acc[roff], &gS_pre[sq * D + 3 * h]);
                }
            }
        }
        gScur = std::move(gS_pre);
    }

    for (int k = K1 - 1; k >= 0; --k) bwd_micro(k, 0);

    // Stage-end spatial collapses (once per stage!)
    for (int s = 0; s < 2; ++s) {
        const auto& b = sp.blk[s];
        for (int h = 0; h < H; ++h) {
            math_detail::MqkBwdAdd(&P[size_t(b.mqk_abw + h * 5)], &P[size_t(b.mqk_ang + h * 2)],
                                   gMqk_st[s][h], &G_acc[b.mqk_abw + h * 5], &G_acc[b.mqk_ang + h * 2]);
            const float* upq = &P[size_t(b.U_pq + h * kNodes)];
            const float* upk = &P[size_t(b.U_pk + h * kNodes)];
            for (int i = 0; i < kNodes; ++i) {
                for (int j = 0; j < kNodes; ++j) {
                    const float ge = gEfull_st[s][h][i * kNodes + j];
                    G_acc[b.U_pq + h * kNodes + i] += ge * upk[j];
                    G_acc[b.U_pk + h * kNodes + j] += ge * upq[i];
                    for (int r = 0; r < kAnaOps; ++r) {
                        G_acc[b.U_e + h * kAnaOps + r] += ge * Geo.ana26_f32[r][i * kNodes + j];
                    }
                }
            }
        }
    }

    // 8. Embedding S^2 projection backward -> pos_emb, hopf_w
    for (int i = 0; i < kNodes * D; ++i) gS0[i] += gScur[i];
    for (int i = 0; i < kNodes; ++i) {
        for (int h = 0; h < H; ++h) {
            const float* s0 = &S0[i * D + 3 * h];
            const float* gs = &gS0[i * D + 3 * h];
            const float dot = gs[0]*s0[0] + gs[1]*s0[1] + gs[2]*s0[2];
            const float inv = e_inv[i * H + h];
            for (int q = 0; q < 3; ++q) {
                const int d = 3 * h + q;
                const float ge = (gs[q] - dot * s0[q]) * inv;
                G_acc[sp.off_pos_emb + i * D + d] += ge;
                for (int f = 0; f < kHopfFeats; ++f) {
                    const float fv = l0.df[i * kHopfFeats + f];
                    if (fv != 0.0f) G_acc[sp.off_hopf_w + f * D + d] += ge * fv;
                }
            }
        }
    }
    return total_loss;
}

// Multithreaded Batch Forward+Backward (zero OpenMP dependency, runs cleanly on Apple Clang & GCC)
inline float ForwardBackwardBatch(const CirnoSpec& sp, const std::vector<float>& P,
                                  const BgTrainSample* samples, int B,
                                  std::vector<float>& G_out,
                                  float lam_eq = 2.0f, float lam_cf = 1.0f,
                                  int n_threads = 8) {
    G_out.assign(size_t(sp.total_params), 0.0f);
    if (B <= 0) return 0.0f;
    const float inv_B = 1.0f / float(B);
    const int nt = std::max(1, std::min(n_threads, B));
    if (nt == 1) {
        double loss_sum = 0.0;
        for (int i = 0; i < B; ++i) {
            loss_sum += ForwardBackwardSingle(sp, P, samples[i], G_out.data(), lam_eq, lam_cf, inv_B);
        }
        return float(loss_sum * double(inv_B));
    }

    std::vector<std::vector<float>> G_tls(size_t(nt), std::vector<float>(size_t(sp.total_params), 0.0f));
    std::vector<double> L_tls(size_t(nt), 0.0);
    std::vector<std::thread> workers;
    workers.reserve(size_t(nt - 1));
    auto worker_fn = [&](int tid) {
        const int i0 = (B * tid) / nt;
        const int i1 = (B * (tid + 1)) / nt;
        float* gbuf = G_tls[size_t(tid)].data();
        double ls = 0.0;
        for (int i = i0; i < i1; ++i) {
            ls += ForwardBackwardSingle(sp, P, samples[i], gbuf, lam_eq, lam_cf, inv_B);
        }
        L_tls[size_t(tid)] = ls;
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(worker_fn, t);
    worker_fn(0);
    for (auto& w : workers) w.join();

    double total_loss = 0.0;
    for (int t = 0; t < nt; ++t) {
        total_loss += L_tls[size_t(t)];
        const float* gt = G_tls[size_t(t)].data();
        for (int p = 0; p < sp.total_params; ++p) G_out[size_t(p)] += gt[p];
    }
    return float(total_loss * double(inv_B));
}

// -----------------------------------------------------------------------------
// Bit-Accurate Q1.15 & Per-Span Symmetric INT8 Parity Evaluation
// -----------------------------------------------------------------------------
struct QuantParityRes {
    double mae_fp32 = 0.0, mae_q15 = 0.0, mae_int8 = 0.0;
    double max_deq_q15 = 0.0, max_deq_int8 = 0.0;
    double max_norm_err = 0.0;
};

inline QuantParityRes RunQuantParity(const CirnoSpec& sp, const std::vector<float>& P,
                                     const std::vector<BgTrainSample>& probe) {
    // Mars v4 per-row symmetric INT8 weight quantization on matrices (>95% of params = 31.5 KB!),
    // keeping tiny 1D scalar parameters/angles (mqk_ang, beta, omega, gamma, biases) in Q1.15!
    std::vector<float> P8(P.size());
    for (const auto& s : sp.spans) {
        if (s.is_mat) {
            for (int r = 0; r < s.rows; ++r) {
                const int row_off = s.off + r * s.cols;
                float amax = 1e-6f;
                for (int c = 0; c < s.cols; ++c) amax = std::max(amax, std::fabs(P[size_t(row_off + c)]));
                const float sc = 127.0f / amax, isc = amax / 127.0f;
                for (int c = 0; c < s.cols; ++c) {
                    long long qi = std::clamp(std::llround(double(P[size_t(row_off + c)] * sc)), -127LL, 127LL);
                    P8[size_t(row_off + c)] = float(double(qi) * double(isc));
                }
            }
        } else {
            for (int i = 0; i < s.len; ++i) P8[size_t(s.off + i)] = P[size_t(s.off + i)];
        }
    }

    QuantParityRes res{};
    const int N = int(probe.size());
    for (int i = 0; i < N; ++i) {
        const double t_eq = (2.0 * probe[size_t(i)].probs[0] - 1.0)
                          + (probe[size_t(i)].probs[1] - probe[size_t(i)].probs[3])
                          + (probe[size_t(i)].probs[2] - probe[size_t(i)].probs[4]);
        auto r32 = ForwardLossFp64(sp, P,  probe[size_t(i)], 2.0, 1.0, false);
        auto r15 = ForwardLossFp64(sp, P,  probe[size_t(i)], 2.0, 1.0, true);
        auto r8  = ForwardLossFp64(sp, P8, probe[size_t(i)], 2.0, 1.0, true);
        res.mae_fp32 += std::fabs(r32.eq_cl - t_eq);
        res.mae_q15  += std::fabs(r15.eq_cl - t_eq);
        res.mae_int8 += std::fabs(r8.eq_cl  - t_eq);
        res.max_deq_q15  = std::max(res.max_deq_q15,  std::fabs(r32.eq_cl - r15.eq_cl));
        res.max_deq_int8 = std::max(res.max_deq_int8, std::fabs(r32.eq_cl - r8.eq_cl));
        res.max_norm_err = std::max(res.max_norm_err, std::max(r15.max_norm_err, r8.max_norm_err));
    }
    if (N > 0) {
        res.mae_fp32 /= double(N);
        res.mae_q15  /= double(N);
        res.mae_int8 /= double(N);
    }
    return res;
}

// -----------------------------------------------------------------------------
// Mars v4 6-Gate Deterministic Verification Suite
// -----------------------------------------------------------------------------
inline bool RunVerificationGates(const CirnoSpec& full_sp, const std::vector<float>& full_P,
                                 const ExactBearoffSolver* bearoff = nullptr) {
    InitBgGeoTables();
    bool ok = true;
    std::printf("================================================================================\n");
    std::printf("CIRNO9BG 6-GATE MATHEMATICAL & NUMERICAL VERIFICATION SUITE\n");

    // Gate 0: Parameter Cap (<= 32,000) & Startup Lowdin Orthonormality
    {
        const bool p_ok = (full_sp.total_params <= kMaxParamCap) && (GeoTables().ortho_err <= 1e-10);
        std::printf("  [Gate 1/6 Budget & Lowdin Basis] %d params (<= %d | %.2f KB Q1.15 / %.2f KB INT8) | ortho_err=%.2e -> [%s]\n",
                    full_sp.total_params, kMaxParamCap,
                    full_sp.total_params * 2.0 / 1024.0, full_sp.total_params / 1024.0,
                    GeoTables().ortho_err, p_ok ? "PASS" : "FAIL");
        ok = ok && p_ok;
    }

    // Gate 2: Layer-0 Bounds, Disjoint 2-Bit Gauge Links & Movegen Invariants
    {
        std::mt19937 rng(20261226u);
        Board b = kStartingBoard;
        bool l0_ok = true;
        int checked = 0;
        std::vector<Board> mvs;
        for (int g = 0; g < 12; ++g) {
            b = kStartingBoard;
            for (int t = 0; t < 40 && CheckGameOver(b) == 0; ++t) {
                Layer0BgOut l0;
                RunLayer0Bg(b, l0);
                for (float v : l0.df) if (!(v >= -1.0001f && v <= 1.0001f)) l0_ok = false;
                for (float v : l0.phi) if (!(v >= -1.0001f && v <= 1.0001f)) l0_ok = false;
                const int d1 = int(rng() % 6) + 1, d2 = int(rng() % 6) + 1;
                GenerateLegalMoves(b, d1, d2, mvs);
                if (mvs.empty()) l0_ok = false;
                for (const auto& nb : mvs) {
                    if (MyOnBoard(nb) > 15 || OppOnBoard(nb) > 15) l0_ok = false;
                }
                b = FlipBoard(mvs[rng() % mvs.size()]);
                ++checked;
            }
        }
        std::printf("  [Gate 2/6 Layer-0 & Movegen    ] %d states checked (bounds [-1,1], 15-checker conservation) -> [%s]\n",
                    checked, l0_ok ? "PASS" : "FAIL");
        ok = ok && l0_ok;
    }

    // Gate 3: 128-Loop Native S^2 Unitarity (K1=64, K2=64, Km=64) + MP-2S & 12-FLOP Dyadic Gate
    {
        CirnoSpec tiny = CirnoSpec::Build(0);
        auto Pt = InitParams(tiny, 777u);
        BgTrainSample smp; smp.board = kStartingBoard; smp.probs[0] = 0.52f; smp.probs[1] = 0.14f; smp.probs[3] = 0.12f;
        auto r128 = ForwardLossFp64(tiny, Pt, smp, 2.0, 1.0, false, 64, 64, 64);
        const bool u_ok = (r128.max_norm_err <= 1e-11 && std::isfinite(r128.eq_cl));
        const bool m_ok = opt::VerifyMp2sAndDyadicGates(false);
        std::printf("  [Gate 3/6 128-Loop S^2 & MP-2S ] 128-tick |norm-1|=%.2e | MP-2S+Dyadic=%s -> [%s]\n",
                    r128.max_norm_err, m_ok ? "PASS" : "FAIL", (u_ok && m_ok) ? "PASS" : "FAIL");
        ok = ok && u_ok && m_ok;
    }

    // Gate 4: Exact FP64 Central-Difference Gradcheck across EVERY parameter span on Tiny spec!
    {
        CirnoSpec tiny = CirnoSpec::Build(0);
        auto Pt = InitParams(tiny, 12345u);
        std::vector<BgTrainSample> batch(2);
        batch[0].board = kStartingBoard;
        batch[0].probs[0] = 0.54f; batch[0].probs[1] = 0.16f; batch[0].probs[2] = 0.01f;
        batch[0].probs[3] = 0.12f; batch[0].probs[4] = 0.01f;
        batch[0].cf[0] = 0.12f; batch[0].cf[1] = 0.08f; batch[0].cf[2] = 0.20f; batch[0].cf[3] = -0.02f;
        batch[0].has_cf = 1; batch[0].weight = 1.0f;

        // Asymmetric contact board with blots & bar
        batch[1].board = {1, -2, 1, 0, -1, 3, 4, 0, 2, -2, 0, 1, -3, 2, 0, 0, -2, 0, -1, -2, 1, 0, 0, 0, 0, 1};
        batch[1].probs[0] = 0.38f; batch[1].probs[1] = 0.09f; batch[1].probs[2] = 0.005f;
        batch[1].probs[3] = 0.22f; batch[1].probs[4] = 0.02f;
        batch[1].cf[0] = -0.35f; batch[1].cf[1] = -0.28f; batch[1].cf[2] = -0.22f; batch[1].cf[3] = -0.45f;
        batch[1].has_cf = 1; batch[1].weight = 1.2f;

        std::vector<float> G_an;
        const float loss_f32 = ForwardBackwardBatch(tiny, Pt, batch.data(), 2, G_an, 2.0f, 1.0f, 1);
        const double loss_f64 = 0.5 * (ForwardLossFp64(tiny, Pt, batch[0], 2.0, 1.0, false).loss
                                     + ForwardLossFp64(tiny, Pt, batch[1], 2.0, 1.0, false).loss);

        double max_rel = 0.0;
        std::string worst_span;
        constexpr double eps = 1e-4;
        for (const auto& s : tiny.spans) {
            const int n_chk = std::min(3, s.len);
            for (int k = 0; k < n_chk; ++k) {
                const int idx = s.off + (k * s.len) / n_chk;
                const float orig = Pt[size_t(idx)];
                Pt[size_t(idx)] = float(double(orig) + eps);
                const double lp = 0.5 * (ForwardLossFp64(tiny, Pt, batch[0], 2.0, 1.0, false).loss
                                       + ForwardLossFp64(tiny, Pt, batch[1], 2.0, 1.0, false).loss);
                Pt[size_t(idx)] = float(double(orig) - eps);
                const double lm = 0.5 * (ForwardLossFp64(tiny, Pt, batch[0], 2.0, 1.0, false).loss
                                       + ForwardLossFp64(tiny, Pt, batch[1], 2.0, 1.0, false).loss);
                Pt[size_t(idx)] = orig;
                const double g_fd = (lp - lm) / (2.0 * eps);
                const double g_a  = double(G_an[size_t(idx)]);
                const double denom = std::max(1e-4, std::fabs(g_fd) + std::fabs(g_a));
                const double rel = std::fabs(g_a - g_fd) / denom;
                if (rel > max_rel) { max_rel = rel; worst_span = s.name; }
            }
        }
        const double dloss = std::fabs(double(loss_f32) - loss_f64);
        const bool g_ok = (max_rel <= 2e-3 && dloss <= 1e-4);
        std::printf("  [Gate 4/6 FP64 Central Gradchk ] %zu spans | max_rel=%.2e (%s) | |dLoss|=%.2e -> [%s]\n",
                    tiny.spans.size(), max_rel, worst_span.c_str(), dloss, g_ok ? "PASS" : "FAIL");
        ok = ok && g_ok;
    }

    // Gate 5: Pre-Folded Fast CPU vs Exact FP64 Oracle + Q1.15 / INT8 Parity
    {
        CirnoCpuModel mod;
        mod.Init(full_sp, full_P);
        std::vector<BgTrainSample> probe(4);
        probe[0].board = kStartingBoard; probe[0].probs[0] = 0.52f;
        probe[1].board = {1, -2, 1, 0, -1, 3, 4, 0, 2, -2, 0, 1, -3, 2, 0, 0, -2, 0, -1, -2, 1, 0, 0, 0, 0, 1}; probe[1].probs[0] = 0.40f;
        probe[2].board = {0, 3, 4, 3, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -3, -3, -3, -2, -2, 0}; probe[2].probs[0] = 0.55f;
        probe[3].board = {0, -2, -2, 0, 0, 3, 4, 2, 2, 0, 0, 0, -3, 2, 0, 0, 0, -2, 0, -3, 0, 0, 0, 2, 0, 0}; probe[3].probs[0] = 0.60f;
        double max_df32 = 0.0;
        for (const auto& smp : probe) {
            auto f64 = ForwardLossFp64(full_sp, full_P, smp, 2.0, 1.0, false);
            auto f32 = mod.EvalNeural(smp.board);
            max_df32 = std::max(max_df32, std::fabs(double(f32.cl_equity) - f64.eq_cl));
        }
        auto qp = RunQuantParity(full_sp, full_P, probe);
        // Backgammon cubeless equity spans [-3, +3] (width 6): dQ1.15 < 5e-3 (0.08%), dINT8 < 0.08 (1.3%)
        const bool q_ok = (max_df32 < 1e-4 && qp.max_deq_q15 < 5e-3 && qp.max_deq_int8 < 0.08 && qp.max_norm_err < 1e-3);
        std::printf("  [Gate 5/6 FastCPU/Q1.15/INT8   ] FastvsF64=%.2e | dQ1.15=%.2e | dINT8=%.2e | norm=%.2e -> [%s]\n",
                    max_df32, qp.max_deq_q15, qp.max_deq_int8, qp.max_norm_err, q_ok ? "PASS" : "FAIL");
        ok = ok && q_ok;
    }

    // Gate 6: Exact 1-Sided Bearoff Solver Sanity
    {
        bool bo_ok = true;
        if (bearoff && bearoff->IsReady()) {
            // Non-trivial symmetric 6-checker bearoff: on roll > 50%, post-move < 50%, sum == 1.0!
            Board sym{}; sym[4] = 2; sym[5] = 2; sym[6] = 2; sym[19] = -2; sym[20] = -2; sym[21] = -2;
            float p_pre[5], p_post[5];
            bearoff->LookupProbs(sym, false, p_pre);
            bearoff->LookupProbs(sym, true,  p_post);
            const double sum_sym = double(p_pre[0]) + double(p_post[0]);
            bo_ok = (p_pre[0] > 0.55f && p_pre[0] < 0.85f && p_post[0] > 0.15f && p_post[0] < 0.45f
                     && std::fabs(sum_sym - 1.0) < 1e-5);
            std::printf("  [Gate 6/6 Exact Bearoff Solver ] sym(6chk 4-6pt): pre=%.4f post=%.4f sum=%.6f -> [%s]\n",
                        p_pre[0], p_post[0], sum_sym, bo_ok ? "PASS" : "FAIL");
        } else {
            std::printf("  [Gate 6/6 Exact Bearoff Solver ] skipped (not loaded)\n");
        }
        ok = ok && bo_ok;
    }

    std::printf("================================================================================\n");
    std::printf("OVERALL 6-GATE VERDICT: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok;
}

} // namespace cirno9bg
