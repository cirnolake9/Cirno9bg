// =============================================================================
// Cirno9bg — RTX 5090 (sm_120 Blackwell GB202) End-to-End GPU Autograd Trainer
//
// Mars v4 Training Architecture:
//   - TF32 Tensor Cores (CUBLAS_TF32_TENSOR_OP_MATH) for Reaction MLP & Readouts
//   - Full FP32 accumulation (zero FP16 gradient underflow!)
//   - Zero-checkpoint in-register d_s2_llg_bwd & d_rot3_bwd VJP recomputation
//   - Single-warp 32-lane __shfl_sync 26-node Attention forward & backward
//   - Precomputed reverse-CSR gathers for Kadanoff V-Cycle & Restriction (0 atomics!)
//   - Static S0 / M0 / phi skip hoisting + MP-2S(p=1/4, rms_graft) + WSD 1-sqrt(q) + SWA
//   - Built-in Gate 4 GPU-vs-FP64 central-difference gradcheck (--gradcheck)
// =============================================================================
#include "backgammon.h"
#include "cirno9bg_cpu_ref.h"
#include "mp2s_optimizer.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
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

#define CUBLAS_CHECK(call)                                                                         \
    do {                                                                                           \
        cublasStatus_t st__ = (call);                                                              \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(st__), __FILE__, __LINE__);     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace cirno9bg {
namespace train_gpu {

constexpr int kH       = 24;
constexpr int kD       = 72;
constexpr int kN       = 26;
constexpr int kRax     = 16;
constexpr int kDhid    = 48;
constexpr int kRaxM    = 12;
constexpr int kDhidM   = 32;
constexpr int kValFeat = 592;
constexpr int kRro     = 18;
constexpr int kEmRank  = 8;

struct BinaryBgHeader {
    uint32_t magic = 0x31443943u; // "C9D1"
    uint32_t version = 1u;
    uint32_t count = 0u;
    uint32_t flags = 0u;
};

struct DeviceTrainSample {
    float    df[kN * kHopfFeats];
    uint64_t gmask[kN];
    float    phi[kPhaseDim];
    uint8_t  omask[8];
    uint32_t blot_mask;
    float    t6[6];
    float    t_eq;
    float    t_cf[4];
    uint8_t  has_cf;
    float    weight;
};

// L1-cached __device__ geometry & precomputed reverse-CSR scatter/gather tables
struct DeviceTrainGeo {
    float ana26[kAnaOps][kN * kN];
    int   reg_len[kNumRegs];
    int   reg_sq[kNumRegs][16];
    int   reg_slot[kNumRegs][16];
    int   vc_idx[kN][kVcChans][2];
    float vc_wt[kN][kVcChans][2];
    int   sq_reg_cnt[kN];
    int   sq_reg_id[kN][4];
    int   sq_reg_slot[kN][4];
    float sq_reg_invl[kN][4];
};

__device__ DeviceTrainGeo d_tgeo;

struct ParamOffs {
    int off_pos_emb, off_hopf_w;
    MicroBlkOff blk[2];
    int off_vrot, off_vrot_vc, off_wvc, off_om_vc, off_gam_vc;
    int off_m_tbias, off_m_mqk_abw, off_m_mqk_ang, off_m_vscale, off_m_rV;
    int off_m_ebias, off_m_eU, off_m_eV, off_m_beta, off_m_oma, off_m_gama;
    int off_m_pin, off_m_pphi, off_m_wup, off_m_bup, off_m_wdn, off_m_bdn;
    int off_m_qout, off_m_bout, off_m_omm, off_m_gamm;
    int off_V_ro, off_W_fg, off_W_fb;
    int off_W_plin, off_W_pres, off_W_pphi, off_b_p;
    int off_W_clin, off_W_cres, off_W_cphi, off_b_c;
};

inline ParamOffs MakeOffs(const CirnoSpec& sp) {
    ParamOffs o{};
    o.off_pos_emb = sp.off_pos_emb; o.off_hopf_w = sp.off_hopf_w;
    o.blk[0] = sp.blk[0]; o.blk[1] = sp.blk[1];
    o.off_vrot = sp.off_vrot; o.off_vrot_vc = sp.off_vrot_vc;
    o.off_wvc = sp.off_wvc; o.off_om_vc = sp.off_om_vc; o.off_gam_vc = sp.off_gam_vc;
    o.off_m_tbias = sp.off_m_tbias; o.off_m_mqk_abw = sp.off_m_mqk_abw; o.off_m_mqk_ang = sp.off_m_mqk_ang;
    o.off_m_vscale = sp.off_m_vscale; o.off_m_rV = sp.off_m_rV;
    o.off_m_ebias = sp.off_m_ebias; o.off_m_eU = sp.off_m_eU; o.off_m_eV = sp.off_m_eV;
    o.off_m_beta = sp.off_m_beta; o.off_m_oma = sp.off_m_oma; o.off_m_gama = sp.off_m_gama;
    o.off_m_pin = sp.off_m_pin; o.off_m_pphi = sp.off_m_pphi;
    o.off_m_wup = sp.off_m_wup; o.off_m_bup = sp.off_m_bup;
    o.off_m_wdn = sp.off_m_wdn; o.off_m_bdn = sp.off_m_bdn;
    o.off_m_qout = sp.off_m_qout; o.off_m_bout = sp.off_m_bout;
    o.off_m_omm = sp.off_m_omm; o.off_m_gamm = sp.off_m_gamm;
    o.off_V_ro = sp.off_V_ro; o.off_W_fg = sp.off_W_fg; o.off_W_fb = sp.off_W_fb;
    o.off_W_plin = sp.off_W_plin; o.off_W_pres = sp.off_W_pres; o.off_W_pphi = sp.off_W_pphi; o.off_b_p = sp.off_b_p;
    o.off_W_clin = sp.off_W_clin; o.off_W_cres = sp.off_W_cres; o.off_W_cphi = sp.off_W_cphi; o.off_b_c = sp.off_b_c;
    return o;
}

// -----------------------------------------------------------------------------
// Zero-Checkpoint In-Register Device Primitives
// -----------------------------------------------------------------------------
__device__ __forceinline__ float d_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sp(float x)  { return (x > 20.0f) ? x : log1pf(expf(x)); }
__device__ __forceinline__ float d_silu(float x) { return x * d_sig(x); }
__device__ __forceinline__ float d_silu_d(float x) {
    const float s = d_sig(x);
    return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ void d_rot3_fwd(const float v[3], const float s[3], float y[3]) {
    const float d  = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    const float a0 = v[1]*s[2] - v[2]*s[1], a1 = v[2]*s[0] - v[0]*s[2], a2 = v[0]*s[1] - v[1]*s[0];
    const float b0 = v[1]*a2 - v[2]*a1,     b1 = v[2]*a0 - v[0]*a2,     b2 = v[0]*a1 - v[1]*a0;
    y[0] = s[0] + 2.0f * d * (a0 + b0);
    y[1] = s[1] + 2.0f * d * (a1 + b1);
    y[2] = s[2] + 2.0f * d * (a2 + b2);
}

__device__ __forceinline__ void d_rot3_bwd(const float v[3], const float s[3], const float gy[3],
                                           float gv[3], float gs[3]) {
    const float v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    const float d  = 1.0f / (1.0f + v2);
    const float a0 = v[1]*s[2] - v[2]*s[1], a1 = v[2]*s[0] - v[0]*s[2], a2 = v[0]*s[1] - v[1]*s[0];
    const float b0 = v[1]*a2 - v[2]*a1,     b1 = v[2]*a0 - v[0]*a2,     b2 = v[0]*a1 - v[1]*a0;
    const float gd = 2.0f * (gy[0]*(a0+b0) + gy[1]*(a1+b1) + gy[2]*(a2+b2));
    const float dv = -2.0f * gd * d * d;
    gv[0] += dv * v[0]; gv[1] += dv * v[1]; gv[2] += dv * v[2];
    const float gc0 = 2.0f * d * gy[0], gc1 = 2.0f * d * gy[1], gc2 = 2.0f * d * gy[2];
    gv[0] += a1*gc2 - a2*gc1; gv[1] += a2*gc0 - a0*gc2; gv[2] += a0*gc1 - a1*gc0;
    const float ga0 = gc0 + (gc1*v[2] - gc2*v[1]);
    const float ga1 = gc1 + (gc2*v[0] - gc0*v[2]);
    const float ga2 = gc2 + (gc0*v[1] - gc1*v[0]);
    gv[0] += s[1]*ga2 - s[2]*ga1; gv[1] += s[2]*ga0 - s[0]*ga2; gv[2] += s[0]*ga1 - s[1]*ga0;
    gs[0] += gy[0] + (ga1*v[2] - ga2*v[1]);
    gs[1] += gy[1] + (ga2*v[0] - ga0*v[2]);
    gs[2] += gy[2] + (ga0*v[1] - ga1*v[0]);
}

__device__ __forceinline__ void d_s2_llg_fwd(const float s[3], const float B[3], float c_om, float gam, float out[3]) {
    constexpr float inv_u2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float alpha = c_om * rsqrtf(1.0f + c_om * c_om * b2 * inv_u2);
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    d_rot3_fwd(r, s, sr);
    const float sig = 0.5f * gam * rsqrtf(1.0f + b2);
    const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
    const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
    const float c1 = p0 * p0 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
    out[0] = (c1 * sr[0] + c2 * p[0]) * inv_den;
    out[1] = (c1 * sr[1] + c2 * p[1]) * inv_den;
    out[2] = (c1 * sr[2] + c2 * p[2]) * inv_den;
}

__device__ __forceinline__ void d_s2_llg_bwd(const float s[3], const float B[3], float c_om, float gam,
                                             const float gout[3], float gs[3], float gB[3],
                                             float& gc_om, float& ggam) {
    constexpr float inv_u2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t  = rsqrtf(1.0f + c_om * c_om * b2 * inv_u2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    d_rot3_fwd(r, s, sr);
    const float ib = rsqrtf(1.0f + b2);
    const float sig = 0.5f * gam * ib;
    const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
    const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
    const float c1 = p0 * p0 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
    const float so[3] = {(c1*sr[0] + c2*p[0])*inv_den, (c1*sr[1] + c2*p[1])*inv_den, (c1*sr[2] + c2*p[2])*inv_den};

    const float gden = -(gout[0]*so[0] + gout[1]*so[1] + gout[2]*so[2]) * inv_den;
    const float gn[3] = {gout[0]*inv_den, gout[1]*inv_den, gout[2]*inv_den};
    const float gc1 = gn[0]*sr[0] + gn[1]*sr[1] + gn[2]*sr[2];
    const float gc2 = gn[0]*p[0]  + gn[1]*p[1]  + gn[2]*p[2];
    const float gps = 2.0f * gc2 + 2.0f * p0 * gden;
    const float gp0 = 2.0f * p0 * gc1 + 2.0f * gc2 + (2.0f * p0 + 2.0f * ps) * gden;
    const float gp2 = -gc1 + gden + 0.25f * gp0;
    const float gsr[3] = {c1*gn[0] + gps*p[0], c1*gn[1] + gps*p[1], c1*gn[2] + gps*p[2]};
    const float gp[3]  = {c2*gn[0] + gps*sr[0] + 2.0f*gp2*p[0],
                          c2*gn[1] + gps*sr[1] + 2.0f*gp2*p[1],
                          c2*gn[2] + gps*sr[2] + 2.0f*gp2*p[2]};
    const float gpB = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
    ggam += 0.5f * ib * gpB;
    const float gBp = -sig * ib * ib * gpB;
    gB[0] += sig * gp[0] + gBp * B[0];
    gB[1] += sig * gp[1] + gBp * B[1];
    gB[2] += sig * gp[2] + gBp * B[2];
    float gr[3]{};
    d_rot3_bwd(r, s, gsr, gr, gs);
    const float grB = gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
    gc_om += (t * t * t) * grB;
    const float dAB = -(alpha * alpha * alpha) * inv_u2 * grB;
    gB[0] += alpha * gr[0] + dAB * B[0];
    gB[1] += alpha * gr[1] + dAB * B[1];
    gB[2] += alpha * gr[2] + dAB * B[2];
}

__device__ __forceinline__ void d_build_mqk(const float abw[5], const float ang[2], float M[9]) {
    const float a = abw[0], b = abw[1], wx = abw[2], wy = abw[3], wz = abw[4];
    float st, ct, sp, cp;
    sincosf(ang[0], &st, &ct);
    sincosf(ang[1], &sp, &cp);
    const float nx = st * cp, ny = st * sp, nz = ct;
    M[0] = a + b*nx*nx; M[1] = b*nx*ny - wz; M[2] = b*nx*nz + wy;
    M[3] = b*ny*nx + wz; M[4] = a + b*ny*ny; M[5] = b*ny*nz - wx;
    M[6] = b*nz*nx - wy; M[7] = b*nz*ny + wx; M[8] = a + b*nz*nz;
}

__device__ __forceinline__ void d_mqk_bwd(const float abw[5], const float ang[2], const float gM[9],
                                          float gabw[5], float gang[2]) {
    const float b = abw[1];
    float st, ct, sp, cp;
    sincosf(ang[0], &st, &ct);
    sincosf(ang[1], &sp, &cp);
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

// -----------------------------------------------------------------------------
// Stage Precompute, Embedding Fwd/Bwd, Micro Attention Fwd/Bwd
// -----------------------------------------------------------------------------
__global__ void k_precompute_stage(
    const float* __restrict__ P, ParamOffs O, int stage,
    float* __restrict__ Mqk_out, float* __restrict__ Efull_out, float* __restrict__ sc_out)
{
    const int h = blockIdx.x, tid = threadIdx.x;
    const auto& b = O.blk[stage];
    if (tid == 0) {
        d_build_mqk(P + b.mqk_abw + h * 5, P + b.mqk_ang + h * 2, Mqk_out + h * 9);
        sc_out[h * 5 + 0] = 0.1f + 9.9f * d_sig(P[b.beta + h]);
        sc_out[h * 5 + 1] = 0.5f * d_sp(P[b.omega_a + h]);
        sc_out[h * 5 + 2] = 0.8f * d_sig(P[b.gamma_a + h]);
        sc_out[h * 5 + 3] = 0.5f * d_sp(P[b.omega_m + h]);
        sc_out[h * 5 + 4] = 0.8f * d_sig(P[b.gamma_m + h]);
    }
    const float* ue = P + b.U_e + h * kAnaOps, *upq = P + b.U_pq + h * kN, *upk = P + b.U_pk + h * kN;
    for (int p = tid; p < kN * kN; p += blockDim.x) {
        const int i = p / kN, j = p % kN;
        float acc = upq[i] * upk[j];
        #pragma unroll
        for (int r = 0; r < kAnaOps; ++r) acc = fmaf(ue[r], d_tgeo.ana26[r][p], acc);
        Efull_out[h * kN * kN + p] = acc;
    }
}

__global__ void k_embed_fwd(
    const DeviceTrainSample* __restrict__ smp, const float* __restrict__ P, ParamOffs O, int B,
    float* __restrict__ S0, float* __restrict__ Scur, float* __restrict__ e_inv)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    for (int idx = threadIdx.x; idx < kN * kH; idx += blockDim.x) {
        const int i = idx / kH, h = idx % kH;
        const float* fi = smp[b].df + i * kHopfFeats;
        float e0 = P[O.off_pos_emb + i * kD + 3*h + 0];
        float e1 = P[O.off_pos_emb + i * kD + 3*h + 1];
        float e2 = P[O.off_pos_emb + i * kD + 3*h + 2];
        for (int f = 0; f < kHopfFeats; ++f) {
            const float fv = fi[f];
            if (fv != 0.0f) {
                const float* hw = P + O.off_hopf_w + f * kD + 3*h;
                e0 = fmaf(fv, hw[0], e0); e1 = fmaf(fv, hw[1], e1); e2 = fmaf(fv, hw[2], e2);
            }
        }
        const float inv = rsqrtf(e0*e0 + e1*e1 + e2*e2 + 1e-12f);
        e_inv[(size_t(b) * kN + i) * kH + h] = inv;
        const size_t o = (size_t(b) * kN + i) * kD + 3 * h;
        S0[o+0] = Scur[o+0] = e0 * inv;
        S0[o+1] = Scur[o+1] = e1 * inv;
        S0[o+2] = Scur[o+2] = e2 * inv;
    }
}

__global__ void k_embed_bwd(
    const DeviceTrainSample* __restrict__ smp, const float* __restrict__ S0,
    const float* __restrict__ e_inv, const float* __restrict__ gS0,
    const float* __restrict__ gScur, ParamOffs O, int B, float* __restrict__ G_acc)
{
    // Grid = kN * kH (624 blocks) or thread-per-(i,h) summing over B -> ZERO atomicAdd on pos_emb!
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN * kH) return;
    const int i = idx / kH, h = idx % kH;
    float gp[3]{};
    float gh[kHopfFeats][3]{};
    for (int b = 0; b < B; ++b) {
        const size_t o = (size_t(b) * kN + i) * kD + 3 * h;
        const float s0 = S0[o+0], s1 = S0[o+1], s2 = S0[o+2];
        const float gs0 = gS0[o+0] + gScur[o+0];
        const float gs1 = gS0[o+1] + gScur[o+1];
        const float gs2 = gS0[o+2] + gScur[o+2];
        const float dot = gs0*s0 + gs1*s1 + gs2*s2;
        const float inv = e_inv[(size_t(b) * kN + i) * kH + h];
        const float ge0 = (gs0 - dot * s0) * inv;
        const float ge1 = (gs1 - dot * s1) * inv;
        const float ge2 = (gs2 - dot * s2) * inv;
        gp[0] += ge0; gp[1] += ge1; gp[2] += ge2;
        const float* fi = smp[b].df + i * kHopfFeats;
        for (int f = 0; f < kHopfFeats; ++f) {
            const float fv = fi[f];
            if (fv != 0.0f) { gh[f][0] += ge0*fv; gh[f][1] += ge1*fv; gh[f][2] += ge2*fv; }
        }
    }
    for (int q = 0; q < 3; ++q) {
        G_acc[O.off_pos_emb + i * kD + 3*h + q] += gp[q];
        for (int f = 0; f < kHopfFeats; ++f)
            atomicAdd(&G_acc[O.off_hopf_w + f * kD + 3*h + q], gh[f][q]);
    }
}

__global__ void k_micro_attn_fwd(
    const float* __restrict__ Sin, const DeviceTrainSample* __restrict__ smp,
    const float* __restrict__ P, ParamOffs O, int stage,
    const float* __restrict__ Mqk, const float* __restrict__ Efull, const float* __restrict__ sc,
    int B, float* __restrict__ Smid, float* __restrict__ Battn, float* __restrict__ attn_u, float* __restrict__ attn_A)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + wid;
    if (h >= kH) return;

    const auto& blk = O.blk[stage];
    const float* M = Mqk + h * 9;
    const float beta = sc[h*5+0], com = sc[h*5+1], gam = sc[h*5+2];
    const float vs = P[blk.v_scale + h];
    const float* rV = P + blk.r_V + h * 3;
    const float* wg = P + blk.w_gauge + h * kGaugeLinks;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    uint64_t gm = 0ULL;
    if (lane < kN) {
        const size_t off = (size_t(b) * kN + lane) * kD + 3 * h;
        sx = Sin[off+0]; sy = Sin[off+1]; sz = Sin[off+2];
        gm = smp[b].gmask[lane];
    }
    const float q0 = M[0]*sx + M[1]*sy + M[2]*sz;
    const float q1 = M[3]*sx + M[4]*sy + M[5]*sz;
    const float q2 = M[6]*sx + M[7]*sy + M[8]*sz;

    float z[kN], mx = -1e30f;
    for (int j = 0; j < kN; ++j) {
        const float jx = __shfl_sync(0xFFFFFFFFu, sx, j);
        const float jy = __shfl_sync(0xFFFFFFFFu, sy, j);
        const float jz = __shfl_sync(0xFFFFFFFFu, sz, j);
        if (lane < kN) {
            float v = beta * (q0*jx + q1*jy + q2*jz) + Efull[(h * kN + lane) * kN + j];
            const int gc = int((gm >> (2 * j)) & 3ULL);
            if (gc > 0) v += wg[gc - 1];
            z[j] = v;
            if (v > mx) mx = v;
        }
    }
    if (lane < kN) {
        float sm = 0.0f;
        for (int j = 0; j < kN; ++j) { z[j] = expf(z[j] - mx); sm += z[j]; }
        const float inv = 1.0f / sm;
        float* Ai = attn_A + ((size_t(b) * kH + h) * kN + lane) * kN;
        for (int j = 0; j < kN; ++j) { z[j] *= inv; Ai[j] = z[j]; }
    }
    float u[3]{};
    for (int j = 0; j < kN; ++j) {
        const float jx = __shfl_sync(0xFFFFFFFFu, sx, j);
        const float jy = __shfl_sync(0xFFFFFFFFu, sy, j);
        const float jz = __shfl_sync(0xFFFFFFFFu, sz, j);
        if (lane < kN) { u[0] += z[j]*jx; u[1] += z[j]*jy; u[2] += z[j]*jz; }
    }
    if (lane < kN) {
        const size_t off = (size_t(b) * kN + lane) * kD + 3 * h;
        attn_u[off+0] = u[0]; attn_u[off+1] = u[1]; attn_u[off+2] = u[2];
        float ru[3]; d_rot3_fwd(rV, u, ru);
        float Ba[3] = {vs * ru[0], vs * ru[1], vs * ru[2]};
        Battn[off+0] = Ba[0]; Battn[off+1] = Ba[1]; Battn[off+2] = Ba[2];
        const float si[3] = {sx, sy, sz};
        float so[3]; d_s2_llg_fwd(si, Ba, com, gam, so);
        Smid[off+0] = so[0]; Smid[off+1] = so[1]; Smid[off+2] = so[2];
    }
}

__global__ void k_micro_attn_bwd(
    const float* __restrict__ Sin, const float* __restrict__ Battn,
    const float* __restrict__ attn_u, const float* __restrict__ attn_A,
    const float* __restrict__ gSmid, const DeviceTrainSample* __restrict__ smp,
    const float* __restrict__ P, ParamOffs O, int stage,
    const float* __restrict__ Mqk, const float* __restrict__ sc,
    int B, float* __restrict__ gSin, float* __restrict__ G_acc,
    float* __restrict__ gEfull, float* __restrict__ gMqk)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + wid;
    if (h >= kH) return;

    const auto& blk = O.blk[stage];
    const float* M = Mqk + h * 9;
    const float beta = sc[h*5+0], com = sc[h*5+1], gam = sc[h*5+2];
    const float vs = P[blk.v_scale + h];
    const float* rV = P + blk.r_V + h * 3;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    float gsin[3]{}, gu[3]{};
    float gcom_l = 0.0f, ggam_l = 0.0f, gvs_l = 0.0f;
    float grV_l[3]{};
    uint64_t gm = 0ULL;

    if (lane < kN) {
        const size_t off = (size_t(b) * kN + lane) * kD + 3 * h;
        sx = Sin[off+0]; sy = Sin[off+1]; sz = Sin[off+2];
        gm = smp[b].gmask[lane];
        const float si[3] = {sx, sy, sz};
        const float Ba[3] = {Battn[off+0], Battn[off+1], Battn[off+2]};
        const float gm_in[3] = {gSmid[off+0], gSmid[off+1], gSmid[off+2]};
        float gBa[3]{};
        d_s2_llg_bwd(si, Ba, com, gam, gm_in, gsin, gBa, gcom_l, ggam_l);
        const float u[3] = {attn_u[off+0], attn_u[off+1], attn_u[off+2]};
        float ru[3]; d_rot3_fwd(rV, u, ru);
        gvs_l = gBa[0]*ru[0] + gBa[1]*ru[1] + gBa[2]*ru[2];
        const float gru[3] = {vs * gBa[0], vs * gBa[1], vs * gBa[2]};
        d_rot3_bwd(rV, u, gru, grV_l, gu);
    }

    const float q0 = M[0]*sx + M[1]*sy + M[2]*sz;
    const float q1 = M[3]*sx + M[4]*sy + M[5]*sz;
    const float q2 = M[6]*sx + M[7]*sy + M[8]*sz;
    const float* Ai = (lane < kN) ? (attn_A + ((size_t(b) * kH + h) * kN + lane) * kN) : nullptr;

    float gA[kN], dot_AgA = 0.0f;
    for (int j = 0; j < kN; ++j) {
        const float jx = __shfl_sync(0xFFFFFFFFu, sx, j);
        const float jy = __shfl_sync(0xFFFFFFFFu, sy, j);
        const float jz = __shfl_sync(0xFFFFFFFFu, sz, j);
        if (lane < kN) {
            gA[j] = gu[0]*jx + gu[1]*jy + gu[2]*jz;
            dot_AgA += Ai[j] * gA[j];
        }
    }
    const float sb = d_sig(P[blk.beta + h]);
    const float dbeta = 9.9f * sb * (1.0f - sb);
    float gqi[3]{}, gbeta_l = 0.0f, gwg_l[3]{};

    for (int j = 0; j < kN; ++j) {
        const float jx = __shfl_sync(0xFFFFFFFFu, sx, j);
        const float jy = __shfl_sync(0xFFFFFFFFu, sy, j);
        const float jz = __shfl_sync(0xFFFFFFFFu, sz, j);
        if (lane < kN) {
            const float gzj = Ai[j] * (gA[j] - dot_AgA);
            atomicAdd(&gEfull[(h * kN + lane) * kN + j], gzj);
            const int gc = int((gm >> (2 * j)) & 3ULL);
            if (gc > 0) gwg_l[gc - 1] += gzj;
            gbeta_l += gzj * (q0*jx + q1*jy + q2*jz) * dbeta;
            const float bgz = beta * gzj;
            gqi[0] += bgz * jx; gqi[1] += bgz * jy; gqi[2] += bgz * jz;
        }
    }

    // Convergent key-side gather (all 32 lanes execute every __shfl_sync!)
    for (int i = 0; i < kN; ++i) {
        const float u0i   = __shfl_sync(0xFFFFFFFFu, gu[0], i);
        const float u1i   = __shfl_sync(0xFFFFFFFFu, gu[1], i);
        const float u2i   = __shfl_sync(0xFFFFFFFFu, gu[2], i);
        const float q0i   = __shfl_sync(0xFFFFFFFFu, q0, i);
        const float q1i   = __shfl_sync(0xFFFFFFFFu, q1, i);
        const float q2i   = __shfl_sync(0xFFFFFFFFu, q2, i);
        const float dot_i = __shfl_sync(0xFFFFFFFFu, dot_AgA, i);
        if (lane < kN) {
            const float a_ij  = attn_A[((size_t(b) * kH + h) * kN + i) * kN + lane];
            gsin[0] += a_ij * u0i;
            gsin[1] += a_ij * u1i;
            gsin[2] += a_ij * u2i;
            const float gA_il = u0i * sx + u1i * sy + u2i * sz;
            const float bgz   = beta * a_ij * (gA_il - dot_i);
            gsin[0] += bgz * q0i;
            gsin[1] += bgz * q1i;
            gsin[2] += bgz * q2i;
        }
    }

    float gM_l[9]{};
    if (lane < kN) {
        const float si[3] = {sx, sy, sz};
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) {
                gM_l[a*3 + c] = gqi[a] * si[c];
                gsin[c] += M[a*3 + c] * gqi[a];
            }
        const size_t off = (size_t(b) * kN + lane) * kD + 3 * h;
        gSin[off+0] = gsin[0]; gSin[off+1] = gsin[1]; gSin[off+2] = gsin[2];
    }

    auto wsum = [](float x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    };
    gcom_l = wsum(gcom_l); ggam_l = wsum(ggam_l); gvs_l = wsum(gvs_l); gbeta_l = wsum(gbeta_l);
    for (int k = 0; k < 3; ++k) { grV_l[k] = wsum(grV_l[k]); gwg_l[k] = wsum(gwg_l[k]); }
    for (int k = 0; k < 9; ++k) gM_l[k] = wsum(gM_l[k]);
    if (lane == 0) {
        atomicAdd(&G_acc[blk.omega_a + h], gcom_l * 0.5f * d_sig(P[blk.omega_a + h]));
        const float sg = d_sig(P[blk.gamma_a + h]);
        atomicAdd(&G_acc[blk.gamma_a + h], ggam_l * 0.8f * sg * (1.0f - sg));
        atomicAdd(&G_acc[blk.v_scale + h], gvs_l);
        atomicAdd(&G_acc[blk.beta + h],    gbeta_l);
        for (int k = 0; k < 3; ++k) {
            atomicAdd(&G_acc[blk.r_V + h * 3 + k], grV_l[k]);
            atomicAdd(&G_acc[blk.w_gauge + h * kGaugeLinks + k], gwg_l[k]);
        }
        for (int k = 0; k < 9; ++k) atomicAdd(&gMqk[h * 9 + k], gM_l[k]);
    }
}

__global__ void k_collapse_stage_spatial(
    const float* __restrict__ P, ParamOffs O, int stage,
    const float* __restrict__ gEfull, const float* __restrict__ gMqk, float* __restrict__ G_acc)
{
    const int h = blockIdx.x, tid = threadIdx.x;
    const auto& blk = O.blk[stage];
    if (tid == 0) {
        float gabw[5]{}, gang[2]{};
        d_mqk_bwd(P + blk.mqk_abw + h * 5, P + blk.mqk_ang + h * 2, gMqk + h * 9, gabw, gang);
        for (int k = 0; k < 5; ++k) G_acc[blk.mqk_abw + h * 5 + k] += gabw[k];
        for (int k = 0; k < 2; ++k) G_acc[blk.mqk_ang + h * 2 + k] += gang[k];
    }
    const float* gE = gEfull + h * kN * kN, *upq = P + blk.U_pq + h * kN, *upk = P + blk.U_pk + h * kN;
    if (tid < kN) {
        float gq = 0.0f, gk = 0.0f;
        for (int j = 0; j < kN; ++j) { gq += gE[tid * kN + j] * upk[j]; gk += gE[j * kN + tid] * upq[j]; }
        G_acc[blk.U_pq + h * kN + tid] += gq;
        G_acc[blk.U_pk + h * kN + tid] += gk;
    }
    if (tid < kAnaOps) {
        float acc = 0.0f;
        for (int p = 0; p < kN * kN; ++p) acc += gE[p] * d_tgeo.ana26[tid][p];
        G_acc[blk.U_e + h * kAnaOps + tid] += acc;
    }
}

// -----------------------------------------------------------------------------
// Fused Elementwise Helpers for TF32 Tensor-Core Reaction MLPs (Micro & Macro)
// -----------------------------------------------------------------------------
__global__ void k_add_bias_silu(const float* __restrict__ in, const float* __restrict__ bias,
                                float* __restrict__ pre, float* __restrict__ out, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    const float v = in[idx] + bias[idx % cols];
    pre[idx] = v;
    out[idx] = d_silu(v);
}

__global__ void k_add_res_bias(const float* __restrict__ ax, const float* __restrict__ bias,
                               float* __restrict__ dn, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    dn[idx] += ax[idx] + bias[idx % cols];
}

__global__ void k_add_bias_llg_fwd(const float* __restrict__ Sin, float* __restrict__ Bbuf,
                                   const float* __restrict__ bout, const float* __restrict__ com,
                                   const float* __restrict__ gam, float* __restrict__ Sout,
                                   int rows, int H, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    const int r = idx / H, h = idx % H;
    const size_t o = size_t(r) * D + 3 * h;
    float B[3] = {Bbuf[o+0] + bout[3*h+0], Bbuf[o+1] + bout[3*h+1], Bbuf[o+2] + bout[3*h+2]};
    Bbuf[o+0] = B[0]; Bbuf[o+1] = B[1]; Bbuf[o+2] = B[2];
    const float si[3] = {Sin[o+0], Sin[o+1], Sin[o+2]};
    float so[3];
    d_s2_llg_fwd(si, B, com[h], gam[h], so);
    Sout[o+0] = so[0]; Sout[o+1] = so[1]; Sout[o+2] = so[2];
}

__global__ void k_mix_llg_bwd(const float* __restrict__ Sin, const float* __restrict__ Bbuf,
                              const float* __restrict__ gSout, const float* __restrict__ P,
                              int off_om, int off_gam, int off_bout,
                              float* __restrict__ gSin, float* __restrict__ gB,
                              float* __restrict__ G_acc, int rows, int H, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    const int r = idx / H, h = idx % H;
    const size_t o = size_t(r) * D + 3 * h;
    const float com = 0.5f * d_sp(P[off_om + h]);
    const float gam = 0.8f * d_sig(P[off_gam + h]);
    const float si[3] = {Sin[o+0], Sin[o+1], Sin[o+2]};
    const float B[3]  = {Bbuf[o+0], Bbuf[o+1], Bbuf[o+2]};
    const float go[3] = {gSout[o+0], gSout[o+1], gSout[o+2]};
    float gs[3]{}, gbl[3]{}, gcom = 0.0f, ggam = 0.0f;
    d_s2_llg_bwd(si, B, com, gam, go, gs, gbl, gcom, ggam);
    gSin[o+0] += gs[0]; gSin[o+1] += gs[1]; gSin[o+2] += gs[2];
    gB[o+0] = gbl[0]; gB[o+1] = gbl[1]; gB[o+2] = gbl[2];
    atomicAdd(&G_acc[off_om + h], gcom * 0.5f * d_sig(P[off_om + h]));
    const float sg = d_sig(P[off_gam + h]);
    atomicAdd(&G_acc[off_gam + h], ggam * 0.8f * sg * (1.0f - sg));
    atomicAdd(&G_acc[off_bout + 3*h + 0], gbl[0]);
    atomicAdd(&G_acc[off_bout + 3*h + 1], gbl[1]);
    atomicAdd(&G_acc[off_bout + 3*h + 2], gbl[2]);
}

__global__ void k_silu_bwd_bias(const float* __restrict__ g_hid, const float* __restrict__ up_pre,
                                float* __restrict__ g_up, float* __restrict__ g_bias, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    const float gu = g_hid[idx] * d_silu_d(up_pre[idx]);
    g_up[idx] = gu;
    atomicAdd(&g_bias[idx % cols], gu);
}

__global__ void k_col_sum_add(const float* __restrict__ mat, float* __restrict__ dst, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) acc += mat[size_t(r) * cols + c];
    dst[c] += acc;
}

__global__ void k_vec_add(const float* __restrict__ a, float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] += a[i];
}

// -----------------------------------------------------------------------------
// Kadanoff V-Cycle Forward & Zero-Atomic Reverse-CSR Backward
// -----------------------------------------------------------------------------
__global__ void k_vcycle_fwd(
    const float* __restrict__ S_pre, const DeviceTrainSample* __restrict__ smp,
    const float* __restrict__ P, ParamOffs O, int B,
    float* __restrict__ M_vc, float* __restrict__ B_vc, float* __restrict__ S_out)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + wid;
    if (h >= kH) return;

    __shared__ float s_m[8][kVcNodes][3];
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    if (lane < kN) {
        const size_t o = (size_t(b) * kN + lane) * kD + 3 * h;
        sx = S_pre[o+0]; sy = S_pre[o+1]; sz = S_pre[o+2];
    }
    for (int r = 0; r < kNumRegs; ++r) {
        const int len = d_tgeo.reg_len[r];
        const float inv_l = 1.0f / float(len);
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
        for (int t = 0; t < len; ++t) {
            const int sq = d_tgeo.reg_sq[r][t], sl = d_tgeo.reg_slot[r][t];
            const float jx = __shfl_sync(0xFFFFFFFFu, sx, sq);
            const float jy = __shfl_sync(0xFFFFFFFFu, sy, sq);
            const float jz = __shfl_sync(0xFFFFFFFFu, sz, sq);
            if (lane == 0) {
                const float* rv = (sl < kVcUntied) ? (P + O.off_vrot_vc + (sl * kH + h) * 3)
                                                   : (P + O.off_vrot + (sl * kH + h) * 3);
                const float s[3] = {jx, jy, jz}; float rot[3];
                d_rot3_fwd(rv, s, rot);
                m0 += inv_l * rot[0]; m1 += inv_l * rot[1]; m2 += inv_l * rot[2];
            }
        }
        if (lane == 0) {
            s_m[wid][r][0] = m0; s_m[wid][r][1] = m1; s_m[wid][r][2] = m2;
            const size_t mo = (size_t(b) * kVcNodes + r) * kD + 3 * h;
            M_vc[mo+0] = m0; M_vc[mo+1] = m1; M_vc[mo+2] = m2;
        }
    }
    const uint32_t bm = smp[b].blot_mask;
    const bool is_bl = (lane >= 1 && lane <= 24 && ((bm >> lane) & 1u));
    auto wsum = [](float x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    };
    const int nb = __popc(bm & 0x01FFFFFEu);
    const float ib = (nb > 0) ? (1.0f / float(nb)) : 0.0f;
    const float bx = wsum(is_bl ? sx : 0.0f) * ib, by = wsum(is_bl ? sy : 0.0f) * ib, bz = wsum(is_bl ? sz : 0.0f) * ib;
    const float gx = wsum(sx) / float(kN), gy = wsum(sy) / float(kN), gz = wsum(sz) / float(kN);
    if (lane == 0) {
        s_m[wid][6][0] = bx; s_m[wid][6][1] = by; s_m[wid][6][2] = bz;
        s_m[wid][7][0] = gx; s_m[wid][7][1] = gy; s_m[wid][7][2] = gz;
        const size_t m6 = (size_t(b) * kVcNodes + 6) * kD + 3 * h;
        const size_t m7 = (size_t(b) * kVcNodes + 7) * kD + 3 * h;
        M_vc[m6+0] = bx; M_vc[m6+1] = by; M_vc[m6+2] = bz;
        M_vc[m7+0] = gx; M_vc[m7+1] = gy; M_vc[m7+2] = gz;
    }
    __syncwarp();
    if (lane < kN) {
        float Bv[3]{};
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = P[O.off_wvc + h * kVcChans + c];
            const int i0 = d_tgeo.vc_idx[lane][c][0], i1 = d_tgeo.vc_idx[lane][c][1];
            const float w0 = d_tgeo.vc_wt[lane][c][0], w1 = d_tgeo.vc_wt[lane][c][1];
            for (int q = 0; q < 3; ++q) Bv[q] += wc * (w0 * s_m[wid][i0][q] + w1 * s_m[wid][i1][q]);
        }
        const size_t o = (size_t(b) * kN + lane) * kD + 3 * h;
        B_vc[o+0] = Bv[0]; B_vc[o+1] = Bv[1]; B_vc[o+2] = Bv[2];
        const float si[3] = {sx, sy, sz}; float so[3];
        d_s2_llg_fwd(si, Bv, 0.5f * d_sp(P[O.off_om_vc + h]), 0.8f * d_sig(P[O.off_gam_vc + h]), so);
        S_out[o+0] = so[0]; S_out[o+1] = so[1]; S_out[o+2] = so[2];
    }
}

__global__ void k_vcycle_bwd(
    const float* __restrict__ S_pre, const float* __restrict__ M_vc,
    const float* __restrict__ B_vc, const float* __restrict__ gS_out,
    const DeviceTrainSample* __restrict__ smp, const float* __restrict__ P, ParamOffs O, int B,
    float* __restrict__ gS_pre, float* __restrict__ G_acc)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + wid;
    if (h >= kH) return;

    __shared__ float s_gM[8][kVcNodes][3];
    if (lane < kVcNodes) { s_gM[wid][lane][0] = s_gM[wid][lane][1] = s_gM[wid][lane][2] = 0.0f; }
    __syncwarp();

    const float com = 0.5f * d_sp(P[O.off_om_vc + h]);
    const float gam = 0.8f * d_sig(P[O.off_gam_vc + h]);
    float gs[3]{}, gcom = 0.0f, ggam = 0.0f, gwvc[kVcChans]{};
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;

    if (lane < kN) {
        const size_t o = (size_t(b) * kN + lane) * kD + 3 * h;
        sx = S_pre[o+0]; sy = S_pre[o+1]; sz = S_pre[o+2];
        const float si[3] = {sx, sy, sz};
        const float Bv[3] = {B_vc[o+0], B_vc[o+1], B_vc[o+2]};
        const float go[3] = {gS_out[o+0], gS_out[o+1], gS_out[o+2]};
        float gB[3]{};
        d_s2_llg_bwd(si, Bv, com, gam, go, gs, gB, gcom, ggam);
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = P[O.off_wvc + h * kVcChans + c];
            const int i0 = d_tgeo.vc_idx[lane][c][0], i1 = d_tgeo.vc_idx[lane][c][1];
            const float w0 = d_tgeo.vc_wt[lane][c][0], w1 = d_tgeo.vc_wt[lane][c][1];
            const size_t m0 = (size_t(b) * kVcNodes + i0) * kD + 3 * h;
            const size_t m1 = (size_t(b) * kVcNodes + i1) * kD + 3 * h;
            for (int q = 0; q < 3; ++q) {
                gwvc[c] += gB[q] * (w0 * M_vc[m0+q] + w1 * M_vc[m1+q]);
                atomicAdd(&s_gM[wid][i0][q], gB[q] * wc * w0);
                if (w1 != 0.0f) atomicAdd(&s_gM[wid][i1][q], gB[q] * wc * w1);
            }
        }
    }
    __syncwarp();

    // Reverse-CSR zero-atomic node gather from s_gM[0..7]!
    if (lane < kN) {
        const uint32_t bm = smp[b].blot_mask;
        const int nb = __popc(bm & 0x01FFFFFEu);
        for (int q = 0; q < 3; ++q) gs[q] += s_gM[wid][7][q] / float(kN);
        if (nb > 0 && lane >= 1 && lane <= 24 && ((bm >> lane) & 1u)) {
            for (int q = 0; q < 3; ++q) gs[q] += s_gM[wid][6][q] / float(nb);
        }
        const float si[3] = {sx, sy, sz};
        const int cnt = d_tgeo.sq_reg_cnt[lane];
        for (int m = 0; m < cnt; ++m) {
            const int r = d_tgeo.sq_reg_id[lane][m];
            const int sl = d_tgeo.sq_reg_slot[lane][m];
            const float inv_l = d_tgeo.sq_reg_invl[lane][m];
            const int roff = (sl < kVcUntied) ? (O.off_vrot_vc + (sl * kH + h) * 3)
                                              : (O.off_vrot + (sl * kH + h) * 3);
            const float gy[3] = {inv_l * s_gM[wid][r][0], inv_l * s_gM[wid][r][1], inv_l * s_gM[wid][r][2]};
            float grv[3]{};
            d_rot3_bwd(P + roff, si, gy, grv, gs);
            for (int q = 0; q < 3; ++q) atomicAdd(&G_acc[roff + q], grv[q]);
        }
        const size_t o = (size_t(b) * kN + lane) * kD + 3 * h;
        gS_pre[o+0] = gs[0]; gS_pre[o+1] = gs[1]; gS_pre[o+2] = gs[2];
    }

    auto wsum = [](float x) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    };
    gcom = wsum(gcom); ggam = wsum(ggam);
    for (int c = 0; c < kVcChans; ++c) gwvc[c] = wsum(gwvc[c]);
    if (lane == 0) {
        atomicAdd(&G_acc[O.off_om_vc + h], gcom * 0.5f * d_sig(P[O.off_om_vc + h]));
        const float sg = d_sig(P[O.off_gam_vc + h]);
        atomicAdd(&G_acc[O.off_gam_vc + h], ggam * 0.8f * sg * (1.0f - sg));
        for (int c = 0; c < kVcChans; ++c) atomicAdd(&G_acc[O.off_wvc + h * kVcChans + c], gwvc[c]);
    }
}

// -----------------------------------------------------------------------------
// Fused Final Restriction + Macro PDE + Readout + Loss Forward & Backward
// Launch: grid = B, block = 192 (all 24 heads in 24 quarter-warps!)
// -----------------------------------------------------------------------------
struct MacroSmem {
    float s_Mraw[kNumRegs][kD], s_Mglb[kD], s_Mnorm[16], s_Mraw_nrm[4][kH];
    float s_M0[kNumRegs][kD], s_M0_inv[kNumRegs][kH];
    float s_Min[4][kNumRegs][kD], s_Mmid[3][kNumRegs][kD];
    float s_Battn[3][kNumRegs][kD], s_au[3][kNumRegs][kD];
    float s_aA[3][kH][36];
    float s_ax[3][kNumRegs][kRaxM], s_up[3][kNumRegs][kDhidM], s_hid[3][kNumRegs][kDhidM];
    float s_dn[3][kNumRegs][kRaxM], s_Bmix[3][kNumRegs][kD];
    float s_phi[kPhaseDim], s_ax_phi[kRaxM], s_zval[kValFeat];
    float s_Mqk[kH][9], s_Emac[kH][36], s_beta[kH], s_coma[kH], s_gama[kH], s_comm[kH], s_gamm[kH];
    float s_gMcur[kNumRegs][kD], s_gMmid[kNumRegs][kD], s_gM0[kNumRegs][kD], s_gMraw[kNumRegs][kD], s_gMglb[kD];
    float s_gzval[kValFeat];
    float s_uro_r[kRro], s_fg_r[kRro], s_zf_r[kRro], s_hro_r[kRro], s_guro_r[kRro];
    float s_gax_phi[kRaxM], s_gm_Emac[kH][36], s_gm_Mqk[kH][9];
    float s_gBm[kNumRegs][kD], s_gdn[kNumRegs][kRaxM], s_ghid[kNumRegs][kDhidM], s_gax[kNumRegs][kRaxM];
};

struct Dual6Dev {
    float v;
    float d[6];
    __device__ __forceinline__ Dual6Dev() : v(0.0f) { for (int i=0;i<6;++i) d[i]=0.0f; }
    __device__ __forceinline__ explicit Dual6Dev(float x) : v(x) { for (int i=0;i<6;++i) d[i]=0.0f; }
    __device__ __forceinline__ Dual6Dev operator+(const Dual6Dev& o) const {
        Dual6Dev r(v + o.v); for (int i=0;i<6;++i) r.d[i] = d[i] + o.d[i]; return r;
    }
    __device__ __forceinline__ Dual6Dev operator-(const Dual6Dev& o) const {
        Dual6Dev r(v - o.v); for (int i=0;i<6;++i) r.d[i] = d[i] - o.d[i]; return r;
    }
    __device__ __forceinline__ Dual6Dev operator*(const Dual6Dev& o) const {
        Dual6Dev r(v * o.v); for (int i=0;i<6;++i) r.d[i] = d[i] * o.v + v * o.d[i]; return r;
    }
    __device__ __forceinline__ Dual6Dev operator/(const Dual6Dev& o) const {
        const float inv = 1.0f / o.v;
        Dual6Dev r(v * inv);
        for (int i=0;i<6;++i) r.d[i] = (d[i] * o.v - v * o.d[i]) * (inv * inv);
        return r;
    }
};
__device__ __forceinline__ Dual6Dev d_jmax(const Dual6Dev& a, const Dual6Dev& b) { return (a.v >= b.v) ? a : b; }
__device__ __forceinline__ Dual6Dev d_jmin(const Dual6Dev& a, const Dual6Dev& b) { return (a.v <= b.v) ? a : b; }
__device__ __forceinline__ Dual6Dev d_jclamp(const Dual6Dev& x, const Dual6Dev& lo, const Dual6Dev& hi) {
    return (x.v < lo.v) ? lo : ((x.v > hi.v) ? hi : x);
}
__device__ __forceinline__ void d_janowski_post_move_dual(const float p6_f[6], Dual6Dev J4[4]) {
    Dual6Dev p6[6];
    for (int i = 0; i < 6; ++i) { p6[i] = Dual6Dev(p6_f[i]); p6[i].d[i] = 1.0f; }
    const Dual6Dev zero(0.0f), one(1.0f), two(2.0f), half(0.5f), neg1(-1.0f);
    const Dual6Dev eps(1e-6f), tiny(1e-4f), x(0.68f), mx(0.32f);
    Dual6Dev pw = d_jclamp(p6[0] + p6[1] + p6[2], eps, one - eps);
    Dual6Dev pl = one - pw;
    Dual6Dev gw = p6[0] + p6[1], bw = p6[0], gl = p6[4] + p6[5], bl = p6[5];
    Dual6Dev ow = pl;
    Dual6Dev W = one + (gl + bl) / pl;
    Dual6Dev L = one + (gw + bw) / pw;
    Dual6Dev eq_cl_opp = (two * ow - one) + (gl - gw) + (bl - bw);
    Dual6Dev eq_jac_opp = two * ow - one;
    Dual6Dev a = (L - half) / (L + one);
    Dual6Dev b = (W - half) / (W + one);
    Dual6Dev CP = (one - b) / d_jmax(tiny, one - a * b);
    Dual6Dev TP = a * CP;
    Dual6Dev lin_c = neg1 + two * (ow - TP) / d_jmax(tiny, CP - TP);
    Dual6Dev live0 = (ow.v >= CP.v) ? d_jmax(one, eq_cl_opp) : ((ow.v <= TP.v) ? d_jmin(neg1, eq_cl_opp) : lin_c);
    Dual6Dev live1 = (ow.v >= CP.v) ? one                    : ((ow.v <= TP.v) ? neg1                    : lin_c);
    Dual6Dev live2 = (ow.v <= TP.v) ? d_jmin(neg1, eq_cl_opp) : (W - ((one - ow) / d_jmax(tiny, one - TP)) * (one + W));
    Dual6Dev live3 = (ow.v >= CP.v) ? d_jmax(one, eq_cl_opp) : ((zero - L) + (ow / d_jmax(tiny, CP)) * (one + L));
    Dual6Dev nd_c0 = mx * eq_cl_opp  + x * live0;
    Dual6Dev nd_c1 = mx * eq_jac_opp + x * live1;
    Dual6Dev nd_c2 = mx * eq_cl_opp  + x * live2;
    Dual6Dev nd_c3 = mx * eq_cl_opp  + x * live3;
    Dual6Dev dt_cap = d_jmin(two * nd_c2, one);
    J4[0] = zero - d_jmax(nd_c0, dt_cap);
    J4[1] = zero - d_jmax(nd_c1, dt_cap);
    J4[2] = zero - nd_c2;
    J4[3] = zero - d_jmax(nd_c3, dt_cap);
}

__global__ void k_macro_readout_fwd_bwd(
    const float* __restrict__ S_fin, const DeviceTrainSample* __restrict__ smp,
    const float* __restrict__ P, ParamOffs O, int Km, float lam_eq, float lam_cf,
    int B, float* __restrict__ gS_fin, float* __restrict__ G_acc, float* __restrict__ loss_out)
{
    // Dynamic SMEM (~64 KB, well within RTX 5090 128 KB SMEM/SM) holds full Km<=3 macro tape!
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x; // 0..191
    const float inv_B = 1.0f / float(B);

    extern __shared__ uint8_t smem_raw[];
    MacroSmem& S = *reinterpret_cast<MacroSmem*>(smem_raw);
    auto& s_Mraw = S.s_Mraw; auto& s_Mglb = S.s_Mglb; auto& s_Mnorm = S.s_Mnorm; auto& s_Mraw_nrm = S.s_Mraw_nrm;
    auto& s_M0 = S.s_M0; auto& s_M0_inv = S.s_M0_inv;
    auto& s_Min = S.s_Min; auto& s_Mmid = S.s_Mmid;
    auto& s_Battn = S.s_Battn; auto& s_au = S.s_au; auto& s_aA = S.s_aA;
    auto& s_ax = S.s_ax; auto& s_up = S.s_up; auto& s_hid = S.s_hid; auto& s_dn = S.s_dn; auto& s_Bmix = S.s_Bmix;
    auto& s_phi = S.s_phi; auto& s_ax_phi = S.s_ax_phi; auto& s_zval = S.s_zval;
    auto& s_Mqk = S.s_Mqk; auto& s_Emac = S.s_Emac; auto& s_beta = S.s_beta;
    auto& s_coma = S.s_coma; auto& s_gama = S.s_gama; auto& s_comm = S.s_comm; auto& s_gamm = S.s_gamm;
    auto& s_gMcur = S.s_gMcur; auto& s_gMmid = S.s_gMmid; auto& s_gM0 = S.s_gM0;
    auto& s_gMraw = S.s_gMraw; auto& s_gMglb = S.s_gMglb; auto& s_gzval = S.s_gzval;
    auto& s_up_r = S.s_up_r; auto& s_fgp = S.s_fgp; auto& s_zfp = S.s_zfp; auto& s_hp_r = S.s_hp_r; auto& s_gup_r = S.s_gup_r;
    auto& s_uc_r = S.s_uc_r; auto& s_fgc = S.s_fgc; auto& s_zfc = S.s_zfc; auto& s_hc_r = S.s_hc_r; auto& s_guc_r = S.s_guc_r;
    auto& s_gax_phi = S.s_gax_phi; auto& s_gm_Emac = S.s_gm_Emac; auto& s_gm_Mqk = S.s_gm_Mqk;
    auto& s_gBm = S.s_gBm; auto& s_gdn = S.s_gdn; auto& s_ghid = S.s_ghid; auto& s_gax = S.s_gax;

    if (tid < kPhaseDim) s_phi[tid] = smp[b].phi[tid];
    if (tid < kH) {
        d_build_mqk(P + O.off_m_mqk_abw + tid * 5, P + O.off_m_mqk_ang + tid * 2, s_Mqk[tid]);
        s_beta[tid] = 0.1f + 9.9f * d_sig(P[O.off_m_beta + tid]);
        s_coma[tid] = 0.5f * d_sp(P[O.off_m_oma + tid]);
        s_gama[tid] = 0.8f * d_sig(P[O.off_m_gama + tid]);
        s_comm[tid] = 0.5f * d_sp(P[O.off_m_omm + tid]);
        s_gamm[tid] = 0.8f * d_sig(P[O.off_m_gamm + tid]);
        for (int p = 0; p < 36; ++p) {
            float v = P[O.off_m_ebias + p];
            for (int rk = 0; rk < kEmRank; ++rk) v += P[O.off_m_eU + tid * kEmRank + rk] * P[O.off_m_eV + rk * 36 + p];
            s_Emac[tid][p] = v;
        }
    }
    __syncthreads();

    // 1. Final Kadanoff Restriction + M_glb + M0
    if (tid < kNumRegs * kH) {
        const int r = tid / kH, h = tid % kH;
        const int len = d_tgeo.reg_len[r];
        const float inv_l = 1.0f / float(len);
        float m[3]{};
        for (int t = 0; t < len; ++t) {
            const int sq = d_tgeo.reg_sq[r][t], sl = d_tgeo.reg_slot[r][t];
            const float* s = S_fin + (size_t(b) * kN + sq) * kD + 3 * h;
            float rot[3];
            d_rot3_fwd(P + O.off_vrot + (sl * kH + h) * 3, s, rot);
            m[0] += inv_l * rot[0]; m[1] += inv_l * rot[1]; m[2] += inv_l * rot[2];
        }
        s_Mraw[r][3*h+0] = m[0]; s_Mraw[r][3*h+1] = m[1]; s_Mraw[r][3*h+2] = m[2];
        if (r < 4) s_Mraw_nrm[r][h] = sqrtf(m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + 1e-8f);
        const float x0 = m[0] + P[O.off_m_tbias + r*kD + 3*h + 0];
        const float x1 = m[1] + P[O.off_m_tbias + r*kD + 3*h + 1];
        const float x2 = m[2] + P[O.off_m_tbias + r*kD + 3*h + 2];
        const float inv = rsqrtf(x0*x0 + x1*x1 + x2*x2 + 1e-12f);
        s_M0_inv[r][h] = inv;
        s_M0[r][3*h+0] = s_Min[0][r][3*h+0] = x0 * inv;
        s_M0[r][3*h+1] = s_Min[0][r][3*h+1] = x1 * inv;
        s_M0[r][3*h+2] = s_Min[0][r][3*h+2] = x2 * inv;
    }
    if (tid >= 144 && tid < 168) {
        const int h = tid - 144;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
        for (int i = 0; i < kN; ++i) {
            const float* s = S_fin + (size_t(b) * kN + i) * kD + 3 * h;
            g0 += s[0]; g1 += s[1]; g2 += s[2];
        }
        s_Mglb[3*h+0] = g0 / float(kN); s_Mglb[3*h+1] = g1 / float(kN); s_Mglb[3*h+2] = g2 / float(kN);
    }
    if (tid >= 168 && tid < 168 + kRaxM) {
        const int r = tid - 168;
        float acc = 0.0f;
        for (int p = 0; p < kPhaseDim; ++p) acc += P[O.off_m_pphi + r * kPhaseDim + p] * s_phi[p];
        s_ax_phi[r] = acc;
    }
    __syncthreads();

    // 2. Macro PDE Forward (Km <= 3 ticks in SMEM)
    for (int km = 0; km < Km; ++km) {
        if (tid < kNumRegs * kH) {
            const int i = tid / kH, h = tid % kH;
            const float* M = s_Mqk[h], *si = &s_Min[km][i][3*h];
            const float qi[3] = {M[0]*si[0]+M[1]*si[1]+M[2]*si[2], M[3]*si[0]+M[4]*si[1]+M[5]*si[2], M[6]*si[0]+M[7]*si[1]+M[8]*si[2]};
            float z[kNumRegs], mx = -1e30f;
            for (int j = 0; j < kNumRegs; ++j) {
                const float* sj = &s_Min[km][j][3*h];
                z[j] = s_beta[h] * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) + s_Emac[h][i * kNumRegs + j];
                if (z[j] > mx) mx = z[j];
            }
            float sm = 0.0f, u[3]{};
            for (int j = 0; j < kNumRegs; ++j) { z[j] = expf(z[j] - mx); sm += z[j]; }
            const float inv = 1.0f / sm;
            for (int j = 0; j < kNumRegs; ++j) {
                z[j] *= inv; s_aA[km][h][i * kNumRegs + j] = z[j];
                const float* sj = &s_Min[km][j][3*h];
                u[0] += z[j]*sj[0]; u[1] += z[j]*sj[1]; u[2] += z[j]*sj[2];
            }
            s_au[km][i][3*h+0] = u[0]; s_au[km][i][3*h+1] = u[1]; s_au[km][i][3*h+2] = u[2];
            float ru[3]; d_rot3_fwd(P + O.off_m_rV + h * 3, u, ru);
            const float vs = P[O.off_m_vscale + h];
            float Ba[3] = {vs*ru[0], vs*ru[1], vs*ru[2]};
            s_Battn[km][i][3*h+0] = Ba[0]; s_Battn[km][i][3*h+1] = Ba[1]; s_Battn[km][i][3*h+2] = Ba[2];
            float so[3]; d_s2_llg_fwd(si, Ba, s_coma[h], s_gama[h], so);
            s_Mmid[km][i][3*h+0] = so[0]; s_Mmid[km][i][3*h+1] = so[1]; s_Mmid[km][i][3*h+2] = so[2];
        }
        __syncthreads();
        // Macro MLP per region (6 warps = 1 warp/region)
        const int rw = tid >> 5, wl = tid & 31;
        if (wl < kRaxM) {
            const float* pm = P + O.off_m_pin + wl * (2 * kD);
            float acc = s_ax_phi[wl];
            for (int d = 0; d < kD; ++d) acc += pm[d] * s_Mmid[km][rw][d] + pm[kD + d] * s_M0[rw][d];
            s_ax[km][rw][wl] = acc;
        }
        __syncwarp();
        {
            float acc = P[O.off_m_bup + wl];
            for (int r = 0; r < kRaxM; ++r) acc += P[O.off_m_wup + wl * kRaxM + r] * s_ax[km][rw][r];
            s_up[km][rw][wl] = acc; s_hid[km][rw][wl] = d_silu(acc);
        }
        __syncwarp();
        if (wl < kRaxM) {
            float acc = s_ax[km][rw][wl] + P[O.off_m_bdn + wl];
            for (int k = 0; k < kDhidM; ++k) acc += P[O.off_m_wdn + wl * kDhidM + k] * s_hid[km][rw][k];
            s_dn[km][rw][wl] = acc;
        }
        __syncwarp();
        if (wl < kH) {
            float Bm[3];
            for (int q = 0; q < 3; ++q) {
                const int d = 3 * wl + q;
                float acc = P[O.off_m_bout + d];
                for (int r = 0; r < kRaxM; ++r) acc += P[O.off_m_qout + d * kRaxM + r] * s_dn[km][rw][r];
                Bm[q] = acc; s_Bmix[km][rw][d] = acc;
            }
            float so[3]; d_s2_llg_fwd(&s_Mmid[km][rw][3*wl], Bm, s_comm[wl], s_gamm[wl], so);
            s_Min[km + 1][rw][3*wl+0] = so[0]; s_Min[km + 1][rw][3*wl+1] = so[1]; s_Min[km + 1][rw][3*wl+2] = so[2];
        }
        __syncthreads();
    }

    // 3. Readout Forward + Loss + Readout Backward (single-thread for 12-dim head = negligible vs micro!)
    for (int idx = tid; idx < kNumRegs * kD; idx += 192) s_zval[idx] = s_Min[Km][idx / kD][idx % kD];
    if (tid < kD) {
        s_zval[kNumRegs * kD + tid] = s_Mglb[tid];
        const float mu = 0.25f * (s_Min[Km][0][tid] + s_Min[Km][1][tid] + s_Min[Km][2][tid] + s_Min[Km][3][tid]);
        float v2 = 0.0f;
        for (int r = 0; r < 4; ++r) { float d = s_Min[Km][r][tid] - mu; v2 += d * d; }
        s_zval[(kNumRegs + 1) * kD + tid] = sqrtf(0.25f * v2 + 1e-6f);
    }
    if (tid < 16) {
        const int g = tid >> 2, r = tid & 3;
        float acc = 0.0f;
        for (int h = g * 6; h < (g + 1) * 6; ++h) acc += s_Mraw_nrm[r][h];
        s_Mnorm[tid] = acc / 6.0f;
        s_zval[(kNumRegs + 2) * kD + tid] = s_Mnorm[tid];
    }
    for (int idx = tid; idx < kValFeat; idx += 192) s_gzval[idx] = 0.0f;
    __syncthreads();

    if (tid < kRro * 16) {
        const int r = tid >> 4, sub = tid & 15;
        const float* vw = P + O.off_V_ro + r * kValFeat;
        float acc = 0.0f;
        for (int f = sub; f < kValFeat; f += 16) acc += vw[f] * s_zval[f];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (sub == 0) {
            const float* wfg = P + O.off_W_fg + r * kPhaseDim;
            const float* wfb = P + O.off_W_fb + r * kPhaseDim;
            float fg = 0.0f, fb = 0.0f;
            for (int p = 0; p < kPhaseDim; ++p) { fg += wfg[p] * s_phi[p]; fb += wfb[p] * s_phi[p]; }
            const float zf = (1.0f + tanhf(fg)) * acc + fb;
            s_uro_r[r] = acc; s_fg_r[r] = fg; s_zf_r[r] = zf; s_hro_r[r] = d_silu(zf);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float lg6[6], craw[4];
        for (int c = 0; c < 6; ++c) {
            float acc = P[O.off_b_p + c];
            for (int r = 0; r < kRro; ++r) acc += P[O.off_W_plin + c*kRro + r]*s_uro_r[r] + P[O.off_W_pres + c*kRro + r]*s_hro_r[r];
            for (int p = 0; p < kPhaseDim; ++p) acc += P[O.off_W_pphi + c*kPhaseDim + p]*s_phi[p];
            lg6[c] = acc;
        }
        for (int c = 0; c < 4; ++c) {
            float acc = P[O.off_b_c + c];
            for (int r = 0; r < kRro; ++r) acc += P[O.off_W_clin + c*kRro + r]*s_uro_r[r] + P[O.off_W_cres + c*kRro + r]*s_hro_r[r];
            for (int p = 0; p < kPhaseDim; ++p) acc += P[O.off_W_cphi + c*kPhaseDim + p]*s_phi[p];
            craw[c] = acc;
        }
        const uint8_t* om = smp[b].omask;
        float mx = -1e30f;
        for (int c = 0; c < 6; ++c) if (om[c] && lg6[c] > mx) mx = lg6[c];
        float p6[6], sm = 0.0f;
        for (int c = 0; c < 6; ++c) { p6[c] = om[c] ? expf(lg6[c] - mx) : 0.0f; sm += p6[c]; }
        const float inv = 1.0f / fmaxf(1e-30f, sm);
        for (int c = 0; c < 6; ++c) p6[c] *= inv;

        const float pw = p6[0]+p6[1]+p6[2], pgw = p6[0]+p6[1], pbw = p6[0], pgl = p6[4]+p6[5], pbl = p6[5];
        const float eq_cl = (2.0f*pw - 1.0f) + (pgw - pgl) + (pbw - pbl);
        Dual6Dev dJ4[4];
        d_janowski_post_move_dual(p6, dJ4);
        const float cf4[4] = {dJ4[0].v + 0.75f*tanhf(craw[0]), dJ4[1].v + 0.75f*tanhf(craw[1]),
                              dJ4[2].v + 0.75f*tanhf(craw[2]), dJ4[3].v + 0.75f*tanhf(craw[3])};

        float ce = 0.0f;
        for (int c = 0; c < 6; ++c) if (smp[b].t6[c] > 1e-12f && om[c]) ce -= smp[b].t6[c] * logf(fmaxf(1e-30f, p6[c]));
        const float deq = eq_cl - smp[b].t_eq;
        float l_cf = 0.0f;
        if (smp[b].has_cf) for (int c = 0; c < 4; ++c) { float d = cf4[c] - smp[b].t_cf[c]; l_cf += 0.25f * d * d; }
        atomicAdd(loss_out, smp[b].weight * (ce + lam_eq * deq * deq + lam_cf * l_cf) * inv_B);

        // Readout VJP (exact Dual6Dev d(Janowski)/d(p6))
        const float wt = smp[b].weight * inv_B;
        static constexpr float kClC[6] = {+3.f, +2.f, +1.f, -1.f, -2.f, -3.f};
        const float geq_cl = wt * 2.0f * lam_eq * deq;
        float gp6[6], gcraw[4]{};
        for (int c = 0; c < 6; ++c) gp6[c] = geq_cl * kClC[c];
        if (smp[b].has_cf) {
            for (int c = 0; c < 4; ++c) {
                const float gcf = wt * lam_cf * 0.5f * (cf4[c] - smp[b].t_cf[c]);
                const float th = tanhf(craw[c]);
                gcraw[c] = gcf * 0.75f * (1.0f - th * th);
                for (int j = 0; j < 6; ++j) gp6[j] += gcf * dJ4[c].d[j];
            }
        }
        float dot_pg = 0.0f;
        for (int c = 0; c < 6; ++c) dot_pg += p6[c] * gp6[c];
        float glg6[6]{};
        for (int c = 0; c < 6; ++c) if (om[c]) glg6[c] = wt * (p6[c] - smp[b].t6[c]) + p6[c] * (gp6[c] - dot_pg);

        float gu_ro[kRro]{}, gh_ro[kRro]{};
        for (int c = 0; c < 6; ++c) {
            atomicAdd(&G_acc[O.off_b_p + c], glg6[c]);
            for (int r = 0; r < kRro; ++r) {
                atomicAdd(&G_acc[O.off_W_plin + c*kRro + r], glg6[c] * s_uro_r[r]);
                atomicAdd(&G_acc[O.off_W_pres + c*kRro + r], glg6[c] * s_hro_r[r]);
                gu_ro[r] += glg6[c] * P[O.off_W_plin + c*kRro + r];
                gh_ro[r] += glg6[c] * P[O.off_W_pres + c*kRro + r];
            }
            for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&G_acc[O.off_W_pphi + c*kPhaseDim + p], glg6[c] * s_phi[p]);
        }
        for (int c = 0; c < 4; ++c) {
            atomicAdd(&G_acc[O.off_b_c + c], gcraw[c]);
            for (int r = 0; r < kRro; ++r) {
                atomicAdd(&G_acc[O.off_W_clin + c*kRro + r], gcraw[c] * s_uro_r[r]);
                atomicAdd(&G_acc[O.off_W_cres + c*kRro + r], gcraw[c] * s_hro_r[r]);
                gu_ro[r] += gcraw[c] * P[O.off_W_clin + c*kRro + r];
                gh_ro[r] += gcraw[c] * P[O.off_W_cres + c*kRro + r];
            }
            for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&G_acc[O.off_W_cphi + c*kPhaseDim + p], gcraw[c] * s_phi[p]);
        }
        for (int r = 0; r < kRro; ++r) {
            const float gzf = gh_ro[r] * d_silu_d(s_zf_r[r]);
            const float th = tanhf(s_fg_r[r]);
            const float gfg = gzf * s_uro_r[r] * (1.0f - th * th);
            s_guro_r[r] = gu_ro[r] + gzf * (1.0f + th);
            for (int p = 0; p < kPhaseDim; ++p) {
                atomicAdd(&G_acc[O.off_W_fg + r*kPhaseDim + p], gfg * s_phi[p]);
                atomicAdd(&G_acc[O.off_W_fb + r*kPhaseDim + p], gzf * s_phi[p]);
            }
        }
    }
    __syncthreads();

    // Parallel V_ro backward -> s_gzval
    for (int f = tid; f < kValFeat; f += 192) {
        float gz = 0.0f;
        for (int r = 0; r < kRro; ++r) {
            atomicAdd(&G_acc[O.off_V_ro + r * kValFeat + f], s_guro_r[r] * s_zval[f]);
            gz += s_guro_r[r] * P[O.off_V_ro + r * kValFeat + f];
        }
        s_gzval[f] = gz;
    }
    __syncthreads();

    // Unpack s_gzval -> s_gMcur, s_gMglb, s_gM0
    for (int idx = tid; idx < kNumRegs * kD; idx += 192) {
        s_gMcur[idx / kD][idx % kD] = s_gzval[idx];
        s_gM0[idx / kD][idx % kD] = 0.0f;
        s_gMraw[idx / kD][idx % kD] = 0.0f;
    }
    if (tid < kD) {
        s_gMglb[tid] = s_gzval[kNumRegs * kD + tid];
        const float mu = 0.25f * (s_Min[Km][0][tid] + s_Min[Km][1][tid] + s_Min[Km][2][tid] + s_Min[Km][3][tid]);
        const float gs = s_gzval[(kNumRegs + 1) * kD + tid] / (4.0f * s_zval[(kNumRegs + 1) * kD + tid]);
        for (int r = 0; r < 4; ++r) s_gMcur[r][tid] += gs * (s_Min[Km][r][tid] - mu);
    }
    __syncthreads();

    // 4. Macro PDE BPTT Backward (Km-1 .. 0)
    if (tid < kRaxM) s_gax_phi[tid] = 0.0f;
    for (int idx = tid; idx < kH * 36; idx += 192) s_gm_Emac[idx / 36][idx % 36] = 0.0f;
    for (int idx = tid; idx < kH * 9;  idx += 192) s_gm_Mqk[idx / 9][idx % 9] = 0.0f;
    __syncthreads();

    for (int km = Km - 1; km >= 0; --km) {
        for (int idx = tid; idx < kNumRegs * kD; idx += 192) s_gMmid[idx / kD][idx % kD] = 0.0f;
        __syncthreads();

        // Macro MLP backward (6 warps = 1 warp/region)
        const int rw = tid >> 5, wl = tid & 31;
        if (wl < kH) {
            float gBm[3]{}, gcom = 0.0f, ggam = 0.0f;
            d_s2_llg_bwd(&s_Mmid[km][rw][3*wl], &s_Bmix[km][rw][3*wl], s_comm[wl], s_gamm[wl],
                         &s_gMcur[rw][3*wl], &s_gMmid[rw][3*wl], gBm, gcom, ggam);
            atomicAdd(&G_acc[O.off_m_omm + wl], gcom * 0.5f * d_sig(P[O.off_m_omm + wl]));
            const float sg = d_sig(P[O.off_m_gamm + wl]);
            atomicAdd(&G_acc[O.off_m_gamm + wl], ggam * 0.8f * sg * (1.0f - sg));
            for (int q = 0; q < 3; ++q) {
                const int d = 3 * wl + q;
                s_gBm[rw][d] = gBm[q];
                atomicAdd(&G_acc[O.off_m_bout + d], gBm[q]);
                for (int r = 0; r < kRaxM; ++r) atomicAdd(&G_acc[O.off_m_qout + d*kRaxM + r], gBm[q] * s_dn[km][rw][r]);
            }
        }
        __syncwarp();
        if (wl < kRaxM) {
            float gd = 0.0f;
            for (int d = 0; d < kD; ++d) gd += s_gBm[rw][d] * P[O.off_m_qout + d * kRaxM + wl];
            s_gdn[rw][wl] = gd;
            atomicAdd(&G_acc[O.off_m_bdn + wl], gd);
            for (int k = 0; k < kDhidM; ++k) atomicAdd(&G_acc[O.off_m_wdn + wl*kDhidM + k], gd * s_hid[km][rw][k]);
        }
        __syncwarp();
        {
            float gh = 0.0f;
            for (int r = 0; r < kRaxM; ++r) gh += s_gdn[rw][r] * P[O.off_m_wdn + r * kDhidM + wl];
            const float gu = gh * d_silu_d(s_up[km][rw][wl]);
            s_ghid[rw][wl] = gu;
            atomicAdd(&G_acc[O.off_m_bup + wl], gu);
            for (int r = 0; r < kRaxM; ++r) atomicAdd(&G_acc[O.off_m_wup + wl*kRaxM + r], gu * s_ax[km][rw][r]);
        }
        __syncwarp();
        if (wl < kRaxM) {
            float ga = s_gdn[rw][wl];
            for (int k = 0; k < kDhidM; ++k) ga += s_ghid[rw][k] * P[O.off_m_wup + k * kRaxM + wl];
            s_gax[rw][wl] = ga;
            atomicAdd(&s_gax_phi[wl], ga);
            const int base = O.off_m_pin + wl * (2 * kD);
            for (int d = 0; d < kD; ++d) {
                atomicAdd(&G_acc[base + d],      ga * s_Mmid[km][rw][d]);
                atomicAdd(&G_acc[base + kD + d], ga * s_M0[rw][d]);
            }
        }
        __syncwarp();
        for (int d = wl; d < kD; d += 32) {
            float gm = 0.0f, g0 = 0.0f;
            for (int r = 0; r < kRaxM; ++r) {
                const int base = O.off_m_pin + r * (2 * kD);
                gm += s_gax[rw][r] * P[base + d];
                g0 += s_gax[rw][r] * P[base + kD + d];
            }
            s_gMmid[rw][d] += gm;
            s_gM0[rw][d]   += g0;
        }
        __syncthreads();

        // Macro Attention backward (24 threads = 1 thread per head!)
        for (int idx = tid; idx < kNumRegs * kD; idx += 192) s_gMcur[idx / kD][idx % kD] = 0.0f;
        __syncthreads();
        if (tid < kH) {
            const int h = tid;
            const float* M = s_Mqk[h], *rV = P + O.off_m_rV + h * 3;
            const float vs = P[O.off_m_vscale + h];
            float gu_all[kNumRegs][3]{}, gcom_h = 0.0f, ggam_h = 0.0f, gvs_h = 0.0f, grV_h[3]{};
            for (int i = 0; i < kNumRegs; ++i) {
                float gBa[3]{};
                d_s2_llg_bwd(&s_Min[km][i][3*h], &s_Battn[km][i][3*h], s_coma[h], s_gama[h],
                             &s_gMmid[i][3*h], &s_gMcur[i][3*h], gBa, gcom_h, ggam_h);
                const float* u = &s_au[km][i][3*h];
                float ru[3]; d_rot3_fwd(rV, u, ru);
                gvs_h += gBa[0]*ru[0] + gBa[1]*ru[1] + gBa[2]*ru[2];
                const float gru[3] = {vs*gBa[0], vs*gBa[1], vs*gBa[2]};
                d_rot3_bwd(rV, u, gru, grV_h, gu_all[i]);
            }
            atomicAdd(&G_acc[O.off_m_oma + h], gcom_h * 0.5f * d_sig(P[O.off_m_oma + h]));
            const float sg = d_sig(P[O.off_m_gama + h]);
            atomicAdd(&G_acc[O.off_m_gama + h], ggam_h * 0.8f * sg * (1.0f - sg));
            atomicAdd(&G_acc[O.off_m_vscale + h], gvs_h);
            for (int q = 0; q < 3; ++q) atomicAdd(&G_acc[O.off_m_rV + h*3 + q], grV_h[q]);

            const float sb = d_sig(P[O.off_m_beta + h]);
            const float dbeta = 9.9f * sb * (1.0f - sb);
            float gbeta_h = 0.0f;
            for (int i = 0; i < kNumRegs; ++i) {
                const float* si = &s_Min[km][i][3*h];
                const float qi[3] = {M[0]*si[0]+M[1]*si[1]+M[2]*si[2], M[3]*si[0]+M[4]*si[1]+M[5]*si[2], M[6]*si[0]+M[7]*si[1]+M[8]*si[2]};
                const float* Ai = &s_aA[km][h][i * kNumRegs];
                float gA[kNumRegs], dot_AgA = 0.0f;
                for (int j = 0; j < kNumRegs; ++j) {
                    const float* sj = &s_Min[km][j][3*h];
                    gA[j] = gu_all[i][0]*sj[0] + gu_all[i][1]*sj[1] + gu_all[i][2]*sj[2];
                    dot_AgA += Ai[j] * gA[j];
                    for (int q = 0; q < 3; ++q) s_gMcur[j][3*h + q] += Ai[j] * gu_all[i][q];
                }
                float gqi[3]{};
                for (int j = 0; j < kNumRegs; ++j) {
                    const float gz = Ai[j] * (gA[j] - dot_AgA);
                    s_gm_Emac[h][i * kNumRegs + j] += gz;
                    const float* sj = &s_Min[km][j][3*h];
                    gbeta_h += gz * (qi[0]*sj[0] + qi[1]*sj[1] + qi[2]*sj[2]) * dbeta;
                    const float bgz = s_beta[h] * gz;
                    gqi[0] += bgz*sj[0]; gqi[1] += bgz*sj[1]; gqi[2] += bgz*sj[2];
                    s_gMcur[j][3*h+0] += bgz*qi[0]; s_gMcur[j][3*h+1] += bgz*qi[1]; s_gMcur[j][3*h+2] += bgz*qi[2];
                }
                for (int a = 0; a < 3; ++a)
                    for (int c = 0; c < 3; ++c) {
                        s_gm_Mqk[h][a*3 + c] += gqi[a] * si[c];
                        s_gMcur[i][3*h + c]  += M[a*3 + c] * gqi[a];
                    }
            }
            atomicAdd(&G_acc[O.off_m_beta + h], gbeta_h);
        }
        __syncthreads();
    }

    // Collapse macro spatial & pphi grads
    if (tid < kRaxM) {
        for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&G_acc[O.off_m_pphi + tid*kPhaseDim + p], s_gax_phi[tid] * s_phi[p]);
    }
    if (tid < kH) {
        const int h = tid;
        float gabw[5]{}, gang[2]{};
        d_mqk_bwd(P + O.off_m_mqk_abw + h*5, P + O.off_m_mqk_ang + h*2, s_gm_Mqk[h], gabw, gang);
        for (int k = 0; k < 5; ++k) atomicAdd(&G_acc[O.off_m_mqk_abw + h*5 + k], gabw[k]);
        for (int k = 0; k < 2; ++k) atomicAdd(&G_acc[O.off_m_mqk_ang + h*2 + k], gang[k]);
        for (int p = 0; p < 36; ++p) {
            const float ge = s_gm_Emac[h][p];
            atomicAdd(&G_acc[O.off_m_ebias + p], ge);
            for (int rk = 0; rk < kEmRank; ++rk) {
                atomicAdd(&G_acc[O.off_m_eU + h*kEmRank + rk], ge * P[O.off_m_eV + rk*36 + p]);
                atomicAdd(&G_acc[O.off_m_eV + rk*36 + p], ge * P[O.off_m_eU + h*kEmRank + rk]);
            }
        }
    }

    // 5. Macro Init S^2 + M_norm Backward -> s_gMraw
    if (tid < kNumRegs * kH) {
        const int r = tid / kH, h = tid % kH;
        const float* m0 = &s_M0[r][3*h];
        const float gm[3] = {s_gM0[r][3*h+0] + s_gMcur[r][3*h+0],
                             s_gM0[r][3*h+1] + s_gMcur[r][3*h+1],
                             s_gM0[r][3*h+2] + s_gMcur[r][3*h+2]};
        const float dot = gm[0]*m0[0] + gm[1]*m0[1] + gm[2]*m0[2];
        const float inv = s_M0_inv[r][h];
        for (int q = 0; q < 3; ++q) {
            const float gx = (gm[q] - dot * m0[q]) * inv;
            s_gMraw[r][3*h + q] = gx;
            atomicAdd(&G_acc[O.off_m_tbias + r*kD + 3*h + q], gx);
        }
        if (r < 4) {
            const int g = h / 6;
            const float sc = (s_gzval[(kNumRegs + 2) * kD + g * 4 + r] / 6.0f) / s_Mraw_nrm[r][h];
            for (int q = 0; q < 3; ++q) s_gMraw[r][3*h + q] += sc * s_Mraw[r][3*h + q];
        }
    }
    __syncthreads();

    // 6. Final Kadanoff Restriction Reverse-CSR Zero-Atomic Gather -> gS_fin[b, 26, 72]
    for (int idx = tid; idx < kN * kH; idx += 192) {
        const int sq = idx / kH, h = idx % kH;
        const size_t o = (size_t(b) * kN + sq) * kD + 3 * h;
        float gs[3] = {s_gMglb[3*h+0] / float(kN), s_gMglb[3*h+1] / float(kN), s_gMglb[3*h+2] / float(kN)};
        const float* sf = S_fin + o;
        const int cnt = d_tgeo.sq_reg_cnt[sq];
        for (int m = 0; m < cnt; ++m) {
            const int r = d_tgeo.sq_reg_id[sq][m];
            const int sl = d_tgeo.sq_reg_slot[sq][m];
            const float inv_l = d_tgeo.sq_reg_invl[sq][m];
            const int roff = O.off_vrot + (sl * kH + h) * 3;
            const float gy[3] = {inv_l * s_gMraw[r][3*h+0], inv_l * s_gMraw[r][3*h+1], inv_l * s_gMraw[r][3*h+2]};
            float grv[3]{};
            d_rot3_bwd(P + roff, sf, gy, grv, gs);
            for (int q = 0; q < 3; ++q) atomicAdd(&G_acc[roff + q], grv[q]);
        }
        gS_fin[o+0] = gs[0]; gS_fin[o+1] = gs[1]; gS_fin[o+2] = gs[2];
    }
}

// -----------------------------------------------------------------------------
// TF32 Tensor-Core Row-Major GEMM Helper
// -----------------------------------------------------------------------------
inline void SgemmRM(cublasHandle_t handle, bool transA, bool transB,
                    int M, int N, int K, float alpha,
                    const float* A, int lda, const float* B, int ldb,
                    float beta, float* C, int ldc) {
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        transB ? CUBLAS_OP_T : CUBLAS_OP_N,
        transA ? CUBLAS_OP_T : CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda,
        &beta, C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// -----------------------------------------------------------------------------
// Complete GPU Trainer Context (Forward + Backward + MP-2S + Gradcheck)
// -----------------------------------------------------------------------------
class CirnoGpuTrainer {
public:
    ~CirnoGpuTrainer() { Release(); }

    void Init(const CirnoSpec& sp, int max_batch) {
        Release();
        sp_ = sp;
        O_ = MakeOffs(sp);
        max_B_ = max_batch;
        Ktot_ = sp.K1 + sp.K2;
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_TF32_TENSOR_OP_MATH));

        CUDA_CHECK(cudaMalloc(&d_P_, size_t(sp.total_params) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_G_, size_t(sp.total_params) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_smp_, size_t(max_B_) * sizeof(DeviceTrainSample)));
        CUDA_CHECK(cudaMalloc(&d_loss_, sizeof(float)));

        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaMalloc(&d_Mqk_[s], kH * 9 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Efull_[s], kH * kN * kN * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sc_[s], kH * 5 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gMqk_[s], kH * 9 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gEfull_[s], kH * kN * kN * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_com_m_[s], kH * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gam_m_[s], kH * sizeof(float)));
        }
        CUDA_CHECK(cudaFuncSetAttribute(k_macro_readout_fwd_bwd,
            cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(MacroSmem))));

        const size_t bn = size_t(max_B_) * kN;
        CUDA_CHECK(cudaMalloc(&d_S0_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Scur_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_einv_, bn * kH * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gS0_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gScur_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gSmid_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gBmix_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gdn_, bn * kRax * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ghid_, bn * kDhid * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gup_, bn * kDhid * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gax_, bn * kRax * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_S_pre_vc_, bn * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_M_vc_, size_t(max_B_) * kVcNodes * kD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B_vc_, bn * kD * sizeof(float)));

        tape_.resize(size_t(Ktot_));
        for (int tk = 0; tk < Ktot_; ++tk) {
            CUDA_CHECK(cudaMalloc(&tape_[tk].Sin,    bn * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].Smid,   bn * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].Battn,  bn * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].attn_u, bn * kD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].attn_A, size_t(max_B_) * kH * kN * kN * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].ax,     bn * kRax * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].up_pre, bn * kDhid * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].hid,    bn * kDhid * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].dn,     bn * kRax * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&tape_[tk].Bmix,   bn * kD * sizeof(float)));
        }
    }

    float ForwardBackwardBatchGpu(const std::vector<float>& P, const DeviceTrainSample* h_smp,
                                  int B, std::vector<float>& G_out, float lam_eq, float lam_cf) {
        const int rows = B * kN;
        CUDA_CHECK(cudaMemcpy(d_P_, P.data(), size_t(sp_.total_params) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_smp_, h_smp, size_t(B) * sizeof(DeviceTrainSample), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_G_, 0, size_t(sp_.total_params) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaMemset(d_gMqk_[s], 0, kH * 9 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_gEfull_[s], 0, kH * kN * kN * sizeof(float)));
            k_precompute_stage<<<kH, 256>>>(d_P_, O_, s, d_Mqk_[s], d_Efull_[s], d_sc_[s]);
        }

        // 1. Embedding Forward
        k_embed_fwd<<<B, 256>>>(d_smp_, d_P_, O_, B, d_S0_, d_Scur_, d_einv_);

        auto fwd_micro = [&](int tk, int s) {
            auto& tp = tape_[size_t(tk)];
            const auto& blk = O_.blk[s];
            CUDA_CHECK(cudaMemcpy(tp.Sin, d_Scur_, size_t(rows) * kD * sizeof(float), cudaMemcpyDeviceToDevice));
            k_micro_attn_fwd<<<dim3(B, 3), 256>>>(tp.Sin, d_smp_, d_P_, O_, s, d_Mqk_[s], d_Efull_[s], d_sc_[s],
                                                  B, tp.Smid, tp.Battn, tp.attn_u, tp.attn_A);
            // TF32 Tensor-Core Reaction MLP:
            // ax[rows, R_ax] = Smid[rows, D] @ P_in[:, 0:D]^T + S0[rows, D] @ P_in[:, D:2D]^T
            SgemmRM(cublas_, false, true, rows, kRax, kD, 1.0f, tp.Smid, kD, d_P_ + blk.P_in, 2 * kD, 0.0f, tp.ax, kRax);
            SgemmRM(cublas_, false, true, rows, kRax, kD, 1.0f, d_S0_, kD, d_P_ + blk.P_in + kD, 2 * kD, 1.0f, tp.ax, kRax);
            // up_pre[rows, d_hid] = ax @ W_up^T + b_up -> SiLU -> hid
            SgemmRM(cublas_, false, true, rows, kDhid, kRax, 1.0f, tp.ax, kRax, d_P_ + blk.W_up, kRax, 0.0f, tp.up_pre, kDhid);
            k_add_bias_silu<<<(rows * kDhid + 255) / 256, 256>>>(tp.up_pre, d_P_ + blk.b_up, tp.up_pre, tp.hid, rows, kDhid);
            // dn[rows, R_ax] = hid @ W_dn^T + ax + b_dn
            SgemmRM(cublas_, false, true, rows, kRax, kDhid, 1.0f, tp.hid, kDhid, d_P_ + blk.W_dn, kDhid, 0.0f, tp.dn, kRax);
            k_add_res_bias<<<(rows * kRax + 255) / 256, 256>>>(tp.ax, d_P_ + blk.b_dn, tp.dn, rows, kRax);
            // Bmix[rows, D] = dn @ Q_out^T + b_out -> Mix LLG -> Scur
            SgemmRM(cublas_, false, true, rows, kD, kRax, 1.0f, tp.dn, kRax, d_P_ + blk.Q_out, kRax, 0.0f, tp.Bmix, kD);
            // Extract com_m / gam_m from d_sc_[s] or compute inline via kernel
            // Use dedicated com/gam offsets (stride 5 in d_sc_[s]: index 3,4) -> pack tiny device helper?
            // Even cleaner: compute com/gam right from P[blk.omega_m/gamma_m] in k_add_bias_llg_fwd!
            // Wait: d_sc_[s] is [H, 5]; pass stage com_m/gam_m arrays? Let's pass P directly in k_mix_llg_fwd!
            k_add_bias_llg_fwd<<<(rows * kH + 255) / 256, 256>>>(
                tp.Smid, tp.Bmix, d_P_ + blk.b_out, d_com_m_[s], d_gam_m_[s], d_Scur_, rows, kH, kD);
        };

        // Fill contiguous com_m / gam_m vectors for fast Mix LLG
        for (int s = 0; s < 2; ++s) {
            float h_cm[kH], h_gm[kH];
            for (int h = 0; h < kH; ++h) {
                h_cm[h] = 0.5f * math_detail::Sp(P[size_t(sp_.blk[s].omega_m + h)]);
                h_gm[h] = 0.8f * math_detail::Sig(P[size_t(sp_.blk[s].gamma_m + h)]);
            }
            CUDA_CHECK(cudaMemcpy(d_com_m_[s], h_cm, sizeof(h_cm), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gam_m_[s], h_gm, sizeof(h_gm), cudaMemcpyHostToDevice));
        }

        for (int k = 0; k < sp_.K1; ++k) fwd_micro(k, 0);
        if (sp_.K1 > 0 && sp_.K2 > 0) {
            CUDA_CHECK(cudaMemcpy(d_S_pre_vc_, d_Scur_, size_t(rows) * kD * sizeof(float), cudaMemcpyDeviceToDevice));
            k_vcycle_fwd<<<dim3(B, 3), 256>>>(d_S_pre_vc_, d_smp_, d_P_, O_, B, d_M_vc_, d_B_vc_, d_Scur_);
        }
        for (int k = 0; k < sp_.K2; ++k) fwd_micro(sp_.K1 + k, 1);

        // Fused Final Restriction + Macro PDE + Readout Forward & Backward -> d_gScur_
        CUDA_CHECK(cudaMemset(d_gS0_, 0, size_t(rows) * kD * sizeof(float)));
        k_macro_readout_fwd_bwd<<<B, 192, sizeof(MacroSmem)>>>(
            d_Scur_, d_smp_, d_P_, O_, sp_.Km, lam_eq, lam_cf, B, d_gScur_, d_G_, d_loss_);

        auto bwd_micro = [&](int tk, int s) {
            const auto& tp = tape_[size_t(tk)];
            const auto& blk = O_.blk[s];
            CUDA_CHECK(cudaMemset(d_gSmid_, 0, size_t(rows) * kD * sizeof(float)));
            // Mix LLG bwd -> d_gSmid_ (+=), d_gBmix_, G_acc[omega_m, gamma_m, b_out]
            k_mix_llg_bwd<<<(rows * kH + 255) / 256, 256>>>(
                tp.Smid, tp.Bmix, d_gScur_, d_P_, blk.omega_m, blk.gamma_m, blk.b_out,
                d_gSmid_, d_gBmix_, d_G_, rows, kH, kD);
            // Q_out^T grad & gdn: gQ_out[D, R_ax] += gBmix^T @ dn; gdn[rows, R_ax] = gBmix @ Q_out
            SgemmRM(cublas_, true, false, kD, kRax, rows, 1.0f, d_gBmix_, kD, tp.dn, kRax, 1.0f, d_G_ + blk.Q_out, kRax);
            SgemmRM(cublas_, false, false, rows, kRax, kD, 1.0f, d_gBmix_, kD, d_P_ + blk.Q_out, kRax, 0.0f, d_gdn_, kRax);
            // b_dn, W_dn, ghid
            k_col_sum_add<<<1, kRax>>>(d_gdn_, d_G_ + blk.b_dn, rows, kRax);
            SgemmRM(cublas_, true, false, kRax, kDhid, rows, 1.0f, d_gdn_, kRax, tp.hid, kDhid, 1.0f, d_G_ + blk.W_dn, kDhid);
            SgemmRM(cublas_, false, false, rows, kDhid, kRax, 1.0f, d_gdn_, kRax, d_P_ + blk.W_dn, kDhid, 0.0f, d_ghid_, kDhid);
            // SiLU bwd + b_up + W_up + gax (+ residual gdn!)
            k_silu_bwd_bias<<<(rows * kDhid + 255) / 256, 256>>>(d_ghid_, tp.up_pre, d_gup_, d_G_ + blk.b_up, rows, kDhid);
            SgemmRM(cublas_, true, false, kDhid, kRax, rows, 1.0f, d_gup_, kDhid, tp.ax, kRax, 1.0f, d_G_ + blk.W_up, kRax);
            SgemmRM(cublas_, false, false, rows, kRax, kDhid, 1.0f, d_gup_, kDhid, d_P_ + blk.W_up, kRax, 0.0f, d_gax_, kRax);
            k_vec_add<<<(rows * kRax + 255) / 256, 256>>>(d_gdn_, d_gax_, rows * kRax);
            // P_in grad & gSmid (+=) & gS0 (+=)
            SgemmRM(cublas_, true, false, kRax, kD, rows, 1.0f, d_gax_, kRax, tp.Smid, kD, 1.0f, d_G_ + blk.P_in, 2 * kD);
            SgemmRM(cublas_, true, false, kRax, kD, rows, 1.0f, d_gax_, kRax, d_S0_, kD, 1.0f, d_G_ + blk.P_in + kD, 2 * kD);
            SgemmRM(cublas_, false, false, rows, kD, kRax, 1.0f, d_gax_, kRax, d_P_ + blk.P_in, 2 * kD, 1.0f, d_gSmid_, kD);
            SgemmRM(cublas_, false, false, rows, kD, kRax, 1.0f, d_gax_, kRax, d_P_ + blk.P_in + kD, 2 * kD, 1.0f, d_gS0_, kD);
            // Micro Attention bwd -> d_gScur_
            k_micro_attn_bwd<<<dim3(B, 3), 256>>>(
                tp.Sin, tp.Battn, tp.attn_u, tp.attn_A, d_gSmid_, d_smp_, d_P_, O_, s,
                d_Mqk_[s], d_sc_[s], B, d_gScur_, d_G_, d_gEfull_[s], d_gMqk_[s]);
        };

        for (int k = sp_.K2 - 1; k >= 0; --k) bwd_micro(sp_.K1 + k, 1);
        if (sp_.K1 > 0 && sp_.K2 > 0) {
            CUDA_CHECK(cudaMemcpy(d_gSmid_, d_gScur_, size_t(rows) * kD * sizeof(float), cudaMemcpyDeviceToDevice));
            k_vcycle_bwd<<<dim3(B, 3), 256>>>(d_S_pre_vc_, d_M_vc_, d_B_vc_, d_gSmid_, d_smp_, d_P_, O_, B, d_gScur_, d_G_);
        }
        for (int k = sp_.K1 - 1; k >= 0; --k) bwd_micro(k, 0);

        // Stage-end spatial collapses (once per stage!) + Embedding backward
        for (int s = 0; s < 2; ++s) {
            k_collapse_stage_spatial<<<kH, 32>>>(d_P_, O_, s, d_gEfull_[s], d_gMqk_[s], d_G_);
        }
        k_embed_bwd<<<(kN * kH + 127) / 128, 128>>>(d_smp_, d_S0_, d_einv_, d_gS0_, d_gScur_, O_, B, d_G_);

        G_out.resize(size_t(sp_.total_params));
        float h_loss = 0.0f;
        CUDA_CHECK(cudaMemcpy(G_out.data(), d_G_, size_t(sp_.total_params) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
        return h_loss;
    }

private:
    struct GpuTape {
        float *Sin = nullptr, *Smid = nullptr, *Battn = nullptr, *attn_u = nullptr, *attn_A = nullptr;
        float *ax = nullptr, *up_pre = nullptr, *hid = nullptr, *dn = nullptr, *Bmix = nullptr;
    };

    void Release() {
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_P_); cf(d_G_); cf(d_loss_);
        if (d_smp_) { cudaFree(d_smp_); d_smp_ = nullptr; }
        for (int s = 0; s < 2; ++s) {
            cf(d_Mqk_[s]); cf(d_Efull_[s]); cf(d_sc_[s]);
            cf(d_gMqk_[s]); cf(d_gEfull_[s]); cf(d_com_m_[s]); cf(d_gam_m_[s]);
        }
        cf(d_S0_); cf(d_Scur_); cf(d_einv_); cf(d_gS0_); cf(d_gScur_); cf(d_gSmid_);
        cf(d_gBmix_); cf(d_gdn_); cf(d_ghid_); cf(d_gup_); cf(d_gax_);
        cf(d_S_pre_vc_); cf(d_M_vc_); cf(d_B_vc_);
        for (auto& tp : tape_) {
            cf(tp.Sin); cf(tp.Smid); cf(tp.Battn); cf(tp.attn_u); cf(tp.attn_A);
            cf(tp.ax); cf(tp.up_pre); cf(tp.hid); cf(tp.dn); cf(tp.Bmix);
        }
        tape_.clear();
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    }

    CirnoSpec sp_{};
    ParamOffs O_{};
    int max_B_ = 0, Ktot_ = 0;
    cublasHandle_t cublas_ = nullptr;
    float *d_P_ = nullptr, *d_G_ = nullptr, *d_loss_ = nullptr;
    DeviceTrainSample* d_smp_ = nullptr;
    float *d_Mqk_[2]{}, *d_Efull_[2]{}, *d_sc_[2]{}, *d_gMqk_[2]{}, *d_gEfull_[2]{};
    float *d_com_m_[2]{}, *d_gam_m_[2]{};
    float *d_S0_ = nullptr, *d_Scur_ = nullptr, *d_einv_ = nullptr;
    float *d_gS0_ = nullptr, *d_gScur_ = nullptr, *d_gSmid_ = nullptr;
    float *d_gBmix_ = nullptr, *d_gdn_ = nullptr, *d_ghid_ = nullptr, *d_gup_ = nullptr, *d_gax_ = nullptr;
    float *d_S_pre_vc_ = nullptr, *d_M_vc_ = nullptr, *d_B_vc_ = nullptr;
    std::vector<GpuTape> tape_;
};

inline DeviceTrainSample PackTrainSample(const BgTrainSample& s) {
    DeviceTrainSample d{};
    Layer0BgOut l0;
    RunLayer0Bg(s.board, l0);
    std::memcpy(d.df, l0.df, sizeof(d.df));
    std::memcpy(d.gmask, l0.gmask, sizeof(d.gmask));
    std::memcpy(d.phi, l0.phi, sizeof(d.phi));
    std::memcpy(d.omask, l0.outcome_mask, 6);
    uint32_t bm = 0u;
    for (int i = 1; i <= 24; ++i) if (s.board[i] == 1 || s.board[i] == -1) bm |= (1u << i);
    d.blot_mask = bm;
    Probs5To6(s.probs, l0.outcome_mask, d.t6);
    d.t_eq = (2.0f * s.probs[0] - 1.0f) + (s.probs[1] - s.probs[3]) + (s.probs[2] - s.probs[4]);
    std::memcpy(d.t_cf, s.cf, sizeof(d.t_cf));
    d.has_cf = s.has_cf;
    d.weight = s.weight;
    return d;
}

static bool LoadBinaryDataset(const std::string& path, std::vector<BgTrainSample>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    BinaryBgHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != 0x31443943u) return false;
    out.resize(hdr.count);
    f.read(reinterpret_cast<char*>(out.data()), size_t(hdr.count) * sizeof(BgTrainSample));
    return bool(f);
}

} // namespace train_gpu
} // namespace cirno9bg

int main(int argc, char** argv) {
    using namespace cirno9bg;
    InitBgGeoTables();

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Cirno9bg RTX 5090 (sm_120) GPU Autograd Trainer | Device: %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::string data_path, val_path, out_path = "weights/cirno9bg_champion.c9bg", init_path;
    int epochs = 40, batch = 512;
    float lr_max = 3.0e-3f, lr_min = 3.0e-5f, wd = 0.01f, lam_eq = 2.0f, lam_cf = 1.5f;
    bool run_gradcheck = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--init" && i + 1 < argc) init_path = argv[++i];
        else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = std::atof(argv[++i]);
        else if (a == "--wd" && i + 1 < argc) wd = std::atof(argv[++i]);
        else if (a == "--lam-eq" && i + 1 < argc) lam_eq = std::atof(argv[++i]);
        else if (a == "--lam-cf" && i + 1 < argc) lam_cf = std::atof(argv[++i]);
        else if (a == "--gradcheck") run_gradcheck = true;
    }

    // Upload L1-cached __device__ geometry & reverse-CSR tables
    {
        train_gpu::DeviceTrainGeo hg{};
        const auto& G = GeoTables();
        std::memcpy(hg.ana26, G.ana26_f32, sizeof(hg.ana26));
        std::memcpy(hg.reg_len, G.reg_len, sizeof(hg.reg_len));
        std::memcpy(hg.reg_sq, G.reg_sq, sizeof(hg.reg_sq));
        std::memcpy(hg.reg_slot, G.reg_slot, sizeof(hg.reg_slot));
        std::memcpy(hg.vc_idx, G.vc_idx, sizeof(hg.vc_idx));
        std::memcpy(hg.vc_wt, G.vc_wt, sizeof(hg.vc_wt));
        std::memcpy(hg.sq_reg_cnt, G.sq_reg_cnt, sizeof(hg.sq_reg_cnt));
        std::memcpy(hg.sq_reg_id, G.sq_reg_id, sizeof(hg.sq_reg_id));
        std::memcpy(hg.sq_reg_slot, G.sq_reg_slot, sizeof(hg.sq_reg_slot));
        for (int sq = 0; sq < kNodes; ++sq)
            for (int c = 0; c < G.sq_reg_cnt[sq]; ++c)
                hg.sq_reg_invl[sq][c] = 1.0f / float(G.reg_len[G.sq_reg_id[sq][c]]);
        CUDA_CHECK(cudaMemcpyToSymbol(train_gpu::d_tgeo, &hg, sizeof(hg)));
    }

    CirnoSpec sp = CirnoSpec::Build(1);
    std::vector<float> P = init_path.empty() ? InitParams(sp, 20261226u) : std::vector<float>{};
    if (!init_path.empty()) sp = LoadCkpt(init_path, P);

    train_gpu::CirnoGpuTrainer trainer;
    trainer.Init(sp, std::max(batch, 64));

    if (run_gradcheck || data_path.empty()) {
        // Compare GPU autograd directly against CPU exact analytic gradients on full 31,938-param spec!
        std::vector<BgTrainSample> probe(2);
        probe[0].board = kStartingBoard;
        probe[0].probs[0] = 0.54f; probe[0].probs[1] = 0.16f; probe[0].probs[3] = 0.12f;
        probe[0].cf[0] = 0.12f; probe[0].cf[1] = 0.08f; probe[0].cf[2] = 0.20f; probe[0].cf[3] = -0.02f;
        probe[0].has_cf = 1; probe[0].weight = 1.0f;
        probe[1].board = {1, -2, 1, 0, -1, 3, 4, 0, 2, -2, 0, 1, -3, 2, 0, 0, -2, 0, -1, -2, 1, 0, 0, 0, 0, 1};
        probe[1].probs[0] = 0.38f; probe[1].probs[1] = 0.09f; probe[1].probs[3] = 0.22f;
        probe[1].cf[0] = -0.35f; probe[1].cf[1] = -0.28f; probe[1].cf[2] = -0.22f; probe[1].cf[3] = -0.45f;
        probe[1].has_cf = 1; probe[1].weight = 1.2f;

        std::vector<train_gpu::DeviceTrainSample> d_probe = {
            train_gpu::PackTrainSample(probe[0]), train_gpu::PackTrainSample(probe[1])
        };
        std::vector<float> G_gpu, G_cpu;
        const float l_gpu = trainer.ForwardBackwardBatchGpu(P, d_probe.data(), 2, G_gpu, lam_eq, lam_cf);
        const float l_cpu = ForwardBackwardBatch(sp, P, probe.data(), 2, G_cpu, lam_eq, lam_cf, 2);
        double max_rel = 0.0;
        std::string worst;
        for (const auto& s : sp.spans) {
            for (int i = s.off; i < s.off + s.len; ++i) {
                const double den = std::max(1e-4, std::fabs(double(G_cpu[size_t(i)])) + std::fabs(double(G_gpu[size_t(i)])));
                const double rel = std::fabs(double(G_gpu[size_t(i)]) - double(G_cpu[size_t(i)])) / den;
                if (rel > max_rel) { max_rel = rel; worst = s.name; }
            }
        }
        const bool g_ok = (max_rel < 5e-3 && std::fabs(double(l_gpu) - double(l_cpu)) < 1e-3);
        std::printf("  [GPU Autograd vs CPU Reference] 31,938 params | max_rel=%.2e (%s) | |dLoss|=%.2e -> [%s]\n",
                    max_rel, worst.c_str(), std::fabs(double(l_gpu) - double(l_cpu)), g_ok ? "PASS" : "FAIL");
        if (data_path.empty()) return g_ok ? 0 : 1;
    }

    std::vector<BgTrainSample> train_ds, val_ds;
    if (!train_gpu::LoadBinaryDataset(data_path, train_ds)) {
        std::fprintf(stderr, "Failed to load binary dataset %s\n", data_path.c_str());
        return 1;
    }
    if (!val_path.empty()) train_gpu::LoadBinaryDataset(val_path, val_ds);

    // Pre-pack Layer-0 features once on host (zero per-epoch Layer-0 recompute!)
    std::vector<train_gpu::DeviceTrainSample> packed(train_ds.size());
    for (size_t i = 0; i < train_ds.size(); ++i) packed[i] = train_gpu::PackTrainSample(train_ds[i]);

    opt::Mp2sHybridOptimizer mp2s;
    mp2s.Init(sp.total_params, sp.decay_mask, sp.BuildMp2sMatrices(), 160);
    mp2s.rms_mult = 0.25; mp2s.mat_lr_mult = 1.40; mp2s.refresh_every = 10;

    opt::WsdSchedule wsd;
    wsd.lr_max = lr_max; wsd.lr_min = lr_min; wsd.warmup_frac = 0.05f; wsd.quench_start = 0.78f;

    const int N_tr = int(packed.size());
    const int steps_ep = std::max(1, N_tr / batch);
    const int total_steps = epochs * steps_ep;
    const int swa_tail = std::min(8, std::max(1, epochs / 5));

    std::vector<int> perm(static_cast<size_t>(N_tr));
    for (int i = 0; i < N_tr; ++i) perm[size_t(i)] = i;
    std::mt19937 rng(20261226u);
    std::vector<train_gpu::DeviceTrainSample> mb(static_cast<size_t>(batch));
    std::vector<float> G;
    std::vector<double> swa_sum(size_t(sp.total_params), 0.0);
    int swa_cnt = 0, gstep = 0;

    for (int ep = 1; ep <= epochs; ++ep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::shuffle(perm.begin(), perm.end(), rng);
        double tr_loss = 0.0;
        for (int st = 0; st < steps_ep; ++st) {
            for (int b = 0; b < batch; ++b) mb[size_t(b)] = packed[size_t(perm[size_t(st * batch + b)])];
            const float lr = wsd.Eval(float(gstep) / float(std::max(1, total_steps - 1)));
            tr_loss += double(trainer.ForwardBackwardBatchGpu(P, mb.data(), batch, G, lam_eq, lam_cf));
            mp2s.Step(P.data(), G.data(), lr, wd, 1.0f, 8);
            ++gstep;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  ep %3d/%d | tr_loss=%.4f | %.2fs (%.1f K bd/s)\n",
                    ep, epochs, tr_loss / steps_ep, sec, double(steps_ep * batch) / (1000.0 * sec));
        std::fflush(stdout);
        if (ep > epochs - swa_tail) {
            for (int i = 0; i < sp.total_params; ++i) swa_sum[size_t(i)] += double(P[size_t(i)]);
            ++swa_cnt;
        }
    }
    if (swa_cnt > 0) {
        for (int i = 0; i < sp.total_params; ++i) P[size_t(i)] = float(swa_sum[size_t(i)] / double(swa_cnt));
    }
    SaveCkpt(out_path, sp, P);
    return 0;
}
