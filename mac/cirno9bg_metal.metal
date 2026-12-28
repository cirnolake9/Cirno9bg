// =============================================================================
// Cirno9bg — Apple Silicon Metal 3.1 Native-S^2 Spinor Backgammon Kernels
//   - Strictly <= 16 KB threadgroup memory across ALL kernels (2 TGs/core!)
//   - Zero-SMEM 32-lane simd_shuffle 26-node S^2 Flash Attention
//   - Exact 8-aligned simdgroup_half8x8 Reaction MLP (32, 72, 16, 48 -> 0 pad!)
//   - Zero-copy unified memory (MTLResourceStorageModeShared)
//   - Compile-time specialization via MTLFunctionConstantValues
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int kH        = 24;
constant int kD        = 72;
constant int kN        = 26;
constant int kNPad     = 32;
constant int kHopf     = 18;
constant int kPhaseDim = 48;
constant int kNumRegs  = 6;
constant int kVcNodes  = 8;
constant int kVcChans  = 6;
constant int kNumSlots = 8;
constant int kVcUntied = 4;
constant int kRax      = 16;
constant int kDhid     = 48;
constant int kRaxM     = 12;
constant int kDhidM    = 32;
constant int kValFeat  = 592;
constant int kRro      = 18;
constant float kUMaxS2 = 1.25f;
constant float kLog2E  = 1.44269504088896341f;

// Function constants for zero-branch runtime specialization
constant int FC_KM [[function_constant(0)]];

struct MtlBoardPack {
    int8_t b[26];
    int8_t pad[6];
};

struct MtlEvalOut {
    float probs[5];
    float cf[4];
    float cl_equity;
};

struct MtlGeoTables {
    int   reg_len[6];
    int   reg_sq[6][16];
    int   reg_slot[6][16];
    int   vc_idx[26][6][2];
    float vc_wt[26][6][2];
    int8_t dice_d1[21];
    int8_t dice_d2[21];
    int8_t dice_w[21];
    int8_t pad[1];
};

struct MtlStageWeights {
    float Mqk_log2[24][9];
    float Vmat[24][9];
    half  Efull_log2[24][26 * 32]; // FP16: halves L1/L2 footprint (40 KiB/stage) + half4 vector loads!
    float wg_log2[24][4];
    float com_a[24];
    float gam_a[24];
    float com_m[24];
    float gam_m[24];
    // Row-major [N_out, K_in] FP16 weights for simdgroup_load(..., transpose=true)
    half  pin_mid[16 * 72];
    half  pin_s0[16 * 72];
    half  W_up[48 * 16];
    half  b_up[48];
    half  W_dn[16 * 48];
    half  b_dn[16];
    half  Q_out[72 * 16];
    float b_out[72];
};

struct MtlWeights {
    half  pos_emb[26 * 72];
    half  hopf_w[18 * 72];
    MtlStageWeights st; // v14: single weight-tied Micro PDE block (halves L1/L2 footprint!)
    float Rmat_vc[4][24][9];
    float Rmat[8][24][9];
    float w_vc[24][6];
    float com_vc[24];
    float gam_vc[24];
    float m_tbias[6 * 72];
    float m_Mqk_log2[24][9];
    float m_Vmat[24][9];
    float m_Emac_log2[24][6 * 8];
    float m_com_a[24];
    float m_gam_a[24];
    float m_com_m[24];
    float m_gam_m[24];
    half  m_pin[12 * 144];
    float m_pphi[12 * 48];
    half  m_Wup[32 * 12];
    float m_bup[32];
    half  m_Wdn[12 * 32];
    float m_bdn[12];
    half  m_Qout[72 * 12];
    float m_bout[72];
    half  V_ro[18 * 592];
    float W_fg[18 * 48];
    float W_fb[18 * 48];
    float W_plin[6 * 18];
    float W_pres[6 * 18];
    float W_pphi[6 * 48];
    float b_p[6];
    float W_clin[4 * 18];
    float W_cres[4 * 18];
    float W_cphi[4 * 48];
    float b_c[4];
};

// -----------------------------------------------------------------------------
// Device Math Helpers
// -----------------------------------------------------------------------------
inline float mtl_silu(float x) {
    return x / (1.0f + exp2(-x * kLog2E));
}

inline half mtl_silu_h(half x) {
    return x / (half(1.0h) + exp2(-x * half(1.442695h)));
}

inline float3 mtl_s2_llg(float3 s, float3 B, float c_om, float gam) {
    const float inv_u2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = dot(B, B);
    const float alpha = c_om * rsqrt(fma(c_om * c_om * inv_u2, b2, 1.0f));
    const float3 r = alpha * B;
    const float d = 2.0f / (1.0f + dot(r, r));
    const float3 a = cross(r, s);
    const float3 b = cross(r, a);
    const float3 sr = fma(float3(d), a + b, s);

    const float sig = 0.5f * gam * rsqrt(1.0f + b2);
    const float3 p = sig * B;
    const float p2 = dot(p, p);
    const float p0 = fma(0.25f, p2, 1.0f);
    const float ps = dot(p, sr);
    const float c1 = fma(p0, p0, -p2);
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / (fma(p0, p0, p2) + 2.0f * p0 * ps);
    return fma(float3(c1), sr, c2 * p) * inv_den;
}

inline uint32_t mtl_roll_reach(uint32_t occ, uint32_t bar, uint32_t opp_made,
                               int d1, int d2, bool down, thread uint32_t& dbl_reach) {
    const uint32_t kBM = 0x01FFFFFEu;
    const uint32_t open = kBM & ~opp_made;
    dbl_reach = 0u;
    if (bar >= 2u) {
        uint32_t e1 = (1u << (down ? (25 - d1) : d1)) & open;
        uint32_t e2 = (1u << (down ? (25 - d2) : d2)) & open;
        uint32_t r = e1 | e2;
        if (d1 == d2 && e1) {
            uint32_t s2 = (down ? ((occ | e1) >> d1) : ((occ | e1) << d1)) & open;
            uint32_t s3 = (down ? (s2 >> d1) : (s2 << d1)) & open;
            r |= s2 | s3;
        }
        return r;
    } else if (bar == 1u) {
        uint32_t e1 = (1u << (down ? (25 - d1) : d1)) & open;
        uint32_t e2 = (1u << (down ? (25 - d2) : d2)) & open;
        if (d1 == d2) {
            if (!e1) return 0u;
            uint32_t s2 = (down ? ((occ | e1) >> d1) : ((occ | e1) << d1)) & open;
            uint32_t s3 = (down ? (s2 >> d1) : (s2 << d1)) & open;
            uint32_t s4 = (down ? (s3 >> d1) : (s3 << d1)) & open;
            return e1 | s2 | s3 | s4;
        }
        uint32_t r = 0u;
        if (e1) r |= e1 | ((down ? ((occ | e1) >> d2) : ((occ | e1) << d2)) & open);
        if (e2) r |= e2 | ((down ? ((occ | e2) >> d1) : ((occ | e2) << d1)) & open);
        return r;
    } else {
        if (d1 == d2) {
            uint32_t s1 = (down ? (occ >> d1) : (occ << d1)) & open;
            uint32_t s2 = (down ? (s1 >> d1) : (s1 << d1)) & open;
            uint32_t s3 = (down ? (s2 >> d1) : (s2 << d1)) & open;
            uint32_t s4 = (down ? (s3 >> d1) : (s3 << d1)) & open;
            dbl_reach = s1;
            return s1 | s2 | s3 | s4;
        }
        uint32_t s1  = (down ? (occ >> d1) : (occ << d1)) & open;
        uint32_t s2  = (down ? (occ >> d2) : (occ << d2)) & open;
        uint32_t s12 = ((down ? (s1 >> d2) : (s1 << d2)) & open)
                     | ((down ? (s2 >> d1) : (s2 << d1)) & open);
        dbl_reach = s1 & s2;
        return s1 | s2 | s12;
    }
}

// -----------------------------------------------------------------------------
// Kernel 1: Layer-0 SWAR Backgammon Hopf PDE + S^2 Embedding
// Launch: grid = ((B + 3) / 4), TG = 128 (4 simdgroups = 4 boards/TG; 7.6 KB TG!)
// -----------------------------------------------------------------------------
kernel void k_cirno_l0_embed_mtl(
    device const MtlBoardPack* boards    [[buffer(0)]],
    device const MtlWeights*   W         [[buffer(1)]],
    device const MtlGeoTables* geo       [[buffer(2)]],
    constant int&              B         [[buffer(3)]],
    device half4*              S0_out    [[buffer(4)]], // [B, H, 26]
    device half4*              Scur_out  [[buffer(5)]], // [B, H, 26]
    device uint64_t*           gmask_out [[buffer(6)]], // [B, 26]
    device float*              phi_out   [[buffer(7)]], // [B, 32]
    device uint8_t*            omask_out [[buffer(8)]], // [B, 8]
    device uint32_t*           blot_out  [[buffer(9)]], // [B]
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b_idx = int(tgid) * 4 + int(sg_id);
    if (b_idx >= B) return;

    // 128 + 7,488 = 7,616 B (<= 16 KB -> 2 TGs/core!)
    threadgroup int8_t s_b[4][32];
    threadgroup float  s_df[4][26][18];

    if (lane < 26u) s_b[sg_id][lane] = boards[b_idx].b[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int val = (lane < 26u) ? int(s_b[sg_id][lane]) : 0;
    const bool is_pt = (lane >= 1u && lane <= 24u);
    const int mc = (lane == 25u) ? val : ((is_pt && val > 0) ? val : 0);
    const int oc = (lane == 0u)  ? val : ((is_pt && val < 0) ? -val : 0);

    const uint32_t my_occ  = uint32_t(uint64_t(simd_ballot(is_pt && mc >= 1)));
    const uint32_t my_made = uint32_t(uint64_t(simd_ballot(is_pt && mc >= 2)));
    const uint32_t my_blot = uint32_t(uint64_t(simd_ballot(is_pt && mc == 1)));
    const uint32_t op_occ  = uint32_t(uint64_t(simd_ballot(is_pt && oc >= 1)));
    const uint32_t op_made = uint32_t(uint64_t(simd_ballot(is_pt && oc >= 2)));
    const uint32_t op_blot = uint32_t(uint64_t(simd_ballot(is_pt && oc == 1)));

    const int my_bar = int(s_b[sg_id][25]);
    const int op_bar = int(s_b[sg_id][0]);
    const int my_max_pt = (my_bar > 0) ? 25 : (my_occ ? int(31u - clz(my_occ)) : 0);
    const int op_min_pt = (op_bar > 0) ? 0  : (op_occ ? int(ctz(op_occ)) : 25);

    uint32_t op_reach = 0u, op_dbl = 0u, my_reach = 0u, my_dbl = 0u;
    int rw = 0;
    int op_any_hit_l = 0, my_any_hit_l = 0, my_esc_l = 0, op_esc_l = 0;
    if (lane < 21u) {
        const int d1 = int(geo->dice_d1[lane]), d2 = int(geo->dice_d2[lane]);
        rw = int(geo->dice_w[lane]);
        op_reach = mtl_roll_reach(op_occ, uint32_t(op_bar), my_made, d1, d2, false, op_dbl);
        my_reach = mtl_roll_reach(my_occ, uint32_t(my_bar), op_made, d1, d2, true,  my_dbl);
        if (op_reach & my_blot) op_any_hit_l = rw;
        if (my_reach & op_blot) my_any_hit_l = rw;

        if (my_max_pt <= 12) my_esc_l = rw;
        else {
            const int p1 = my_max_pt - d1, p2 = my_max_pt - d2, p12 = my_max_pt - d1 - d2;
            const bool c1  = (p1 >= 1)  && ((op_made & (1u << p1)) == 0u);
            const bool c2  = (p2 >= 1)  && ((op_made & (1u << p2)) == 0u);
            const bool c12 = (p12 >= 1) && ((op_made & (1u << p12)) == 0u);
            if ((p1 <= 18 && c1) || (p2 <= 18 && c2) || (p12 <= 18 && c12 && (c1 || c2))) my_esc_l = rw;
        }
        if (op_min_pt >= 13) op_esc_l = rw;
        else {
            const int p1 = op_min_pt + d1, p2 = op_min_pt + d2, p12 = op_min_pt + d1 + d2;
            const bool c1  = (p1 <= 24)  && ((my_made & (1u << p1)) == 0u);
            const bool c2  = (p2 <= 24)  && ((my_made & (1u << p2)) == 0u);
            const bool c12 = (p12 <= 24) && ((my_made & (1u << p12)) == 0u);
            if ((p1 >= 7 && c1) || (p2 >= 7 && c2) || (p12 >= 7 && c12 && (c1 || c2))) op_esc_l = rw;
        }
    }

    int oh_pt = 0, mh_pt = 0, mc_pt = 0, oc_pt = 0;
    const uint32_t bit = is_pt ? (1u << lane) : 0u;
    for (uint r = 0u; r < 21u; ++r) {
        const uint32_t or_r = simd_shuffle(op_reach, r);
        const uint32_t od_r = simd_shuffle(op_dbl,   r);
        const uint32_t mr_r = simd_shuffle(my_reach, r);
        const uint32_t md_r = simd_shuffle(my_dbl,   r);
        const int      w_r  = simd_shuffle(rw,       r);
        if ((or_r & my_blot) & bit) oh_pt += w_r;
        if ((mr_r & op_blot) & bit) mh_pt += w_r;
        if ((mr_r | md_r) & bit)    mc_pt += w_r;
        if ((or_r | od_r) & bit)    oc_pt += w_r;
    }

    const int my_on = simd_sum(mc);
    const int op_on = simd_sum(oc);
    const int my_off = 15 - my_on;
    const int op_off = 15 - op_on;
    const int my_pips = simd_sum(mc * int(lane));
    const int op_pips = simd_sum(oc * (25 - int(lane)));
    const int op_any_hit = simd_sum(op_any_hit_l);
    const int my_any_hit = simd_sum(my_any_hit_l);
    const int my_esc36   = simd_sum(my_esc_l);
    const int op_esc36   = simd_sum(op_esc_l);
    const int my_bc_pips = simd_sum((mc > 0 && int(lane) > op_min_pt) ? mc * (int(lane) - op_min_pt) : 0);
    const int op_bc_pips = simd_sum((oc > 0 && int(lane) < my_max_pt) ? oc * (my_max_pt - int(lane)) : 0);
    const int my_anc     = simd_sum((lane >= 19u && lane <= 24u && mc >= 2) ? 1 : 0);
    const int op_anc     = simd_sum((lane >= 1u  && lane <= 6u  && oc >= 2) ? 1 : 0);
    const int my_tim     = simd_sum((lane >= 7u  && lane <= 18u) ? mc * (int(lane) - 6) : 0);
    const int op_tim     = simd_sum((lane >= 7u  && lane <= 18u) ? oc * (19 - int(lane)) : 0);
    const int my_wst     = simd_sum((lane >= 1u  && lane <= 3u  && mc > 2) ? (mc - 2) * (4 - int(lane)) : 0);
    const int op_wst     = simd_sum((lane >= 22u && lane <= 24u && oc > 2) ? (oc - 2) * (int(lane) - 21) : 0);

    int my_plen = 0, op_plen = 0;
    if (is_pt && (my_made & bit)) {
        int lo = int(lane), hi = int(lane);
        while (lo > 1  && (my_made & (1u << (lo - 1)))) --lo;
        while (hi < 24 && (my_made & (1u << (hi + 1)))) ++hi;
        my_plen = hi - lo + 1;
    }
    if (is_pt && (op_made & bit)) {
        int lo = int(lane), hi = int(lane);
        while (lo > 1  && (op_made & (1u << (lo - 1)))) --lo;
        while (hi < 24 && (op_made & (1u << (hi + 1)))) ++hi;
        op_plen = hi - lo + 1;
    }
    const int my_max_p = simd_max(my_plen);
    const int op_max_p = simd_max(op_plen);
    const int op_p_front = simd_max((is_pt && op_plen >= 3) ? int(lane) : 0);
    const int my_p_front = simd_min((is_pt && my_plen >= 3) ? int(lane) : 25);
    const int my_out_h   = simd_sum((lane >= 7u && lane <= 25u) ? mc : 0);
    const int op_out_h   = simd_sum((lane <= 18u) ? oc : 0);
    const int my_xov     = simd_sum((lane == 25u) ? (mc * 4) : (is_pt ? mc * ((int(lane) - 1) / 6) : 0));
    const int op_xov     = simd_sum((lane == 0u)  ? (oc * 4) : (is_pt ? oc * ((24 - int(lane)) / 6) : 0));
    const int my_gaps    = simd_sum((lane >= 1u && lane <= 6u  && mc == 0 && int(lane) < my_max_pt) ? 1 : 0);
    const int op_gaps    = simd_sum((lane >= 19u && lane <= 24u && oc == 0 && int(lane) > op_min_pt) ? 1 : 0);
    const int my_trapped = (op_p_front > 0)  ? simd_sum((lane <= 25u && int(lane) > op_p_front) ? mc : 0) : 0;
    const int op_trapped = (my_p_front < 25) ? simd_sum((lane <= 24u && int(lane) < my_p_front) ? oc : 0) : 0;
    const int my_in_oh_c = simd_sum((lane >= 19u && lane <= 25u) ? mc : 0);
    const int op_in_mh_c = simd_sum((lane <= 6u) ? oc : 0);
    const int my_bl_cnt  = int(popcount(my_blot));
    const int op_bl_cnt  = int(popcount(op_blot));
    const int my_hc = int(popcount(my_made & 0x7Eu));
    const int op_hc = int(popcount(op_made & 0x01F80000u));

    if (lane < 26u) {
        threadgroup float* f = s_df[sg_id][lane];
        f[0] = (mc >= 1) ? 1.0f : 0.0f;
        f[1] = (mc >= 2) ? 1.0f : 0.0f;
        f[2] = (mc >= 3) ? 1.0f : 0.0f;
        f[3] = (mc >= 4) ? min(1.0f, float(mc - 3) * 0.25f) : 0.0f;
        f[4] = (oc >= 1) ? 1.0f : 0.0f;
        f[5] = (oc >= 2) ? 1.0f : 0.0f;
        f[6] = (oc >= 3) ? 1.0f : 0.0f;
        f[7] = (oc >= 4) ? min(1.0f, float(oc - 3) * 0.25f) : 0.0f;
        if (is_pt) {
            const int li = int(lane);
            f[8]  = float(oh_pt) * (1.0f / 36.0f);
            f[9]  = float(mh_pt) * (1.0f / 36.0f);
            f[10] = float(mc_pt) * (1.0f / 36.0f);
            f[11] = float(oc_pt) * (1.0f / 36.0f);
            f[12] = min(1.0f, float(my_plen) * (1.0f / 6.0f));
            f[13] = min(1.0f, float(op_plen) * (1.0f / 6.0f));
            const uint32_t ma = (li > 1)  ? (((1u << min(6, li - 1)) - 1u) << max(1, li - 6)) : 0u;
            const uint32_t oa = (li < 24) ? (((1u << min(6, 24 - li)) - 1u) << (li + 1)) : 0u;
            f[14] = float(popcount(op_made & ma)) * (1.0f / 6.0f);
            f[15] = float(popcount(my_made & oa)) * (1.0f / 6.0f);
            f[16] = (mc > 0 && li > op_min_pt) ? 1.0f : ((oc > 0 && li < my_max_pt) ? -1.0f : 0.0f);
            f[17] = clamp(float(mc * li - oc * (25 - li)) * 0.01f, -1.0f, 1.0f);
        } else if (lane == 25u) {
            f[8]=f[9]=f[10]=f[11]=f[12]=f[13]=f[15]=0.0f;
            f[14] = float(op_hc) * (1.0f / 6.0f);
            f[16] = (mc > 0) ? 1.0f : 0.0f;
            f[17] = clamp(float(mc * 25) * 0.01f, -1.0f, 1.0f);
        } else {
            f[8]=f[9]=f[10]=f[11]=f[12]=f[13]=f[14]=0.0f;
            f[15] = float(my_hc) * (1.0f / 6.0f);
            f[16] = (oc > 0) ? -1.0f : 0.0f;
            f[17] = clamp(float(-oc * 25) * 0.01f, -1.0f, 1.0f);
        }

        uint64_t gm = 0ULL;
        if (mc > 0 || oc > 0) {
            const int li = int(lane);
            const int j_lo = max(1, li - 12);
            const int j_hi = min(24, li + 12);
            for (int j = j_lo; j <= j_hi; ++j) {
                if (j == li) continue;
                int code = 0;
                if (mc > 0 && j < li) {
                    const int dist = li - j;
                    const bool jb = (op_made & (1u << j)) != 0u;
                    if (dist <= 6) code = jb ? 3 : 1;
                    else if (jb) code = 3;
                    else {
                        bool po = false;
                        for (int d1 = max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = li - d1;
                            if (mid >= 1 && !(op_made & (1u << mid))) { po = true; break; }
                        }
                        code = po ? 2 : 3;
                    }
                } else if (oc > 0 && j > li) {
                    const int dist = j - li;
                    const bool jb = (my_made & (1u << j)) != 0u;
                    if (dist <= 6) code = jb ? 3 : 1;
                    else if (jb) code = 3;
                    else {
                        bool po = false;
                        for (int d1 = max(1, dist - 6); d1 <= 6; ++d1) {
                            const int mid = li + d1;
                            if (mid <= 24 && !(my_made & (1u << mid))) { po = true; break; }
                        }
                        code = po ? 2 : 3;
                    }
                }
                if (code) gm |= (uint64_t(code) << (2 * j));
            }
        }
        gmask_out[b_idx * kN + int(lane)] = gm;
    }

    const bool race  = (my_max_pt < op_min_pt);
    const bool bear  = (my_max_pt <= 6 && op_min_pt >= 19);
    const bool my_cr = (my_bar == 0 && s_b[sg_id][6] <= 0 &&
                        ((my_occ & 0x0007FF80u) == 0u) && ((my_occ & 0x01F80000u) != 0u));
    const bool op_cr = (op_bar == 0 && s_b[sg_id][19] >= 0 &&
                        ((op_occ & 0x0007FF80u) == 0u) && ((op_occ & 0x0000007Eu) != 0u));
    const bool crash = (!race) && (my_cr || op_cr);
    const bool op_in_mh = (op_bar > 0) || ((op_occ & 0x7Eu) != 0u);
    const bool my_in_oh = (my_bar > 0) || ((my_occ & 0x01F80000u) != 0u);

    int my_kp = 0, op_kp = 0;
    if (s_b[sg_id][1] > 1) my_kp += (int(s_b[sg_id][1]) - 1) * 2;
    if (s_b[sg_id][2] > 1) my_kp += (int(s_b[sg_id][2]) - 1);
    if (s_b[sg_id][3] > 3) my_kp += (int(s_b[sg_id][3]) - 3);
    if (s_b[sg_id][4] <= 0) ++my_kp;
    if (s_b[sg_id][5] <= 0) ++my_kp;
    if (s_b[sg_id][6] <= 0) ++my_kp;
    if (-int(s_b[sg_id][24]) > 1) op_kp += (-int(s_b[sg_id][24]) - 1) * 2;
    if (-int(s_b[sg_id][23]) > 1) op_kp += (-int(s_b[sg_id][23]) - 1);
    if (-int(s_b[sg_id][22]) > 3) op_kp += (-int(s_b[sg_id][22]) - 3);
    if (s_b[sg_id][21] >= 0) ++op_kp;
    if (s_b[sg_id][20] >= 0) ++op_kp;
    if (s_b[sg_id][19] >= 0) ++op_kp;
    const float keith_diff = float(op_pips + op_kp) - float(my_pips + my_kp);

    float ph = 0.0f;
    switch (lane) {
        case 0u:  ph = 1.0f; break;
        case 1u:  ph = race ? 1.0f : 0.0f; break;
        case 2u:  ph = bear ? 1.0f : 0.0f; break;
        case 3u:  ph = crash ? 1.0f : 0.0f; break;
        case 4u:  ph = min(1.0f, float(my_pips) * 0.005f); break;
        case 5u:  ph = min(1.0f, float(op_pips) * 0.005f); break;
        case 6u:  ph = clamp(float(op_pips - my_pips) * (1.0f / 60.0f), -1.0f, 1.0f); break;
        case 7u:  ph = float(my_off) * (1.0f / 15.0f); break;
        case 8u:  ph = float(op_off) * (1.0f / 15.0f); break;
        case 9u:  ph = (my_off == 0) ? 1.0f : 0.0f; break;
        case 10u: ph = (op_off == 0) ? 1.0f : 0.0f; break;
        case 11u: ph = (my_off == 0 && my_in_oh) ? 1.0f : 0.0f; break;
        case 12u: ph = (op_off == 0 && op_in_mh) ? 1.0f : 0.0f; break;
        case 13u: ph = min(1.0f, float(my_bar) * 0.25f); break;
        case 14u: ph = min(1.0f, float(op_bar) * 0.25f); break;
        case 15u: ph = float(my_hc) * (1.0f / 6.0f); break;
        case 16u: ph = float(op_hc) * (1.0f / 6.0f); break;
        case 17u: ph = min(1.0f, float(my_max_p) * (1.0f / 6.0f)); break;
        case 18u: ph = min(1.0f, float(op_max_p) * (1.0f / 6.0f)); break;
        case 19u: ph = float(op_any_hit) * (1.0f / 36.0f); break;
        case 20u: ph = float(my_any_hit) * (1.0f / 36.0f); break;
        case 21u: ph = clamp(float(op_bc_pips - my_bc_pips) * 0.01f, -1.0f, 1.0f); break;
        case 22u: ph = min(1.0f, float(my_anc) * (1.0f / 3.0f)); break;
        case 23u: ph = min(1.0f, float(op_anc) * (1.0f / 3.0f)); break;
        case 24u: ph = clamp(keith_diff * (1.0f / 60.0f), -1.0f, 1.0f); break;
        case 25u: ph = (my_bar > 0) ? float(op_hc * op_hc) * (1.0f / 36.0f) : 0.0f; break;
        case 26u: ph = (op_bar > 0) ? float(my_hc * my_hc) * (1.0f / 36.0f) : 0.0f; break;
        case 27u: ph = race ? 1.0f : float(my_esc36) * (1.0f / 36.0f); break;
        case 28u: ph = race ? 1.0f : float(op_esc36) * (1.0f / 36.0f); break;
        case 29u: ph = min(1.0f, float(my_tim) * (1.0f / 120.0f)); break;
        case 30u: ph = min(1.0f, float(op_tim) * (1.0f / 120.0f)); break;
        case 31u: ph = clamp(float(my_wst - op_wst) * (1.0f / 30.0f), -1.0f, 1.0f); break;
    }
    phi_out[b_idx * kPhaseDim + int(lane)] = ph;
    if (lane < 16u) {
        const float keith_my = float(my_pips + my_kp);
        const float keith_op = float(op_pips + op_kp);
        float ph2 = 0.0f;
        switch (lane) {
            case 0u:  ph2 = clamp(float(op_pips - my_pips) * rsqrt(float(my_pips + op_pips) + 4.0f) * 0.2f, -1.0f, 1.0f); break;
            case 1u:  ph2 = clamp((keith_op - keith_my) * rsqrt(keith_my + keith_op + 4.0f) * 0.2f, -1.0f, 1.0f); break;
            case 2u:  ph2 = ((my_on & 1) != 0) ? 1.0f : -1.0f; break;
            case 3u:  ph2 = ((op_on & 1) != 0) ? 1.0f : -1.0f; break;
            case 4u:  ph2 = float(my_out_h) * (1.0f / 15.0f); break;
            case 5u:  ph2 = float(op_out_h) * (1.0f / 15.0f); break;
            case 6u:  ph2 = min(1.0f, float(my_xov) * (1.0f / 30.0f)); break;
            case 7u:  ph2 = min(1.0f, float(op_xov) * (1.0f / 30.0f)); break;
            case 8u:  ph2 = float(my_gaps) * (1.0f / 6.0f); break;
            case 9u:  ph2 = float(op_gaps) * (1.0f / 6.0f); break;
            case 10u: ph2 = min(1.0f, float(my_trapped) * 0.2f); break;
            case 11u: ph2 = min(1.0f, float(op_trapped) * 0.2f); break;
            case 12u: ph2 = min(1.0f, float(my_in_oh_c) * 0.2f); break;
            case 13u: ph2 = min(1.0f, float(op_in_mh_c) * 0.2f); break;
            case 14u: ph2 = min(1.0f, float(my_bl_cnt) * 0.2f); break;
            case 15u: ph2 = min(1.0f, float(op_bl_cnt) * 0.2f); break;
        }
        phi_out[b_idx * kPhaseDim + 32 + int(lane)] = ph2;
    }
    if (lane == 0u) {
        omask_out[b_idx * 8 + 0] = (op_off == 0 && op_in_mh) ? 1 : 0;
        omask_out[b_idx * 8 + 1] = (op_off == 0) ? 1 : 0;
        omask_out[b_idx * 8 + 2] = 1;
        omask_out[b_idx * 8 + 3] = 1;
        omask_out[b_idx * 8 + 4] = (my_off == 0) ? 1 : 0;
        omask_out[b_idx * 8 + 5] = (my_off == 0 && my_in_oh) ? 1 : 0;
        blot_out[b_idx] = (my_blot | op_blot);
    }

    if (lane < 26u) {
        threadgroup float* fi = s_df[sg_id][lane];
        device const half4* pe4 = (device const half4*)(W->pos_emb + int(lane) * kD);
        half4 e4[18];
        for (int v = 0; v < 18; ++v) e4[v] = pe4[v];
        for (int k = 0; k < kHopf; ++k) {
            const float fv = fi[k];
            if (fv != 0.0f) {
                const half4 fvh = half4(half(fv));
                device const half4* hw4 = (device const half4*)(W->hopf_w + k * kD);
                for (int v = 0; v < 18; ++v) e4[v] = fma(fvh, hw4[v], e4[v]);
            }
        }
        // Unpack 18 half4 (= 72 dims = 24 heads x 3) and project each head to S^2
        thread const half* ep = (thread const half*)e4;
        for (int h = 0; h < kH; ++h) {
            float3 e = float3(float(ep[3*h + 0]), float(ep[3*h + 1]), float(ep[3*h + 2]));
            e *= rsqrt(dot(e, e) + 1e-12f);
            const half4 pk = half4(half(e.x), half(e.y), half(e.z), half(0.0h));
            const uint idx = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN) + lane;
            S0_out[idx] = pk;
            Scur_out[idx] = pk;
        }
    }
}

inline half mtl_wg_pick(uint code, half wg0, half wg1, half wg2, half wg3) {
    return select(select(wg0, wg1, code == 1u), select(wg2, wg3, code == 3u), code >= 2u);
}

inline half4 mtl_attn_score4(half3 qh, threadgroup const half4* sj_row, uint j0, half4 e4, uint gm_byte,
                             half wg0, half wg1, half wg2, half wg3) {
    const half4 a = sj_row[j0 + 0u];
    const half4 b = sj_row[j0 + 1u];
    const half4 c = sj_row[j0 + 2u];
    const half4 d = sj_row[j0 + 3u];
    return half4(
        fma(qh.x, a.x, fma(qh.y, a.y, fma(qh.z, a.z, e4.x))) + mtl_wg_pick(gm_byte & 3u, wg0, wg1, wg2, wg3),
        fma(qh.x, b.x, fma(qh.y, b.y, fma(qh.z, b.z, e4.y))) + mtl_wg_pick((gm_byte >> 2u) & 3u, wg0, wg1, wg2, wg3),
        fma(qh.x, c.x, fma(qh.y, c.y, fma(qh.z, c.z, e4.z))) + mtl_wg_pick((gm_byte >> 4u) & 3u, wg0, wg1, wg2, wg3),
        fma(qh.x, d.x, fma(qh.y, d.y, fma(qh.z, d.z, e4.w))) + mtl_wg_pick((gm_byte >> 6u) & 3u, wg0, wg1, wg2, wg3));
}

inline void mtl_attn_accum4(threadgroup const half4* sj_row, uint j0, half4 zv, half mx,
                            thread half& sm_h, thread half3& u_h) {
    const half4 w = exp2(zv - half4(mx));
    sm_h += (w.x + w.y) + (w.z + w.w);
    u_h = fma(half3(w.x), sj_row[j0 + 0u].xyz, u_h);
    u_h = fma(half3(w.y), sj_row[j0 + 1u].xyz, u_h);
    u_h = fma(half3(w.z), sj_row[j0 + 2u].xyz, u_h);
    u_h = fma(half3(w.w), sj_row[j0 + 3u].xyz, u_h);
}

// -----------------------------------------------------------------------------
// Kernel 1b: Precompute ax_s0 = S0 @ pin_s0^T ONCE for BOTH stages (saves 50% React L1!)
// Launch: grid = B, TG = 128 (4 simdgroups, 4.5 KiB TG memory!)
// -----------------------------------------------------------------------------
kernel void k_cirno_axs0_mtl(
    device const half4*      S0      [[buffer(0)]],
    device const MtlWeights* W       [[buffer(1)]],
    constant int&            B       [[buffer(2)]],
    device half*             axs0_out [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    const int b_idx = int(tgid);
    if (b_idx >= B) return;

    threadgroup half s_S0[32][72];
    for (uint idx = tid; idx < 6u * 72u; idx += 128u) {
        s_S0[26u + (idx / 72u)][idx % 72u] = half(0.0h);
    }
    for (uint idx = tid; idx < 24u * 26u; idx += 128u) {
        const uint h = idx / 26u;
        const uint n = idx % 26u;
        const half4 p0 = S0[(uint(b_idx) * 24u + h) * 26u + n];
        s_S0[n][3u*h + 0u] = p0.x; s_S0[n][3u*h + 1u] = p0.y; s_S0[n][3u*h + 2u] = p0.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m0 = sg_id * 8u;
    device half* dst = axs0_out + uint(b_idx) * (32u * 16u);
    for (uint nt = 0u; nt < 2u; ++nt) {
        simdgroup_half8x8 acc(half(0.0h));
        for (uint kb = 0u; kb < 72u; kb += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &s_S0[m0][kb], 72);
            simdgroup_load(mb, W->st.pin_s0 + (nt * 8u) * 72u + kb, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        simdgroup_store(acc, dst + m0 * 16u + nt * 8u, 16);
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: B_TILE=4 Register-Reused FP16 26-Node S^2 Flash Attention
// Launch: grid = ((B + 3) / 4, 3), TG = 256 (8 simdgroups = 8 heads/TG; 1.75 KiB TG!)
// Loads Efull_log2[h][lane] + M + V + wg ONCE into registers across 4 boards (-75% BW!)
// -----------------------------------------------------------------------------
kernel void k_cirno_attn_mtl(
    device const half4*       Scur   [[buffer(0)]],
    device const uint64_t*    gmask  [[buffer(1)]],
    device const MtlWeights*  W      [[buffer(2)]],
    constant int&             stage  [[buffer(3)]],
    constant int&             B      [[buffer(4)]],
    device half4*             Smid   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b0 = int(tgid.x) * 4;
    if (b0 >= B) return;
    const int h = int(tgid.y) * 8 + int(sg_id);
    if (h >= kH) return;

    device const MtlStageWeights& st = W->st;
    (void)stage;
    threadgroup half4 s_sj[8][28]; // 1,792 B TG memory (zero register spill!)
    if (lane >= 26u && lane < 28u) s_sj[sg_id][lane] = half4(half(0.0h));

    // Preload all per-head / per-node weights ONCE into registers across 4 boards!
    const float m0 = st.Mqk_log2[h][0], m1 = st.Mqk_log2[h][1], m2 = st.Mqk_log2[h][2];
    const float m3 = st.Mqk_log2[h][3], m4_w = st.Mqk_log2[h][4], m5 = st.Mqk_log2[h][5];
    const float m6 = st.Mqk_log2[h][6], m7 = st.Mqk_log2[h][7], m8 = st.Mqk_log2[h][8];
    const float v0 = st.Vmat[h][0], v1 = st.Vmat[h][1], v2 = st.Vmat[h][2];
    const float v3 = st.Vmat[h][3], v4 = st.Vmat[h][4], v5 = st.Vmat[h][5];
    const float v6 = st.Vmat[h][6], v7 = st.Vmat[h][7], v8 = st.Vmat[h][8];
    const half wg0 = half(st.wg_log2[h][0]), wg1 = half(st.wg_log2[h][1]);
    const half wg2 = half(st.wg_log2[h][2]), wg3 = half(st.wg_log2[h][3]);
    const float com_a = st.com_a[h], gam_a = st.gam_a[h];

    half4 e0 = half4(0.0h), e1 = half4(0.0h), e2 = half4(0.0h), e3 = half4(0.0h);
    half4 e4 = half4(0.0h), e5 = half4(0.0h), e6 = half4(0.0h);
    if (lane < 26u) {
        device const half4* Ei4 = (device const half4*)(st.Efull_log2[h] + int(lane) * 32);
        e0 = Ei4[0]; e1 = Ei4[1]; e2 = Ei4[2]; e3 = Ei4[3];
        e4 = Ei4[4]; e5 = Ei4[5]; e6 = Ei4[6];
    }
    threadgroup const half4* sj_row = s_sj[sg_id];
    const int n_b = min(4, B - b0);

    for (int bi = 0; bi < n_b; ++bi) {
        const int b_idx = b0 + bi;
        const uint base = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN);
        half4 pk = half4(half(0.0h));
        uint64_t gm = 0ULL;
        if (lane < 26u) {
            pk = Scur[base + lane];
            gm = gmask[b_idx * kN + int(lane)];
            s_sj[sg_id][lane] = pk;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 26u) {
            const float3 si = float3(float(pk.x), float(pk.y), float(pk.z));
            const half3 qh = half3(
                half(fma(m0, si.x, fma(m1, si.y, m2 * si.z))),
                half(fma(m3, si.x, fma(m4_w, si.y, m5 * si.z))),
                half(fma(m6, si.x, fma(m7, si.y, m8 * si.z))));

            const half4 z0 = mtl_attn_score4(qh, sj_row,  0u, e0, uint(gm >>  0u), wg0, wg1, wg2, wg3);
            const half4 z1 = mtl_attn_score4(qh, sj_row,  4u, e1, uint(gm >>  8u), wg0, wg1, wg2, wg3);
            const half4 z2 = mtl_attn_score4(qh, sj_row,  8u, e2, uint(gm >> 16u), wg0, wg1, wg2, wg3);
            const half4 z3 = mtl_attn_score4(qh, sj_row, 12u, e3, uint(gm >> 24u), wg0, wg1, wg2, wg3);
            const half4 z4 = mtl_attn_score4(qh, sj_row, 16u, e4, uint(gm >> 32u), wg0, wg1, wg2, wg3);
            const half4 z5 = mtl_attn_score4(qh, sj_row, 20u, e5, uint(gm >> 40u), wg0, wg1, wg2, wg3);
            const half4 s24 = sj_row[24u];
            const half4 s25 = sj_row[25u];
            const half  z24 = fma(qh.x, s24.x, fma(qh.y, s24.y, fma(qh.z, s24.z, e6.x))) + mtl_wg_pick(uint(gm >> 48u) & 3u, wg0, wg1, wg2, wg3);
            const half  z25 = fma(qh.x, s25.x, fma(qh.y, s25.y, fma(qh.z, s25.z, e6.y))) + mtl_wg_pick(uint(gm >> 50u) & 3u, wg0, wg1, wg2, wg3);

            half4 m4 = max(max(max(z0, z1), max(z2, z3)), max(z4, z5));
            const half mx = max(max(max(m4.x, m4.y), max(m4.z, m4.w)), max(z24, z25));

            half sm_h = half(0.0h);
            half3 u_h = half3(half(0.0h));
            mtl_attn_accum4(sj_row,  0u, z0, mx, sm_h, u_h);
            mtl_attn_accum4(sj_row,  4u, z1, mx, sm_h, u_h);
            mtl_attn_accum4(sj_row,  8u, z2, mx, sm_h, u_h);
            mtl_attn_accum4(sj_row, 12u, z3, mx, sm_h, u_h);
            mtl_attn_accum4(sj_row, 16u, z4, mx, sm_h, u_h);
            mtl_attn_accum4(sj_row, 20u, z5, mx, sm_h, u_h);
            const half w24 = exp2(z24 - mx);
            const half w25 = exp2(z25 - mx);
            sm_h += w24 + w25;
            u_h = fma(half3(w24), s24.xyz, fma(half3(w25), s25.xyz, u_h));

            const float inv_sm = 1.0f / max(1e-20f, float(sm_h));
            const float3 u = float3(float(u_h.x), float(u_h.y), float(u_h.z)) * inv_sm;
            const float3 Bv = float3(
                fma(v0, u.x, fma(v1, u.y, v2 * u.z)),
                fma(v3, u.x, fma(v4, u.y, v5 * u.z)),
                fma(v6, u.x, fma(v7, u.y, v8 * u.z)));
            const float3 so = mtl_s2_llg(si, Bv, com_a, gam_a);
            Smid[base + lane] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Precomputed-ax_s0 simdgroup_half8x8 Reaction MLP + Mix LLG
// Launch: grid = B, TG = 128 (4 simdgroups, 9.50 KiB TG memory -> max occupancy!)
// -----------------------------------------------------------------------------
union ReactWorkMtl {
    half  hid[32][48];  // 3,072 B
    half  bm[32][24];   // 1,536 B (FP16 3-group chunked epilogue)
};

kernel void k_cirno_react_llg_mtl(
    device const half4*      Smid    [[buffer(0)]],
    device const half*       axs0_in [[buffer(1)]],
    device const MtlWeights* W       [[buffer(2)]],
    constant int&            stage   [[buffer(3)]],
    constant int&            B       [[buffer(4)]],
    device half4*            Scur    [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b_idx = int(tgid);
    if (b_idx >= B) return;
    device const MtlStageWeights& st = W->st;
    (void)stage;
    device const half* axs0_b = axs0_in + uint(b_idx) * (32u * 16u);

    // Total TG memory: 4608 + 1024 + 1024 + 3072 = 9,728 B (9.50 KiB -> max occupancy!)
    threadgroup half s_Sm[32][72];
    threadgroup half s_ax[32][16];
    threadgroup half s_dn[32][16];
    threadgroup ReactWorkMtl work;

    // 1. Cooperative transpose head-major half4 [24, 26] -> square-major half [32, 72]
    for (uint idx = tid; idx < 6u * 72u; idx += 128u) {
        s_Sm[26u + (idx / 72u)][idx % 72u] = half(0.0h);
    }
    for (uint idx = tid; idx < 24u * 26u; idx += 128u) {
        const uint h = idx / 26u;
        const uint n = idx % 26u;
        const half4 pm = Smid[(uint(b_idx) * 24u + h) * 26u + n];
        s_Sm[n][3u*h + 0u] = pm.x; s_Sm[n][3u*h + 1u] = pm.y; s_Sm[n][3u*h + 2u] = pm.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of 4 simdgroups owns DISJOINT rows m0..m0+7 -> ZERO threadgroup_barriers!
    const uint m0 = sg_id * 8u;

    // 2. Layer 1: ax[m0..m0+7, 16] = ax_s0 + Sm @ pin_mid^T
    for (uint nt = 0u; nt < 2u; ++nt) {
        simdgroup_half8x8 acc;
        simdgroup_load(acc, axs0_b + m0 * 16u + nt * 8u, 16);
        for (uint kb = 0u; kb < 72u; kb += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &s_Sm[m0][kb], 72);
            simdgroup_load(mb, st.pin_mid + (nt * 8u) * 72u + kb, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        simdgroup_store(acc, &s_ax[m0][nt * 8u], 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Layer 2: hid[m0..m0+7, 48] = SiLU(ax @ W_up^T + b_up)
    simdgroup_half8x8 ax0, ax1;
    simdgroup_load(ax0, &s_ax[m0][0], 16);
    simdgroup_load(ax1, &s_ax[m0][8], 16);
    for (uint nt = 0u; nt < 6u; ++nt) {
        simdgroup_half8x8 acc(half(0.0h));
        simdgroup_half8x8 wb0, wb1;
        simdgroup_load(wb0, st.W_up + (nt * 8u) * 16u + 0u, 16, ulong2(0, 0), true);
        simdgroup_load(wb1, st.W_up + (nt * 8u) * 16u + 8u, 16, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, ax0, wb0, acc);
        simdgroup_multiply_accumulate(acc, ax1, wb1, acc);
        simdgroup_store(acc, &work.hid[m0][nt * 8u], 48);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 8u * 48u; idx += 32u) {
        const uint r = m0 + (idx / 48u);
        const uint k = idx % 48u;
        work.hid[r][k] = mtl_silu_h(work.hid[r][k] + st.b_up[k]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Layer 3: dn[m0..m0+7, 16] = hid @ W_dn^T + ax + b_dn
    for (uint nt = 0u; nt < 2u; ++nt) {
        simdgroup_half8x8 acc(half(0.0h));
        for (uint kb = 0u; kb < 48u; kb += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &work.hid[m0][kb], 48);
            simdgroup_load(mb, st.W_dn + (nt * 8u) * 48u + kb, 48, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        simdgroup_store(acc, &s_dn[m0][nt * 8u], 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < 8u * 16u; idx += 32u) {
        const uint r = m0 + (idx / 16u);
        const uint k = idx % 16u;
        s_dn[r][k] = s_dn[r][k] + s_ax[r][k] + st.b_dn[k];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Layer 4: 3-Group Chunked Epilogue + Fused Mix LLG (reads Smid directly from s_Sm TG!)
    simdgroup_half8x8 dn0, dn1;
    simdgroup_load(dn0, &s_dn[m0][0], 16);
    simdgroup_load(dn1, &s_dn[m0][8], 16);
    const uint n_rows = (m0 < 26u) ? min(8u, 26u - m0) : 0u;
    for (uint grp = 0u; grp < 3u; ++grp) {
        const uint d_base = grp * 24u;
        for (uint nt = 0u; nt < 3u; ++nt) {
            simdgroup_half8x8 acc(half(0.0h));
            simdgroup_half8x8 qb0, qb1;
            simdgroup_load(qb0, st.Q_out + (d_base + nt * 8u) * 16u + 0u, 16, ulong2(0, 0), true);
            simdgroup_load(qb1, st.Q_out + (d_base + nt * 8u) * 16u + 8u, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, dn0, qb0, acc);
            simdgroup_multiply_accumulate(acc, dn1, qb1, acc);
            simdgroup_store(acc, &work.bm[m0][nt * 8u], 24);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * n_rows; idx += 32u) {
            const uint lh = idx / n_rows;
            const uint n  = m0 + (idx % n_rows);
            const uint h  = grp * 8u + lh;
            const uint g  = (uint(b_idx) * 24u + h) * 26u + n;
            const float3 si = float3(float(s_Sm[n][3u*h + 0u]), float(s_Sm[n][3u*h + 1u]), float(s_Sm[n][3u*h + 2u]));
            const float3 Bv = float3(
                float(work.bm[n][3u*lh + 0u]) + st.b_out[3u*h + 0u],
                float(work.bm[n][3u*lh + 1u]) + st.b_out[3u*h + 1u],
                float(work.bm[n][3u*lh + 2u]) + st.b_out[3u*h + 2u]);
            const float3 so = mtl_s2_llg(si, Bv, st.com_m[h], st.gam_m[h]);
            Scur[g] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float3 mtl_vc_rot(device const MtlWeights* W, int sl, int h, float3 s) {
    device const float* R = (sl < kVcUntied) ? W->Rmat_vc[sl][h] : W->Rmat[sl][h];
    return float3(
        fma(R[0], s.x, fma(R[1], s.y, R[2] * s.z)),
        fma(R[3], s.x, fma(R[4], s.y, R[5] * s.z)),
        fma(R[6], s.x, fma(R[7], s.y, R[8] * s.z)));
}

inline void mtl_vc_store_reg(threadgroup float s_mvc[8][8][3], uint sg_id, uint lane,
                             int r, bool pred, float3 v, float inv_l) {
    const float sx = simd_sum(pred ? v.x : 0.0f) * inv_l;
    const float sy = simd_sum(pred ? v.y : 0.0f) * inv_l;
    const float sz = simd_sum(pred ? v.z : 0.0f) * inv_l;
    if (lane == 0u) { s_mvc[sg_id][r][0] = sx; s_mvc[sg_id][r][1] = sy; s_mvc[sg_id][r][2] = sz; }
}

// -----------------------------------------------------------------------------
// Kernel 4: B_TILE=4 Register-Cached Kadanoff Multigrid V-Cycle (26 -> 8 -> 26)
// Launch: grid = ((B+3)/4, 3), TG = 256 (8 simdgroups = 8 heads/TG; 768 B TG!)
// Pre-folds prolongation weights w_reg[8] & slot rotation matrices ONCE for 4 boards!
// -----------------------------------------------------------------------------
kernel void k_cirno_vcycle_mtl(
    device half4*             Scur   [[buffer(0)]],
    device const uint32_t*    blot_m [[buffer(1)]],
    device const MtlWeights*  W      [[buffer(2)]],
    device const MtlGeoTables* geo   [[buffer(3)]],
    constant int&             B      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b0 = int(tgid.x) * 4;
    if (b0 >= B) return;
    const int h = int(tgid.y) * 8 + int(sg_id);
    if (h >= kH) return;

    // Pre-load per-(h, lane) constant slot rotations & folded prolongation weights ONCE for 4 boards!
    int sl_main = 7;
    if      (lane >=  1u && lane <=  2u) sl_main = 0;
    else if (lane >=  3u && lane <=  4u) sl_main = 1;
    else if (lane >=  5u && lane <=  6u) sl_main = 2;
    else if ((lane >=  7u && lane <=  9u) || (lane >= 16u && lane <= 18u)) sl_main = 3;
    else if (lane >= 10u && lane <= 15u) sl_main = 4;
    else if (lane >= 19u && lane <= 20u) sl_main = 5;
    else if (lane >= 21u && lane <= 24u) sl_main = 6;

    device const float* Rm_p = (sl_main < kVcUntied) ? W->Rmat_vc[sl_main][h] : W->Rmat[sl_main][h];
    float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f, rm4 = 0.0f, rm5 = 0.0f, rm6 = 0.0f, rm7 = 0.0f, rm8 = 0.0f;
    if (lane < 26u) {
        rm0 = Rm_p[0]; rm1 = Rm_p[1]; rm2 = Rm_p[2];
        rm3 = Rm_p[3]; rm4 = Rm_p[4]; rm5 = Rm_p[5];
        rm6 = Rm_p[6]; rm7 = Rm_p[7]; rm8 = Rm_p[8];
    }
    const bool r5_alt = (lane == 16u || lane == 17u || lane == 18u);
    float ra0 = 0.0f, ra1 = 0.0f, ra2 = 0.0f, ra3 = 0.0f, ra4 = 0.0f, ra5 = 0.0f, ra6 = 0.0f, ra7 = 0.0f, ra8 = 0.0f;
    if (r5_alt) {
        const int sl_a = (lane == 18u) ? 5 : 4;
        device const float* Ra_p = W->Rmat[sl_a][h];
        ra0 = Ra_p[0]; ra1 = Ra_p[1]; ra2 = Ra_p[2];
        ra3 = Ra_p[3]; ra4 = Ra_p[4]; ra5 = Ra_p[5];
        ra6 = Ra_p[6]; ra7 = Ra_p[7]; ra8 = Ra_p[8];
    }

    float wr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < 26u) {
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = W->w_vc[h][c];
            wr[geo->vc_idx[lane][c][0]] = fma(wc, geo->vc_wt[lane][c][0], wr[geo->vc_idx[lane][c][0]]);
            wr[geo->vc_idx[lane][c][1]] = fma(wc, geo->vc_wt[lane][c][1], wr[geo->vc_idx[lane][c][1]]);
        }
    }
    const float com_vc = W->com_vc[h];
    const float gam_vc = W->gam_vc[h];

    threadgroup float s_mvc[8][8][3];

    for (int bt = 0; bt < 4; ++bt) {
        const int b_idx = b0 + bt;
        if (b_idx >= B) break;
        const uint base = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN);
        float3 si = float3(0.0f);
        if (lane < 26u) {
            const half4 pk = Scur[base + lane];
            si = float3(float(pk.x), float(pk.y), float(pk.z));
        }

        const float3 vm = (lane < 26u) ? float3(
            fma(rm0, si.x, fma(rm1, si.y, rm2 * si.z)),
            fma(rm3, si.x, fma(rm4, si.y, rm5 * si.z)),
            fma(rm6, si.x, fma(rm7, si.y, rm8 * si.z))) : float3(0.0f);

        float3 vr5 = float3(0.0f);
        if ((lane >= 4u && lane <= 9u) || (lane >= 19u && lane <= 21u)) vr5 = vm;
        else if (r5_alt) vr5 = float3(
            fma(ra0, si.x, fma(ra1, si.y, ra2 * si.z)),
            fma(ra3, si.x, fma(ra4, si.y, ra5 * si.z)),
            fma(ra6, si.x, fma(ra7, si.y, ra8 * si.z)));

        mtl_vc_store_reg(s_mvc, sg_id, lane, 0, lane >=  1u && lane <=  6u, vm,  1.0f / 6.0f);
        mtl_vc_store_reg(s_mvc, sg_id, lane, 1, lane >=  7u && lane <= 12u, vm,  1.0f / 6.0f);
        mtl_vc_store_reg(s_mvc, sg_id, lane, 2, lane >= 13u && lane <= 18u, vm,  1.0f / 6.0f);
        mtl_vc_store_reg(s_mvc, sg_id, lane, 3, lane >= 19u && lane <= 24u, vm,  1.0f / 6.0f);
        mtl_vc_store_reg(s_mvc, sg_id, lane, 4, lane ==  0u || lane == 25u, vm,  0.5f);
        mtl_vc_store_reg(s_mvc, sg_id, lane, 5, (lane >= 4u && lane <= 9u) || (lane >= 16u && lane <= 21u), vr5, 1.0f / 12.0f);

        const uint32_t bmask = blot_m[b_idx];
        const bool is_bl = (lane >= 1u && lane <= 24u && (((bmask >> lane) & 1u) != 0u));
        const int nb = int(popcount(bmask & 0x01FFFFFEu));
        const float ib = (nb > 0) ? (1.0f / float(nb)) : 0.0f;
        const float bx = simd_sum(is_bl ? si.x : 0.0f) * ib;
        const float by = simd_sum(is_bl ? si.y : 0.0f) * ib;
        const float bz = simd_sum(is_bl ? si.z : 0.0f) * ib;
        const float gx = simd_sum(si.x) * (1.0f / float(kN));
        const float gy = simd_sum(si.y) * (1.0f / float(kN));
        const float gz = simd_sum(si.z) * (1.0f / float(kN));
        if (lane == 0u) {
            s_mvc[sg_id][6][0] = bx; s_mvc[sg_id][6][1] = by; s_mvc[sg_id][6][2] = bz;
            s_mvc[sg_id][7][0] = gx; s_mvc[sg_id][7][1] = gy; s_mvc[sg_id][7][2] = gz;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 26u) {
            float3 Bv = float3(0.0f);
            for (int r = 0; r < 8; ++r) {
                Bv.x = fma(wr[r], s_mvc[sg_id][r][0], Bv.x);
                Bv.y = fma(wr[r], s_mvc[sg_id][r][1], Bv.y);
                Bv.z = fma(wr[r], s_mvc[sg_id][r][2], Bv.z);
            }
            const float3 so = mtl_s2_llg(si, Bv, com_vc, gam_vc);
            Scur[base + lane] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Fused Final Restriction + 6-Region Macro PDE + Thin Readouts
// Launch: grid = B, TG = 192 (6 simdgroups; 4.91 KiB TG memory -> max occupancy!)
// -----------------------------------------------------------------------------
union MacroReadoutOverlay {
    struct {
        float ax_phi[12];
        half  max[6][12];
        half  mhid[6][32];
        half  mdn[6][12];
    } mac;
    struct {
        half  zval[592];
        float uro[18];
        float hro[18];
        float out10[10];
    } ro;
};

kernel void k_cirno_macro_readout_mtl(
    device const half4*       Scur     [[buffer(0)]],
    device const float*       phi_in   [[buffer(1)]],
    device const uint8_t*     omask_in [[buffer(2)]],
    device const MtlWeights*  W        [[buffer(3)]],
    device const MtlGeoTables* geo     [[buffer(4)]],
    constant int&             B        [[buffer(5)]],
    device MtlEvalOut*        out_eval [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b_idx = int(tgid);
    if (b_idx >= B) return;

    // Total TG memory: 4*864 + 144 + 128 + 1296 = 5,024 B (4.91 KiB -> ultra-high occupancy!)
    threadgroup half  s_Mraw[6][72];
    threadgroup half  s_M0[6][72];
    threadgroup half  s_Mcur[6][72];
    threadgroup half  s_Mmid[6][72];
    threadgroup half  s_Mglb[72];
    threadgroup float s_phi[48];
    threadgroup MacroReadoutOverlay ov;

    if (tid < 48u) s_phi[tid] = phi_in[b_idx * kPhaseDim + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Final Kadanoff Restriction (144 threads = 6 regions x 24 heads)
    if (tid < 144u) {
        const int r = int(tid) / 24;
        const int h = int(tid) % 24;
        const uint base = (uint(b_idx) * 24u + uint(h)) * 26u;
        const int len = geo->reg_len[r];
        const float inv_l = 1.0f / float(len);
        float3 m = float3(0.0f);
        for (int t = 0; t < len; ++t) {
            const uint sq = uint(geo->reg_sq[r][t]);
            const int sl = geo->reg_slot[r][t];
            const half4 pk = Scur[base + sq];
            const float3 s = float3(float(pk.x), float(pk.y), float(pk.z));
            device const float* R = W->Rmat[sl][h];
            m.x += inv_l * fma(R[0], s.x, fma(R[1], s.y, R[2] * s.z));
            m.y += inv_l * fma(R[3], s.x, fma(R[4], s.y, R[5] * s.z));
            m.z += inv_l * fma(R[6], s.x, fma(R[7], s.y, R[8] * s.z));
        }
        s_Mraw[r][3*h + 0] = half(m.x);
        s_Mraw[r][3*h + 1] = half(m.y);
        s_Mraw[r][3*h + 2] = half(m.z);
        float3 x = float3(
            m.x + W->m_tbias[r * kD + 3*h + 0],
            m.y + W->m_tbias[r * kD + 3*h + 1],
            m.z + W->m_tbias[r * kD + 3*h + 2]);
        x *= rsqrt(dot(x, x) + 1e-12f);
        s_M0[r][3*h + 0] = s_Mcur[r][3*h + 0] = half(x.x);
        s_M0[r][3*h + 1] = s_Mcur[r][3*h + 1] = half(x.y);
        s_M0[r][3*h + 2] = s_Mcur[r][3*h + 2] = half(x.z);
    }
    if (tid >= 144u && tid < 168u) {
        const int h = int(tid) - 144;
        const uint base = (uint(b_idx) * 24u + uint(h)) * 26u;
        float3 g = float3(0.0f);
        for (uint i = 0u; i < 26u; ++i) {
            const half4 pk = Scur[base + i];
            g += float3(float(pk.x), float(pk.y), float(pk.z));
        }
        g *= (1.0f / 26.0f);
        s_Mglb[3*h + 0] = half(g.x); s_Mglb[3*h + 1] = half(g.y); s_Mglb[3*h + 2] = half(g.z);
    }
    if (tid >= 168u && tid < 180u) {
        const int r = int(tid) - 168;
        float acc = 0.0f;
        device const float* wp = W->m_pphi + r * kPhaseDim;
        for (int p = 0; p < kPhaseDim; ++p) acc = fma(wp[p], s_phi[p], acc);
        ov.mac.ax_phi[r] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. 6-Region Front Macro-Spinor PDE (FC_KM ticks)
    const int grp_h = int(tid >> 3);    // 0..23
    const uint reg_l = tid & 7u;        // 0..5 active
    const uint grp_base = lane & ~7u;

    for (int km = 0; km < FC_KM; ++km) {
        float3 si = float3(0.0f);
        if (reg_l < 6u) {
            si = float3(float(s_Mcur[reg_l][3*grp_h + 0]), float(s_Mcur[reg_l][3*grp_h + 1]), float(s_Mcur[reg_l][3*grp_h + 2]));
        }
        device const float* M = W->m_Mqk_log2[grp_h];
        device const float* V = W->m_Vmat[grp_h];
        const float3 qi = float3(
            fma(M[0], si.x, fma(M[1], si.y, M[2] * si.z)),
            fma(M[3], si.x, fma(M[4], si.y, M[5] * si.z)),
            fma(M[6], si.x, fma(M[7], si.y, M[8] * si.z)));
        half zmac[6];
        half3 sj_c[6];
        half mx_h = half(-1e4h);
        for (uint j = 0u; j < 6u; ++j) {
            const half3 sj = half3(
                half(simd_shuffle(si.x, grp_base + j)),
                half(simd_shuffle(si.y, grp_base + j)),
                half(simd_shuffle(si.z, grp_base + j)));
            sj_c[j] = sj;
            if (reg_l < 6u) {
                const half z = half(fma(qi.x, float(sj.x), fma(qi.y, float(sj.y), fma(qi.z, float(sj.z), W->m_Emac_log2[grp_h][int(reg_l) * 8 + int(j)]))));
                zmac[j] = z;
                mx_h = max(mx_h, z);
            }
        }
        if (reg_l < 6u) {
            half sm_h = half(0.0h);
            half3 u_h = half3(0.0h);
            for (uint j = 0u; j < 6u; ++j) {
                const half w = exp2(zmac[j] - mx_h);
                sm_h += w;
                u_h = fma(half3(w), sj_c[j], u_h);
            }
            const float inv_sm = 1.0f / float(sm_h);
            const float3 u = float3(u_h) * inv_sm;
            const float3 Bv = float3(
                fma(V[0], u.x, fma(V[1], u.y, V[2] * u.z)),
                fma(V[3], u.x, fma(V[4], u.y, V[5] * u.z)),
                fma(V[6], u.x, fma(V[7], u.y, V[8] * u.z)));
            const float3 so = mtl_s2_llg(si, Bv, W->m_com_a[grp_h], W->m_gam_a[grp_h]);
            s_Mmid[reg_l][3*grp_h + 0] = half(so.x);
            s_Mmid[reg_l][3*grp_h + 1] = half(so.y);
            s_Mmid[reg_l][3*grp_h + 2] = half(so.z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Vectorized half4 Macro MLP: 6 simdgroups = 1 simdgroup per region r = sg_id!
        if (lane < 12u) {
            device const half4* pm4 = (device const half4*)(W->m_pin + int(lane) * 144);
            device const half4* p04 = (device const half4*)(W->m_pin + int(lane) * 144 + 72);
            threadgroup const half4* mm4 = (threadgroup const half4*)s_Mmid[sg_id];
            threadgroup const half4* m04 = (threadgroup const half4*)s_M0[sg_id];
            half4 a4 = half4(0.0h);
            for (int d = 0; d < 18; ++d) a4 = fma(pm4[d], mm4[d], fma(p04[d], m04[d], a4));
            ov.mac.max[sg_id][lane] = half(ov.mac.ax_phi[lane] + float((a4.x + a4.y) + (a4.z + a4.w)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            device const half4* wu4 = (device const half4*)(W->m_Wup + int(lane) * 12);
            threadgroup const half4* mx4 = (threadgroup const half4*)ov.mac.max[sg_id];
            half4 a4 = fma(wu4[0], mx4[0], fma(wu4[1], mx4[1], wu4[2] * mx4[2]));
            const float acc = W->m_bup[lane] + float((a4.x + a4.y) + (a4.z + a4.w));
            ov.mac.mhid[sg_id][lane] = half(mtl_silu(acc));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 12u) {
            device const half4* wd4 = (device const half4*)(W->m_Wdn + int(lane) * 32);
            threadgroup const half4* mh4 = (threadgroup const half4*)ov.mac.mhid[sg_id];
            half4 a4 = half4(0.0h);
            for (int k = 0; k < 8; ++k) a4 = fma(wd4[k], mh4[k], a4);
            ov.mac.mdn[sg_id][lane] = half(float(ov.mac.max[sg_id][lane]) + W->m_bdn[lane] + float((a4.x + a4.y) + (a4.z + a4.w)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 24u) {
            threadgroup const half4* md4 = (threadgroup const half4*)ov.mac.mdn[sg_id];
            float Bv[3];
            for (int q = 0; q < 3; ++q) {
                const int d = int(lane) * 3 + q;
                device const half4* wq4 = (device const half4*)(W->m_Qout + d * 12);
                half4 a4 = fma(wq4[0], md4[0], fma(wq4[1], md4[1], wq4[2] * md4[2]));
                Bv[q] = W->m_bout[d] + float((a4.x + a4.y) + (a4.z + a4.w));
            }
            const float3 s_in = float3(float(s_Mmid[sg_id][3u*lane+0u]), float(s_Mmid[sg_id][3u*lane+1u]), float(s_Mmid[sg_id][3u*lane+2u]));
            const float3 so = mtl_s2_llg(s_in, float3(Bv[0], Bv[1], Bv[2]), W->m_com_m[lane], W->m_gam_m[lane]);
            s_Mcur[sg_id][3u*lane + 0u] = half(so.x);
            s_Mcur[sg_id][3u*lane + 1u] = half(so.y);
            s_Mcur[sg_id][3u*lane + 2u] = half(so.z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Phase 2 Overlay: Assemble zval[592] (half!)
    for (uint idx = tid; idx < 6u * 72u; idx += 192u) ov.ro.zval[idx] = s_Mcur[idx / 72u][idx % 72u];
    if (tid < 72u) {
        ov.ro.zval[6u * 72u + tid] = s_Mglb[tid];
        const float m0 = float(s_Mcur[0][tid]), m1 = float(s_Mcur[1][tid]), m2 = float(s_Mcur[2][tid]), m3 = float(s_Mcur[3][tid]);
        const float mu = 0.25f * (m0 + m1 + m2 + m3);
        const float v2 = (m0-mu)*(m0-mu) + (m1-mu)*(m1-mu) + (m2-mu)*(m2-mu) + (m3-mu)*(m3-mu);
        ov.ro.zval[7u * 72u + tid] = half(sqrt(fma(0.25f, v2, 1e-6f)));
    }
    if (tid < 16u) {
        const uint g = tid >> 2;
        const uint r = tid & 3u;
        float acc = 0.0f;
        for (uint h = g * 6u; h < (g + 1u) * 6u; ++h) {
            const float3 v = float3(float(s_Mraw[r][3u*h+0u]), float(s_Mraw[r][3u*h+1u]), float(s_Mraw[r][3u*h+2u]));
            acc += sqrt(dot(v, v) + 1e-8f);
        }
        ov.ro.zval[8u * 72u + tid] = half(acc * (1.0f / 6.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. v14 Vectorized half4 Shared High-Rank Readout (18 coords x 8 lanes = 144 active threads!)
    if (tid < uint(kRro * 8)) {
        const uint r   = tid >> 3;   // 0..17
        const uint sub = tid & 7u;   // 0..7
        device const half4* vw4 = (device const half4*)(W->V_ro + r * 592u);
        threadgroup const half4* zv4 = (threadgroup const half4*)ov.ro.zval;
        half4 a4 = half4(0.0h);
        for (uint f = sub; f < 148u; f += 8u) a4 = fma(vw4[f], zv4[f], a4);
        float acc = float((a4.x + a4.y) + (a4.z + a4.w));
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub == 0u) {
            device const float* wfg = W->W_fg + r * 48u;
            device const float* wfb = W->W_fb + r * 48u;
            float fg = 0.0f, fb = 0.0f;
            for (int p = 0; p < 48; ++p) { fg = fma(wfg[p], s_phi[p], fg); fb = fma(wfb[p], s_phi[p], fb); }
            ov.ro.uro[r] = acc;
            ov.ro.hro[r] = mtl_silu(fma(1.0f + tanh(fg), acc, fb));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Parallel 10-thread final logit + cubeful residual dot products!
    if (tid < 10u) {
        if (tid < 6u) {
            const int c = int(tid);
            float a = W->b_p[c];
            for (int k = 0; k < kRro; ++k) a = fma(W->W_plin[c*kRro + k], ov.ro.uro[k], fma(W->W_pres[c*kRro + k], ov.ro.hro[k], a));
            for (int p = 0; p < 48; ++p) a = fma(W->W_pphi[c*48 + p], s_phi[p], a);
            ov.ro.out10[c] = a;
        } else {
            const int c = int(tid) - 6;
            float a = W->b_c[c];
            for (int k = 0; k < kRro; ++k) a = fma(W->W_clin[c*kRro + k], ov.ro.uro[k], fma(W->W_cres[c*kRro + k], ov.ro.hro[k], a));
            for (int p = 0; p < 48; ++p) a = fma(W->W_cphi[c*48 + p], s_phi[p], a);
            ov.ro.out10[6 + c] = a;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float lg6[6], craw[4];
        for (int c = 0; c < 6; ++c) lg6[c] = ov.ro.out10[c];
        for (int c = 0; c < 4; ++c) craw[c] = ov.ro.out10[6 + c];

        device const uint8_t* om = omask_in + b_idx * 8;
        float mx = -1e30f;
        for (int c = 0; c < 6; ++c) if (om[c] && lg6[c] > mx) mx = lg6[c];
        float p6[6], sm = 0.0f;
        for (int c = 0; c < 6; ++c) { p6[c] = om[c] ? exp(lg6[c] - mx) : 0.0f; sm += p6[c]; }
        const float inv = 1.0f / max(1e-30f, sm);
        for (int c = 0; c < 6; ++c) p6[c] *= inv;

        MtlEvalOut ev;
        ev.probs[0] = p6[0] + p6[1] + p6[2];
        ev.probs[1] = p6[0] + p6[1];
        ev.probs[2] = p6[0];
        ev.probs[3] = p6[4] + p6[5];
        ev.probs[4] = p6[5];
        ev.cl_equity = (2.0f * ev.probs[0] - 1.0f) + (ev.probs[1] - ev.probs[3]) + (ev.probs[2] - ev.probs[4]);
        const float pw = clamp(ev.probs[0], 1e-6f, 1.0f - 1e-6f);
        const float pl = 1.0f - pw;
        const float gw = ev.probs[1], bw = ev.probs[2], gl = ev.probs[3], bl = ev.probs[4];
        const float ow = pl;
        const float W = 1.0f + (gl + bl) / pl;
        const float L = 1.0f + (gw + bw) / pw;
        const float eq_cl_opp  = (2.0f * ow - 1.0f) + (gl - gw) + (bl - bw);
        const float eq_jac_opp =  2.0f * ow - 1.0f;
        const float a = (L - 0.5f) / (L + 1.0f);
        const float b = (W - 0.5f) / (W + 1.0f);
        const float CP = (1.0f - b) / max(1e-4f, 1.0f - a * b);
        const float TP = a * CP;
        const float lin_c = -1.0f + 2.0f * (ow - TP) / max(1e-4f, CP - TP);
        const float live0 = (ow >= CP) ? max(1.0f, eq_cl_opp) : ((ow <= TP) ? min(-1.0f, eq_cl_opp) : lin_c);
        const float live1 = (ow >= CP) ? 1.0f                 : ((ow <= TP) ? -1.0f                 : lin_c);
        const float live2 = (ow <= TP) ? min(-1.0f, eq_cl_opp) : (W - ((1.0f - ow) / max(1e-4f, 1.0f - TP)) * (1.0f + W));
        const float live3 = (ow >= CP) ? max(1.0f, eq_cl_opp) : (-L + (ow / max(1e-4f, CP)) * (1.0f + L));
        const float nd_c0 = 0.32f * eq_cl_opp  + 0.68f * live0;
        const float nd_c1 = 0.32f * eq_jac_opp + 0.68f * live1;
        const float nd_c2 = 0.32f * eq_cl_opp  + 0.68f * live2;
        const float nd_c3 = 0.32f * eq_cl_opp  + 0.68f * live3;
        const float dt_cap = min(2.0f * nd_c2, 1.0f);
        ev.cf[0] = -max(nd_c0, dt_cap) + 0.75f * tanh(craw[0]);
        ev.cf[1] = -max(nd_c1, dt_cap) + 0.75f * tanh(craw[1]);
        ev.cf[2] = -nd_c2              + 0.75f * tanh(craw[2]);
        ev.cf[3] = -max(nd_c3, dt_cap) + 0.75f * tanh(craw[3]);
        out_eval[b_idx] = ev;
    }
}
