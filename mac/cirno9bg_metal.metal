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
constant int kPhaseDim = 32;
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
constant int kRp       = 8;
constant int kRc       = 4;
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
    float Efull_log2[24][26 * 32];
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
    float pos_emb[26 * 72];
    float hopf_w[18 * 72];
    MtlStageWeights st[2];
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
    float m_pin[12 * 144];
    float m_pphi[12 * 32];
    float m_Wup[32 * 12];
    float m_bup[32];
    float m_Wdn[12 * 32];
    float m_bdn[12];
    float m_Qout[72 * 12];
    float m_bout[72];
    float V_prob[8 * 592];
    float W_pfg[8 * 32];
    float W_pfb[8 * 32];
    float W_plin[6 * 8];
    float W_pres[6 * 8];
    float W_pphi[6 * 32];
    float b_p[6];
    float V_cube[4 * 592];
    float W_cfg[4 * 32];
    float W_cfb[4 * 32];
    float W_clin[4 * 4];
    float W_cres[4 * 4];
    float W_cphi[4 * 32];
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
        for (int h = 0; h < kH; ++h) {
            float3 e = float3(
                W->pos_emb[int(lane) * kD + 3*h + 0],
                W->pos_emb[int(lane) * kD + 3*h + 1],
                W->pos_emb[int(lane) * kD + 3*h + 2]);
            for (int k = 0; k < kHopf; ++k) {
                const float fv = fi[k];
                if (fv != 0.0f) {
                    device const float* hw = W->hopf_w + k * kD + 3 * h;
                    e = fma(float3(fv), float3(hw[0], hw[1], hw[2]), e);
                }
            }
            e *= rsqrt(dot(e, e) + 1e-12f);
            const half4 pk = half4(half(e.x), half(e.y), half(e.z), half(0.0h));
            const uint idx = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN) + lane;
            S0_out[idx] = pk;
            Scur_out[idx] = pk;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Zero-SMEM Single-Simdgroup simd_shuffle 26-Node S^2 Flash Attention
// Launch: grid = (B, 3), TG = 256 (8 simdgroups = 8 heads/TG; 0 B TG memory!)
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
    const int b_idx = int(tgid.x);
    if (b_idx >= B) return;
    const int h = int(tgid.y) * 8 + int(sg_id);
    if (h >= kH) return;

    device const MtlStageWeights& st = W->st[stage];
    const uint base = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN);

    float3 si = float3(0.0f);
    uint64_t gm = 0ULL;
    if (lane < 26u) {
        const half4 pk = Scur[base + lane];
        si = float3(float(pk.x), float(pk.y), float(pk.z));
        gm = gmask[b_idx * kN + int(lane)];
    }

    device const float* M  = st.Mqk_log2[h];
    device const float* V  = st.Vmat[h];
    device const float* wg = st.wg_log2[h];
    device const float* Ei = st.Efull_log2[h] + (lane < 26u ? int(lane) * 32 : 0);

    const half3 qh = half3(
        half(fma(M[0], si.x, fma(M[1], si.y, M[2] * si.z))),
        half(fma(M[3], si.x, fma(M[4], si.y, M[5] * si.z))),
        half(fma(M[6], si.x, fma(M[7], si.y, M[8] * si.z))));
    const half3 sh = half3(half(si.x), half(si.y), half(si.z));
    const half wg0 = half(wg[0]), wg1 = half(wg[1]), wg2 = half(wg[2]), wg3 = half(wg[3]);
    const half wg_arr[4] = {wg0, wg1, wg2, wg3};

    // Branchless native-FP16 26-node softmax + zero-SMEM simd_shuffle (2x ALU throughput!)
    half zs[26];
    half3 sj_cache[26];
    half mx = half(-60000.0h);

    for (uint j = 0u; j < 26u; ++j) {
        const half3 sj = half3(
            simd_shuffle(sh.x, j),
            simd_shuffle(sh.y, j),
            simd_shuffle(sh.z, j));
        sj_cache[j] = sj;
        if (lane < 26u) {
            const half z = fma(qh.x, sj.x, fma(qh.y, sj.y, fma(qh.z, sj.z, half(Ei[j]))))
                         + wg_arr[(gm >> (2u * j)) & 3ULL];
            zs[j] = z;
            mx = max(mx, z);
        }
    }

    if (lane < 26u) {
        half sm_h = half(0.0h);
        half3 u_h = half3(half(0.0h));
        for (uint j = 0u; j < 26u; ++j) {
            const half w = exp2(zs[j] - mx);
            sm_h += w;
            u_h = fma(half3(w), sj_cache[j], u_h);
        }
        const float inv_sm = 1.0f / max(1e-20f, float(sm_h));
        const float3 u = float3(float(u_h.x), float(u_h.y), float(u_h.z)) * inv_sm;
        const float3 Bv = float3(
            fma(V[0], u.x, fma(V[1], u.y, V[2] * u.z)),
            fma(V[3], u.x, fma(V[4], u.y, V[5] * u.z)),
            fma(V[6], u.x, fma(V[7], u.y, V[8] * u.z)));
        const float3 so = mtl_s2_llg(si, Bv, st.com_a[h], st.gam_a[h]);
        Smid[base + lane] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Exact 8-Aligned simdgroup_half8x8 Reaction MLP + Mix LLG
// Launch: grid = B, TG = 128 (4 simdgroups, 13.50 KiB TG memory <= 16 KiB!)
// All dimensions (32, 72, 16, 48) are exact multiples of 8 -> zero tail padding!
// -----------------------------------------------------------------------------
union ReactWorkMtl {
    half  hid[32][48];  // 3,072 B
    float bm[32][24];   // 3,072 B (3-group chunked epilogue)
};

kernel void k_cirno_react_llg_mtl(
    device const half4*      Smid  [[buffer(0)]],
    device const half4*      S0    [[buffer(1)]],
    device const MtlWeights* W     [[buffer(2)]],
    constant int&            stage [[buffer(3)]],
    constant int&            B     [[buffer(4)]],
    device half4*            Scur  [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const int b_idx = int(tgid);
    if (b_idx >= B) return;
    device const MtlStageWeights& st = W->st[stage];

    // Total TG memory: 4608 + 4608 + 1024 + 1024 + 3072 = 14,336 B (14.00 KiB <= 16 KiB!)
    threadgroup half s_Sm[32][72];
    threadgroup half s_S0[32][72];
    threadgroup half s_ax[32][16];
    threadgroup half s_dn[32][16];
    threadgroup ReactWorkMtl work;

    // 1. Cooperative transpose head-major half4 [24, 26] -> square-major half [32, 72]
    for (uint idx = tid; idx < 6u * 72u; idx += 128u) {
        const uint r = 26u + (idx / 72u);
        const uint d = idx % 72u;
        s_Sm[r][d] = half(0.0h);
        s_S0[r][d] = half(0.0h);
    }
    for (uint idx = tid; idx < 24u * 26u; idx += 128u) {
        const uint h = idx / 26u;
        const uint n = idx % 26u;
        const uint g = (uint(b_idx) * 24u + h) * 26u + n;
        const half4 pm = Smid[g];
        s_Sm[n][3u*h + 0u] = pm.x; s_Sm[n][3u*h + 1u] = pm.y; s_Sm[n][3u*h + 2u] = pm.z;
        const half4 p0 = S0[g];
        s_S0[n][3u*h + 0u] = p0.x; s_S0[n][3u*h + 1u] = p0.y; s_S0[n][3u*h + 2u] = p0.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // From here on, each of 4 simdgroups owns DISJOINT rows m0..m0+7 -> ZERO threadgroup_barriers!
    const uint m0 = sg_id * 8u;

    // 2. Layer 1: ax[m0..m0+7, 16] = Sm @ pin_mid^T + S0 @ pin_s0^T
    for (uint nt = 0u; nt < 2u; ++nt) {
        simdgroup_half8x8 acc(half(0.0h));
        for (uint kb = 0u; kb < 72u; kb += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &s_Sm[m0][kb], 72);
            simdgroup_load(mb, st.pin_mid + (nt * 8u) * 72u + kb, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);

            simdgroup_load(ma, &s_S0[m0][kb], 72);
            simdgroup_load(mb, st.pin_s0 + (nt * 8u) * 72u + kb, 72, ulong2(0, 0), true);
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

    // Simdgroup-local bias + SiLU on own 8 * 48 = 384 elements (12/lane!)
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

    // 5. Layer 4: 3-Group Chunked Epilogue + Fused Mix LLG (all simdgroup-local!)
    simdgroup_half8x8 dn0, dn1;
    simdgroup_load(dn0, &s_dn[m0][0], 16);
    simdgroup_load(dn1, &s_dn[m0][8], 16);
    const uint n_rows = (m0 < 26u) ? min(8u, 26u - m0) : 0u;
    for (uint grp = 0u; grp < 3u; ++grp) {
        const uint d_base = grp * 24u;
        for (uint nt = 0u; nt < 3u; ++nt) {
            simdgroup_float8x8 acc(0.0f);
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
            const half4 pk = Smid[g];
            const float3 si = float3(float(pk.x), float(pk.y), float(pk.z));
            const float3 Bv = float3(
                work.bm[n][3u*lh + 0u] + st.b_out[3u*h + 0u],
                work.bm[n][3u*lh + 1u] + st.b_out[3u*h + 1u],
                work.bm[n][3u*lh + 2u] + st.b_out[3u*h + 2u]);
            const float3 so = mtl_s2_llg(si, Bv, st.com_m[h], st.gam_m[h]);
            Scur[g] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Kadanoff Multigrid V-Cycle (26 -> 8 -> 26)
// Launch: grid = (B, 3), TG = 256 (8 simdgroups = 8 heads/TG; 768 B TG memory!)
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
    const int b_idx = int(tgid.x);
    if (b_idx >= B) return;
    const int h = int(tgid.y) * 8 + int(sg_id);
    if (h >= kH) return;

    const uint base = (uint(b_idx) * uint(kH) + uint(h)) * uint(kN);
    float3 si = float3(0.0f);
    if (lane < 26u) {
        const half4 pk = Scur[base + lane];
        si = float3(float(pk.x), float(pk.y), float(pk.z));
    }

    threadgroup float s_mvc[8][8][3];

    for (int r = 0; r < kNumRegs; ++r) {
        const int len = geo->reg_len[r];
        const float inv_l = 1.0f / float(len);
        float3 m = float3(0.0f);
        for (int t = 0; t < len; ++t) {
            const uint sq = uint(geo->reg_sq[r][t]);
            const int sl = geo->reg_slot[r][t];
            const float3 sj = float3(
                simd_shuffle(si.x, sq),
                simd_shuffle(si.y, sq),
                simd_shuffle(si.z, sq));
            if (lane == 0u) {
                device const float* R = (sl < kVcUntied) ? W->Rmat_vc[sl][h] : W->Rmat[sl][h];
                m.x += inv_l * fma(R[0], sj.x, fma(R[1], sj.y, R[2] * sj.z));
                m.y += inv_l * fma(R[3], sj.x, fma(R[4], sj.y, R[5] * sj.z));
                m.z += inv_l * fma(R[6], sj.x, fma(R[7], sj.y, R[8] * sj.z));
            }
        }
        if (lane == 0u) { s_mvc[sg_id][r][0] = m.x; s_mvc[sg_id][r][1] = m.y; s_mvc[sg_id][r][2] = m.z; }
    }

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
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = W->w_vc[h][c];
            const int i0 = geo->vc_idx[lane][c][0], i1 = geo->vc_idx[lane][c][1];
            const float w0 = geo->vc_wt[lane][c][0], w1 = geo->vc_wt[lane][c][1];
            Bv.x = fma(wc, fma(w0, s_mvc[sg_id][i0][0], w1 * s_mvc[sg_id][i1][0]), Bv.x);
            Bv.y = fma(wc, fma(w0, s_mvc[sg_id][i0][1], w1 * s_mvc[sg_id][i1][1]), Bv.y);
            Bv.z = fma(wc, fma(w0, s_mvc[sg_id][i0][2], w1 * s_mvc[sg_id][i1][2]), Bv.z);
        }
        const float3 so = mtl_s2_llg(si, Bv, W->com_vc[h], W->gam_vc[h]);
        Scur[base + lane] = half4(half(so.x), half(so.y), half(so.z), half(0.0h));
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Fused Final Restriction + 6-Region Macro PDE + Thin Readouts
// Launch: grid = B, TG = 192 (6 simdgroups; 9.56 KiB TG memory <= 16 KiB!)
// -----------------------------------------------------------------------------
union MacroReadoutOverlay {
    struct {
        float ax_phi[12];
        float max[6][12];
        float mhid[6][32];
        float mdn[6][12];
    } mac;
    struct {
        float zval[592];
        float up[8];
        float hp[8];
        float uc[4];
        float hc[4];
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

    // Total TG memory: 4*1728 + 288 + 128 + 2464 = 9,792 B (9.56 KiB <= 16 KiB!)
    threadgroup float s_Mraw[6][72];
    threadgroup float s_M0[6][72];
    threadgroup float s_Mcur[6][72];
    threadgroup float s_Mmid[6][72];
    threadgroup float s_Mglb[72];
    threadgroup float s_phi[32];
    threadgroup MacroReadoutOverlay ov;

    if (tid < 32u) s_phi[tid] = phi_in[b_idx * kPhaseDim + int(tid)];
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
        s_Mraw[r][3*h + 0] = m.x;
        s_Mraw[r][3*h + 1] = m.y;
        s_Mraw[r][3*h + 2] = m.z;
        float3 x = float3(
            m.x + W->m_tbias[r * kD + 3*h + 0],
            m.y + W->m_tbias[r * kD + 3*h + 1],
            m.z + W->m_tbias[r * kD + 3*h + 2]);
        x *= rsqrt(dot(x, x) + 1e-12f);
        s_M0[r][3*h + 0] = s_Mcur[r][3*h + 0] = x.x;
        s_M0[r][3*h + 1] = s_Mcur[r][3*h + 1] = x.y;
        s_M0[r][3*h + 2] = s_Mcur[r][3*h + 2] = x.z;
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
        s_Mglb[3*h + 0] = g.x; s_Mglb[3*h + 1] = g.y; s_Mglb[3*h + 2] = g.z;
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
            si = float3(s_Mcur[reg_l][3*grp_h + 0], s_Mcur[reg_l][3*grp_h + 1], s_Mcur[reg_l][3*grp_h + 2]);
        }
        device const float* M = W->m_Mqk_log2[grp_h];
        device const float* V = W->m_Vmat[grp_h];
        const float3 qi = float3(
            fma(M[0], si.x, fma(M[1], si.y, M[2] * si.z)),
            fma(M[3], si.x, fma(M[4], si.y, M[5] * si.z)),
            fma(M[6], si.x, fma(M[7], si.y, M[8] * si.z)));
        float mx = -1e30f, sm = 0.0f;
        float3 u = float3(0.0f);
        for (uint j = 0u; j < 6u; ++j) {
            const float3 sj = float3(
                simd_shuffle(si.x, grp_base + j),
                simd_shuffle(si.y, grp_base + j),
                simd_shuffle(si.z, grp_base + j));
            if (reg_l < 6u) {
                const float z = dot(qi, sj) + W->m_Emac_log2[grp_h][int(reg_l) * 8 + int(j)];
                if (z > mx) {
                    const float sc = exp2(mx - z);
                    sm = fma(sm, sc, 1.0f);
                    u = fma(u, float3(sc), sj);
                    mx = z;
                } else {
                    const float w = exp2(z - mx);
                    sm += w;
                    u = fma(float3(w), sj, u);
                }
            }
        }
        if (reg_l < 6u) {
            u /= sm;
            const float3 Bv = float3(
                fma(V[0], u.x, fma(V[1], u.y, V[2] * u.z)),
                fma(V[3], u.x, fma(V[4], u.y, V[5] * u.z)),
                fma(V[6], u.x, fma(V[7], u.y, V[8] * u.z)));
            const float3 so = mtl_s2_llg(si, Bv, W->m_com_a[grp_h], W->m_gam_a[grp_h]);
            s_Mmid[reg_l][3*grp_h + 0] = so.x;
            s_Mmid[reg_l][3*grp_h + 1] = so.y;
            s_Mmid[reg_l][3*grp_h + 2] = so.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Macro MLP: 6 simdgroups = 1 simdgroup per region r = sg_id!
        if (lane < 12u) {
            device const float* pm = W->m_pin + int(lane) * 144;
            device const float* p0 = pm + 72;
            float acc = ov.mac.ax_phi[lane];
            for (int d = 0; d < 72; ++d) acc = fma(pm[d], s_Mmid[sg_id][d], fma(p0[d], s_M0[sg_id][d], acc));
            ov.mac.max[sg_id][lane] = acc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            device const float* wu = W->m_Wup + int(lane) * 12;
            float acc = W->m_bup[lane];
            for (int r = 0; r < 12; ++r) acc = fma(wu[r], ov.mac.max[sg_id][r], acc);
            ov.mac.mhid[sg_id][lane] = mtl_silu(acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 12u) {
            device const float* wd = W->m_Wdn + int(lane) * 32;
            float acc = ov.mac.max[sg_id][lane] + W->m_bdn[lane];
            for (int k = 0; k < 32; ++k) acc = fma(wd[k], ov.mac.mhid[sg_id][k], acc);
            ov.mac.mdn[sg_id][lane] = acc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 24u) {
            float Bv[3];
            for (int q = 0; q < 3; ++q) {
                const int d = int(lane) * 3 + q;
                device const float* wq = W->m_Qout + d * 12;
                float acc = W->m_bout[d];
                for (int r = 0; r < 12; ++r) acc = fma(wq[r], ov.mac.mdn[sg_id][r], acc);
                Bv[q] = acc;
            }
            const float3 s_in = float3(s_Mmid[sg_id][3u*lane+0u], s_Mmid[sg_id][3u*lane+1u], s_Mmid[sg_id][3u*lane+2u]);
            const float3 so = mtl_s2_llg(s_in, float3(Bv[0], Bv[1], Bv[2]), W->m_com_m[lane], W->m_gam_m[lane]);
            s_Mcur[sg_id][3u*lane + 0u] = so.x;
            s_Mcur[sg_id][3u*lane + 1u] = so.y;
            s_Mcur[sg_id][3u*lane + 2u] = so.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Phase 2 Overlay: Assemble zval[592] (mac overlay dead after barrier!)
    for (uint idx = tid; idx < 6u * 72u; idx += 192u) ov.ro.zval[idx] = s_Mcur[idx / 72u][idx % 72u];
    if (tid < 72u) {
        ov.ro.zval[6u * 72u + tid] = s_Mglb[tid];
        const float m0 = s_Mcur[0][tid], m1 = s_Mcur[1][tid], m2 = s_Mcur[2][tid], m3 = s_Mcur[3][tid];
        const float mu = 0.25f * (m0 + m1 + m2 + m3);
        const float v2 = (m0-mu)*(m0-mu) + (m1-mu)*(m1-mu) + (m2-mu)*(m2-mu) + (m3-mu)*(m3-mu);
        ov.ro.zval[7u * 72u + tid] = sqrt(fma(0.25f, v2, 1e-6f));
    }
    if (tid < 16u) {
        const uint g = tid >> 2;
        const uint r = tid & 3u;
        float acc = 0.0f;
        for (uint h = g * 6u; h < (g + 1u) * 6u; ++h) {
            const float3 v = float3(s_Mraw[r][3u*h+0u], s_Mraw[r][3u*h+1u], s_Mraw[r][3u*h+2u]);
            acc += sqrt(dot(v, v) + 1e-8f);
        }
        ov.ro.zval[8u * 72u + tid] = acc * (1.0f / 6.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Thin Decoupled Readouts (12 coords x 16 lanes = 192 threads!)
    const uint coord = tid >> 4;   // 0..11
    const uint sub   = tid & 15u;  // 0..15
    const bool is_c  = (coord >= 8u);
    const uint r     = is_c ? (coord - 8u) : coord;
    device const float* vw = is_c ? (W->V_cube + r * 592u) : (W->V_prob + r * 592u);
    float acc = 0.0f;
    for (uint f = sub; f < 592u; f += 16u) acc = fma(vw[f], ov.ro.zval[f], acc);
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (sub == 0u) {
        device const float* wfg = is_c ? (W->W_cfg + r * 32u) : (W->W_pfg + r * 32u);
        device const float* wfb = is_c ? (W->W_cfb + r * 32u) : (W->W_pfb + r * 32u);
        float fg = 0.0f, fb = 0.0f;
        for (int p = 0; p < 32; ++p) { fg = fma(wfg[p], s_phi[p], fg); fb = fma(wfb[p], s_phi[p], fb); }
        const float hv = mtl_silu(fma(1.0f + tanh(fg), acc, fb));
        if (is_c) { ov.ro.uc[r] = acc; ov.ro.hc[r] = hv; }
        else      { ov.ro.up[r] = acc; ov.ro.hp[r] = hv; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float lg6[6], craw[4];
        for (int c = 0; c < 6; ++c) {
            float a = W->b_p[c];
            for (int k = 0; k < 8; ++k) a = fma(W->W_plin[c*8 + k], ov.ro.up[k], fma(W->W_pres[c*8 + k], ov.ro.hp[k], a));
            for (int p = 0; p < 32; ++p) a = fma(W->W_pphi[c*32 + p], s_phi[p], a);
            lg6[c] = a;
        }
        for (int c = 0; c < 4; ++c) {
            float a = W->b_c[c];
            for (int k = 0; k < 4; ++k) a = fma(W->W_clin[c*4 + k], ov.ro.uc[k], fma(W->W_cres[c*4 + k], ov.ro.hc[k], a));
            for (int p = 0; p < 32; ++p) a = fma(W->W_cphi[c*32 + p], s_phi[p], a);
            craw[c] = a;
        }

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
        const float eq_jac = 2.0f * ev.probs[0] - 1.0f;
        ev.cf[0] = ev.cl_equity + 1.25f * tanh(craw[0]);
        ev.cf[1] = eq_jac       + 1.25f * tanh(craw[1]);
        ev.cf[2] = ev.cl_equity + 1.25f * tanh(craw[2]);
        ev.cf[3] = ev.cl_equity + 1.25f * tanh(craw[3]);
        out_eval[b_idx] = ev;
    }
}
