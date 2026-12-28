#!/usr/bin/env python3
"""
Cirno9bg — Bit-Exact PyTorch MPS / CUDA / CPU Trainer with MP-2S(p=1/4, rms_graft)
Exports C9BG v11 checkpoints verified bit-exact (< 1e-5) against cirno9bg_cpu & Metal 3.1.
Total parameters: 31,938 (<= 32,000 hard budget; 62.38 KB Q1.15 / 31.19 KB INT8).
"""
import argparse
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_MAGIC = 0x47423943  # "C9BG"
CKPT_VER   = 14          # v14: Full-Tied Micro PDE (K1=1,K2=2,Km=2) + R_ro=18 + phi48 + 1,803p CirnoScreenV2
L0_MAGIC   = 0x314C3943  # "C9L1"
C9D_MAGIC  = 0x31443943  # "C9D1"

H, D = 24, 72
N_NODES = 26
K_HOPF = 18
K_GAUGE = 3
K_ANA = 11
K_PHASE = 48
N_REGS = 6
N_VC = 8
N_SLOTS = 8
N_VC_UNTIED = 4
R_AX, D_HID = 16, 48
R_AX_M, D_HID_M = 12, 32
EM_RANK = 8
VAL_FEAT = 592
R_RO = 18                # v14 2x High-Rank Shared Readout (31,741 total params <= 32,000!)
SCR_IN, SCR_HID, SCR_OUT = 176, 10, 3
U_MAX_S2 = 1.25


# -----------------------------------------------------------------------------
# Exact Analytical Backgammon Geometry Tables (Matches InitBgGeoTables() in C++!)
# -----------------------------------------------------------------------------
def build_bg_geo_tables():
    # Exact 36-roll 2-die step distribution for d=1..12
    p2die = np.zeros(13, dtype=np.float64)
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            if d1 == d2:
                for k in range(1, 5):
                    if k * d1 <= 12:
                        p2die[k * d1] += 1.0 / 36.0
            else:
                p2die[d1] += 1.0 / 36.0
                p2die[d2] += 1.0 / 36.0
                p2die[d1 + d2] += 1.0 / 36.0

    raw = np.zeros((K_ANA, N_NODES, N_NODES), dtype=np.float64)
    raw[0] = np.eye(N_NODES)
    for i in range(1, 26):
        for d in range(1, 7):
            if i - d >= 1:
                raw[1, i, i - d] += 1.0 / 6.0
    for i in range(0, 25):
        for d in range(1, 7):
            if i + d <= 24:
                raw[2, i, i + d] += 1.0 / 6.0
    for i in range(1, 26):
        for d in range(1, 13):
            if i - d >= 1:
                raw[3, i, i - d] += p2die[d]
    for i in range(0, 25):
        for d in range(1, 13):
            if i + d <= 24:
                raw[4, i, i + d] += p2die[d]
    A1 = np.zeros((N_NODES, N_NODES), dtype=np.float64)
    for i in range(1, 25):
        if i > 1:
            A1[i, i - 1] = 1.0
            raw[5, i, i - 1] = 1.0
        if i < 24:
            A1[i, i + 1] = 1.0
            raw[5, i, i + 1] = 1.0
    for i in range(1, 25):
        if i - 2 >= 1:
            raw[6, i, i - 2] += 0.5
        if i + 2 <= 24:
            raw[6, i, i + 2] += 0.5
        if i - 6 >= 1:
            raw[6, i, i - 6] += 1.0
        if i + 6 <= 24:
            raw[6, i, i + 6] += 1.0

    deg = A1.sum(axis=1)
    M_neum = np.diag(0.5 + deg) - A1
    M_dir  = np.diag(np.full(N_NODES, 2.5)) - A1
    M_afm  = np.eye(N_NODES) + 0.25 * A1
    raw[7] = np.linalg.inv(M_neum)
    raw[8] = np.linalg.inv(M_dir)
    raw[9] = np.linalg.inv(M_afm)
    for p in range(1, 7):
        raw[10, 0, p] = 1.0 / 6.0
        raw[10, p, 0] = 1.0 / 6.0
        raw[10, 25, 25 - p] = 1.0 / 6.0
        raw[10, 25 - p, 25] = 1.0 / 6.0

    # Softmax-gauge row centering + unit RMS
    raw -= raw.mean(axis=2, keepdims=True)
    rms = np.sqrt(np.maximum(1e-24, (raw ** 2).mean(axis=(1, 2), keepdims=True)))
    raw /= rms

    # Exact Lowdin S^-1/2 via symmetric eigendecomposition (matches Jacobi S^-1/2 identically!)
    flat = raw.reshape(K_ANA, -1)
    S = (flat @ flat.T) / float(N_NODES * N_NODES)
    evals, evecs = np.linalg.eigh(S)
    Smh = evecs @ np.diag(1.0 / np.sqrt(np.maximum(1e-12, evals))) @ evecs.T
    ana = (Smh @ flat).reshape(K_ANA, N_NODES, N_NODES)
    ortho_err = np.max(np.abs((ana.reshape(K_ANA, -1) @ ana.reshape(K_ANA, -1).T) / (N_NODES * N_NODES) - np.eye(K_ANA)))
    assert ortho_err < 1e-10, f"Lowdin ortho err too high: {ortho_err}"

    # Regions & canonical slots (exact match to InitBgGeoTables)
    reg_sq = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
        [13, 14, 15, 16, 17, 18],
        [19, 20, 21, 22, 23, 24],
        [0, 25],
        [4, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21],
    ]
    reg_sl = [
        [0, 0, 1, 1, 2, 2],
        [3, 3, 3, 4, 4, 4],
        [4, 4, 4, 3, 3, 3],
        [5, 5, 6, 6, 6, 6],
        [7, 7],
        [1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6],
    ]

    # V-Cycle prolongation matrix P_vc[26, 6, 8] (exact weights for each node & channel!)
    vc_mat = np.zeros((N_NODES, 6, N_VC), dtype=np.float32)
    for i in range(N_NODES):
        own = 4
        if 1 <= i <= 6: own = 0
        elif 7 <= i <= 12: own = 1
        elif 13 <= i <= 18: own = 2
        elif 19 <= i <= 24: own = 3
        vc_mat[i, 0, own] = 1.0
        if own == 0:   vc_mat[i, 1, 1] = 1.0
        elif own == 1: vc_mat[i, 1, 0] = 0.5; vc_mat[i, 1, 2] = 0.5
        elif own == 2: vc_mat[i, 1, 1] = 0.5; vc_mat[i, 1, 3] = 0.5
        elif own == 3: vc_mat[i, 1, 2] = 1.0
        else:          vc_mat[i, 1, 0] = 0.5; vc_mat[i, 1, 3] = 0.5
        enemy_h = 3 if ((1 <= i <= 12) or i == 25) else 0
        vc_mat[i, 2, enemy_h] = 0.5
        vc_mat[i, 2, 5] = 0.5
        vc_mat[i, 3, 4] = 1.0
        vc_mat[i, 4, 6] = 1.0
        vc_mat[i, 5, 7] = 1.0

    # Restriction membership sparse matrix: R_mem[6, 8, 26] -> weight = 1/len if (sq, slot) in reg r
    reg_mem = np.zeros((N_REGS, N_SLOTS, N_NODES), dtype=np.float32)
    for r in range(N_REGS):
        inv_l = 1.0 / len(reg_sq[r])
        for sq, sl in zip(reg_sq[r], reg_sl[r]):
            reg_mem[r, sl, sq] += inv_l

    return ana.astype(np.float32), vc_mat, reg_mem


# -----------------------------------------------------------------------------
# Exact Native-S^2 Spinor Math Primitives (MPS-Optimized: Zero torch.cross, Zero Copies!)
# -----------------------------------------------------------------------------
def cross3(a, b):
    return torch.stack([
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ], dim=-1)


def rot3_fwd(v, s):
    # v: [..., 3], s: [..., 3]
    d = 2.0 / (1.0 + (v * v).sum(dim=-1, keepdim=True))
    a = cross3(v, s)
    b = cross3(v, a)
    return s + d * (a + b)


def cayley_rot3x3(v):
    # v: [..., 3] -> R: [..., 3, 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    d = 2.0 / (1.0 + vx*vx + vy*vy + vz*vz)
    r0 = torch.stack([1.0 - d*(vy*vy + vz*vz), d*(vx*vy - vz),          d*(vx*vz + vy)], dim=-1)
    r1 = torch.stack([d*(vx*vy + vz),          1.0 - d*(vx*vx + vz*vz), d*(vy*vz - vx)], dim=-1)
    r2 = torch.stack([d*(vx*vz - vy),          d*(vy*vz + vx),          1.0 - d*(vx*vx + vy*vy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def s2_llg_fwd(s_in, B, c_om, gam):
    # s_in, B: [..., 3]; c_om, gam broadcastable to [..., 1]
    inv_u2 = 1.0 / (U_MAX_S2 * U_MAX_S2)
    b2 = (B * B).sum(dim=-1, keepdim=True)
    alpha = c_om * torch.rsqrt(1.0 + (c_om * c_om) * b2 * inv_u2)
    sr = rot3_fwd(alpha * B, s_in)
    sig = 0.5 * gam * torch.rsqrt(1.0 + b2)
    p = sig * B
    p2 = (p * p).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p2
    ps = (p * sr).sum(dim=-1, keepdim=True)
    c1 = p0 * p0 - p2
    c2 = 2.0 * (ps + p0)
    inv_den = 1.0 / ((p0 * p0 + p2) + 2.0 * p0 * ps)
    return (c1 * sr + c2 * p) * inv_den


def build_mqk(abw, ang):
    # abw: [H, 5], ang: [H, 2] -> M: [H, 3, 3]
    a, b, wx, wy, wz = abw[:, 0], abw[:, 1], abw[:, 2], abw[:, 3], abw[:, 4]
    st, ct = torch.sin(ang[:, 0]), torch.cos(ang[:, 0])
    sp, cp = torch.sin(ang[:, 1]), torch.cos(ang[:, 1])
    nx, ny, nz = st * cp, st * sp, ct
    row0 = torch.stack([a + b*nx*nx, b*nx*ny - wz, b*nx*nz + wy], dim=-1)
    row1 = torch.stack([b*ny*nx + wz, a + b*ny*ny, b*ny*nz - wx], dim=-1)
    row2 = torch.stack([b*nz*nx - wy, b*nz*ny + wx, a + b*nz*nz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class Cirno9bgNet(nn.Module):
    def __init__(self, K1=1, K2=2, Km=2):
        super().__init__()
        self.K1, self.K2, self.Km = K1, K2, Km
        ana, vc_mat, reg_mem = build_bg_geo_tables()
        self.register_buffer("ana26", torch.from_numpy(ana))      # [11, 26, 26]
        self.register_buffer("vc_mat", torch.from_numpy(vc_mat))  # [26, 6, 8]
        self.register_buffer("reg_mem", torch.from_numpy(reg_mem))# [6, 8, 26]

        # Exact ordered parameter registry matching CirnoSpec::Build(1) v14 byte-for-byte!
        self.span_meta = []  # list of (attr_name, decay, is_mat)

        def reg_p(name, shape, decay, is_mat):
            p = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
            self.register_parameter(name, p)
            self.span_meta.append((name, decay, is_mat and len(shape) == 2 and shape[0] >= 2 and shape[1] >= 2))

        reg_p("pos_emb", (N_NODES, D), True, True)
        reg_p("hopf_w",  (K_HOPF, D),  True, True)

        # v14: Single weight-tied Micro PDE block shared across Stage 0 (K1) and Stage 1 (K2)!
        px = "b0_"
        reg_p(px + "mqk_abw", (H, 5), True, False)
        reg_p(px + "mqk_ang", (H, 2), False, False)
        reg_p(px + "v_scale", (H,),   False, False)
        reg_p(px + "r_V",     (H, 3), True,  False)
        reg_p(px + "U_e",     (H, K_ANA),   False, True)
        reg_p(px + "U_pq",    (H, N_NODES), False, True)
        reg_p(px + "U_pk",    (H, N_NODES), False, True)
        reg_p(px + "w_gauge", (H, K_GAUGE), False, False)
        reg_p(px + "beta",    (H,),   False, False)
        reg_p(px + "omega_a", (H,),   False, False)
        reg_p(px + "gamma_a", (H,),   False, False)
        reg_p(px + "P_in",    (R_AX, 2 * D), True, True)
        reg_p(px + "W_up",    (D_HID, R_AX), True, True)
        reg_p(px + "b_up",    (D_HID,),      False, False)
        reg_p(px + "W_dn",    (R_AX, D_HID), True, True)
        reg_p(px + "b_dn",    (R_AX,),       False, False)
        reg_p(px + "Q_out",   (D, R_AX),     True, True)
        reg_p(px + "b_out",   (D,),          False, False)
        reg_p(px + "omega_m", (H,),          False, False)
        reg_p(px + "gamma_m", (H,),          False, False)

        reg_p("V_rot",    (N_SLOTS, H, 3),     True, False)
        reg_p("V_rot_vc", (N_VC_UNTIED, H, 3), True, False)
        reg_p("w_vc",     (H, 6),              False, False)
        reg_p("omega_vc", (H,),                False, False)
        reg_p("gamma_vc", (H,),                False, False)

        reg_p("m_type_bias", (N_REGS, D),      True, True)
        reg_p("m_mqk_abw",   (H, 5),           True, False)
        reg_p("m_mqk_ang",   (H, 2),           False, False)
        reg_p("m_v_scale",   (H,),             False, False)
        reg_p("m_r_V",       (H, 3),           True, False)
        reg_p("m_E_bias",    (N_REGS * N_REGS,), True, False)
        reg_p("m_E_U",       (H, EM_RANK),     True, True)
        reg_p("m_E_V",       (EM_RANK, N_REGS * N_REGS), True, True)
        reg_p("m_beta",      (H,),             False, False)
        reg_p("m_omega_a",   (H,),             False, False)
        reg_p("m_gamma_a",   (H,),             False, False)
        reg_p("m_P_in",      (R_AX_M, 2 * D),  True, True)
        reg_p("m_P_phi",     (R_AX_M, K_PHASE),True, True)
        reg_p("m_W_up",      (D_HID_M, R_AX_M),True, True)
        reg_p("m_b_up",      (D_HID_M,),       False, False)
        reg_p("m_W_dn",      (R_AX_M, D_HID_M),True, True)
        reg_p("m_b_dn",      (R_AX_M,),        False, False)
        reg_p("m_Q_out",     (D, R_AX_M),      True, True)
        reg_p("m_b_out",     (D,),             False, False)
        reg_p("m_omega_m",   (H,),             False, False)
        reg_p("m_gamma_m",   (H,),             False, False)

        # v13: Shared High-Rank Readout (R_ro = 9 -> 6,414 params, 2.25x cubeful rank!)
        reg_p("V_ro",   (R_RO, VAL_FEAT), True, True)
        reg_p("W_fg",   (R_RO, K_PHASE),  True, True)
        reg_p("W_fb",   (R_RO, K_PHASE),  True, True)
        reg_p("W_plin", (6, R_RO),        True, True)
        reg_p("W_pres", (6, R_RO),        True, True)
        reg_p("W_pphi", (6, K_PHASE),     True, True)
        reg_p("b_p",    (6,),             False, False)
        reg_p("W_clin", (4, R_RO),        True, True)
        reg_p("W_cres", (4, R_RO),        True, True)
        reg_p("W_cphi", (4, K_PHASE),     True, True)
        reg_p("b_c",    (4,),             False, False)

        # v13: Built-in Ultra-Fast CirnoScreenV2 Reply Screener (176 -> 10 -> 3 = 1,803 params!)
        reg_p("S_w1",   (SCR_HID, SCR_IN),  True, True)
        reg_p("S_b1",   (SCR_HID,),         False, False)
        reg_p("S_w2",   (SCR_OUT, SCR_HID), True, True)
        reg_p("S_b2",   (SCR_OUT,),         False, False)

        self.total_params = sum(getattr(self, nm).numel() for nm, _, _ in self.span_meta)
        assert self.total_params == 31741, f"Expected 31741 params, got {self.total_params}"
        self._init_physics()

    @torch.no_grad()
    def _init_physics(self, seed=20261226):
        g = torch.Generator().manual_seed(seed)
        def gn(shape, sd): return torch.randn(shape, generator=g) * sd
        # Position embedding on S^2 equator/poles
        pe = torch.zeros(N_NODES, H, 3)
        for i in range(N_NODES):
            for h in range(H):
                ang = 6.2831853 * (i / 26.0 + 0.13 * h)
                pe[i, h, 0] = 0.6 * math.cos(ang)
                pe[i, h, 1] = 0.6 * math.sin(ang)
                pe[i, h, 2] = 0.4 * (i / 12.5 - 1.0)
        self.pos_emb.copy_(pe.reshape(N_NODES, D) + gn((N_NODES, D), 0.08))
        self.hopf_w.copy_(gn((K_HOPF, D), 0.18 / math.sqrt(K_HOPF)))

        for st in range(1):
            px = f"b{st}_"
            abw = gn((H, 5), 0.10)
            abw[:, 0] = 0.5 + gn((H,), 0.10)
            abw[:, 1] = gn((H,), 0.15)
            getattr(self, px + "mqk_abw").copy_(abw)
            ang = torch.stack([0.5 + 2.0 * torch.arange(H) / H, 0.7 * torch.arange(H)], dim=-1)
            getattr(self, px + "mqk_ang").copy_(ang)
            getattr(self, px + "v_scale").fill_(0.6)
            getattr(self, px + "r_V").copy_(gn((H, 3), 0.15))
            getattr(self, px + "U_e").copy_(gn((H, K_ANA), 0.15))
            getattr(self, px + "U_pq").copy_(gn((H, N_NODES), 0.08))
            getattr(self, px + "U_pk").copy_(gn((H, N_NODES), 0.08))
            getattr(self, px + "w_gauge").copy_(gn((H, K_GAUGE), 0.12))
            getattr(self, px + "beta").fill_(-1.5)
            getattr(self, px + "omega_a").fill_(-0.3)
            getattr(self, px + "gamma_a").fill_(-0.4)
            getattr(self, px + "omega_m").fill_(-0.3)
            getattr(self, px + "gamma_m").fill_(-0.4)
            getattr(self, px + "P_in").copy_(gn((R_AX, 2 * D), 0.5 * math.sqrt(2.0 / (2 * D))))
            getattr(self, px + "W_up").copy_(gn((D_HID, R_AX), 0.7 * math.sqrt(2.0 / R_AX)))
            getattr(self, px + "W_dn").copy_(gn((R_AX, D_HID), 0.5 * math.sqrt(2.0 / D_HID)))
            getattr(self, px + "Q_out").copy_(gn((D, R_AX), 0.05 / math.sqrt(R_AX)))

        self.V_rot.copy_(gn((N_SLOTS, H, 3), 0.12))
        self.V_rot_vc.copy_(gn((N_VC_UNTIED, H, 3), 0.12))
        self.w_vc.copy_(gn((H, 6), 0.20))
        self.omega_vc.fill_(-0.5)
        self.gamma_vc.fill_(-0.5)

        tb = gn((N_REGS, H, 3), 0.05)
        tb[:, :, 2] += 0.35
        self.m_type_bias.copy_(tb.reshape(N_REGS, D))
        mabw = gn((H, 5), 0.10); mabw[:, 0] = 0.5 + gn((H,), 0.10)
        self.m_mqk_abw.copy_(mabw)
        self.m_mqk_ang.copy_(torch.stack([0.6 + 1.8 * torch.arange(H) / H, 0.9 * torch.arange(H)], dim=-1))
        self.m_v_scale.fill_(0.6)
        self.m_r_V.copy_(gn((H, 3), 0.15))
        self.m_E_U.copy_(gn((H, EM_RANK), 0.15))
        self.m_E_V.copy_(gn((EM_RANK, 36), 0.15))
        self.m_beta.fill_(-1.2)
        self.m_omega_a.fill_(-0.3); self.m_gamma_a.fill_(-0.4)
        self.m_omega_m.fill_(-0.3); self.m_gamma_m.fill_(-0.4)
        self.m_P_in.copy_(gn((R_AX_M, 2 * D), 0.08))
        self.m_P_phi.copy_(gn((R_AX_M, K_PHASE), 0.15))
        self.m_W_up.copy_(gn((D_HID_M, R_AX_M), 0.25))
        self.m_W_dn.copy_(gn((R_AX_M, D_HID_M), 0.15))
        self.m_Q_out.copy_(gn((D, R_AX_M), 0.05 / math.sqrt(R_AX_M)))

        sd_vp = 0.5 / math.sqrt(VAL_FEAT)
        self.V_ro.copy_(gn((R_RO, VAL_FEAT), sd_vp))
        self.W_fg.copy_(gn((R_RO, K_PHASE), 0.08))
        self.W_fb.copy_(gn((R_RO, K_PHASE), 0.08))
        self.W_plin.copy_(gn((6, R_RO), 0.22))
        self.W_pres.copy_(gn((6, R_RO), 0.14))
        self.W_pphi.copy_(gn((6, K_PHASE), 0.12))
        self.W_clin.copy_(gn((4, R_RO), 0.06))
        self.W_cres.copy_(gn((4, R_RO), 0.04))
        self.W_cphi.copy_(gn((4, K_PHASE), 0.04))
        self.S_w1.copy_(gn((SCR_HID, SCR_IN), 0.15))
        self.S_b1.zero_()
        self.S_w2.copy_(gn((SCR_OUT, SCR_HID), 0.15))
        self.S_b2.zero_()

    def save_c9bg(self, path):
        flat = np.concatenate([getattr(self, nm).detach().cpu().float().numpy().ravel()
                               for nm, _, _ in self.span_meta]).astype(np.float32)
        assert flat.size == 31741
        meta = CKPT_VER | ((self.K1 & 0xFF) << 8) | ((self.K2 & 0xFF) << 16) | ((self.Km & 0xFF) << 24)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(struct.pack("<4I", CKPT_MAGIC, 1, flat.size, meta))
            f.write(flat.tobytes())
        os.replace(tmp, path)

    @torch.no_grad()
    def load_c9bg(self, path):
        with open(path, "rb") as f:
            magic, spec_id, n_params, meta = struct.unpack("<4I", f.read(16))
            assert magic == CKPT_MAGIC and spec_id == 1
            ver = meta & 0xFF
            flat = np.frombuffer(f.read(n_params * 4), dtype=np.float32).copy()
        if ver == CKPT_VER and n_params == 31741:
            off = 0
            for nm, _, _ in self.span_meta:
                p = getattr(self, nm)
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.device))
                off += n
        elif ver == 13 and n_params == 31825:
            # Seamless v13 (31,825p) -> v14 (31,741p, full-tied R_ro=18, phi48) warm-start!
            dev = self.pos_emb.device
            off = 0
            def take(shape):
                nonlocal off
                sz = int(np.prod(shape))
                t = torch.from_numpy(flat[off:off + sz].reshape(shape)).to(dev)
                off += sz
                return t
            self.pos_emb.copy_(take((N_NODES, D)))
            self.hopf_w.copy_(take((K_HOPF, D)))
            blk_shapes = [
                ("mqk_abw", (H, 5)), ("mqk_ang", (H, 2)), ("v_scale", (H,)), ("r_V", (H, 3)),
                ("U_e", (H, K_ANA)), ("U_pq", (H, N_NODES)), ("U_pk", (H, N_NODES)), ("w_gauge", (H, K_GAUGE)),
                ("beta", (H,)), ("omega_a", (H,)), ("gamma_a", (H,)),
                ("P_in", (R_AX, 2 * D)), ("W_up", (D_HID, R_AX)), ("b_up", (D_HID,)),
                ("W_dn", (R_AX, D_HID)), ("b_dn", (R_AX,)), ("Q_out", (D, R_AX)), ("b_out", (D,)),
                ("omega_m", (H,)), ("gamma_m", (H,)),
            ]
            for _, shp in blk_shapes:
                take(shp)  # discard v13 b0
            for nm, shp in blk_shapes:
                getattr(self, "b0_" + nm).copy_(take(shp))
            for nm in ["V_rot", "V_rot_vc", "w_vc", "omega_vc", "gamma_vc",
                       "m_type_bias", "m_mqk_abw", "m_mqk_ang", "m_v_scale", "m_r_V",
                       "m_E_bias", "m_E_U", "m_E_V", "m_beta", "m_omega_a", "m_gamma_a", "m_P_in"]:
                p = getattr(self, nm)
                p.copy_(take(p.shape))
            self.m_P_phi[:, :32].copy_(take((R_AX_M, 32)))
            self.m_P_phi[:, 32:].zero_()
            for nm in ["m_W_up", "m_b_up", "m_W_dn", "m_b_dn", "m_Q_out", "m_b_out", "m_omega_m", "m_gamma_m"]:
                p = getattr(self, nm)
                p.copy_(take(p.shape))
            self.V_ro[:9].copy_(take((9, VAL_FEAT)))
            self.W_fg[:9, :32].copy_(take((9, 32))); self.W_fg[:9, 32:].zero_()
            self.W_fb[:9, :32].copy_(take((9, 32))); self.W_fb[:9, 32:].zero_()
            self.W_plin[:, :9].copy_(take((6, 9)));  self.W_plin[:, 9:].mul_(0.10)
            self.W_pres[:, :9].copy_(take((6, 9)));  self.W_pres[:, 9:].mul_(0.10)
            self.W_pphi[:, :32].copy_(take((6, 32))); self.W_pphi[:, 32:].zero_()
            self.b_p.copy_(take((6,)))
            self.W_clin[:, :9].copy_(take((4, 9)));  self.W_clin[:, 9:].mul_(0.10)
            self.W_cres[:, :9].copy_(take((4, 9)));  self.W_cres[:, 9:].mul_(0.10)
            self.W_cphi[:, :32].copy_(take((4, 32))); self.W_cphi[:, 32:].zero_()
            self.b_c.copy_(take((4,)))
            for nm in ["S_w1", "S_b1", "S_w2", "S_b2"]:
                p = getattr(self, nm)
                p.copy_(take(p.shape))
            assert off == 31825, f"Unexpected v13 offset {off}"
            print(f"  Migrated C9BG v13 (31,825p) -> v14 (31,741p): tied b0<-b1 + R_ro=18 + phi48 warm-started!", flush=True)
        else:
            raise RuntimeError(f"Unsupported C9BG checkpoint ver={ver}, n_params={n_params}")

    def _run_stage(self, Scur, S0_flat, gcode, st_idx, n_ticks):
        # Scur: [B, H, 26, 3] head-major (zero-copy matmul!); S0_flat: [B, 26, D]
        B = Scur.shape[0]
        px = "b0_"  # v14: full weight-tied Micro PDE block across Stage 0 & Stage 1!
        M = build_mqk(getattr(self, px + "mqk_abw"), getattr(self, px + "mqk_ang"))  # [H, 3, 3]
        MT = M.transpose(-1, -2).unsqueeze(0)                                        # [1, H, 3, 3]
        Vmat = getattr(self, px + "v_scale").view(H, 1, 1) * cayley_rot3x3(getattr(self, px + "r_V")) # [H, 3, 3]
        VT = Vmat.transpose(-1, -2).unsqueeze(0)                                     # [1, H, 3, 3]

        beta = (0.1 + 9.9 * torch.sigmoid(getattr(self, px + "beta"))).view(1, H, 1, 1)
        com_a = (0.5 * F.softplus(getattr(self, px + "omega_a"))).view(1, H, 1, 1)
        gam_a = (0.8 * torch.sigmoid(getattr(self, px + "gamma_a"))).view(1, H, 1, 1)
        com_m = (0.5 * F.softplus(getattr(self, px + "omega_m"))).view(1, H, 1, 1)
        gam_m = (0.8 * torch.sigmoid(getattr(self, px + "gamma_m"))).view(1, H, 1, 1)

        Ue  = getattr(self, px + "U_e")   # [H, 11]
        Upq = getattr(self, px + "U_pq")  # [H, 26]
        Upk = getattr(self, px + "U_pk")  # [H, 26]
        Efull = torch.matmul(Ue, self.ana26.reshape(K_ANA, -1)).reshape(H, N_NODES, N_NODES) + Upq.unsqueeze(2) * Upk.unsqueeze(1)
        wg4 = torch.cat([torch.zeros(H, 1, device=Scur.device, dtype=Scur.dtype),
                         getattr(self, px + "w_gauge")], dim=1) # [H, 4]
        E_dyn = Efull.unsqueeze(0) + wg4.T[gcode].permute(0, 3, 1, 2)

        Pin = getattr(self, px + "P_in")
        Pin_mid, Pin_s0 = Pin[:, :D], Pin[:, D:]
        W_up, b_up = getattr(self, px + "W_up"), getattr(self, px + "b_up")
        W_dn, b_dn = getattr(self, px + "W_dn"), getattr(self, px + "b_dn")
        Q_out, b_out = getattr(self, px + "Q_out"), getattr(self, px + "b_out")

        ax_s0 = F.linear(S0_flat, Pin_s0)

        for _ in range(n_ticks):
            # Pure batched matmuls in head-major [B, H, 26, 3]!
            Q = torch.matmul(Scur, MT)                              # [B, H, 26, 3]
            logits = beta * torch.matmul(Q, Scur.transpose(-1, -2)) + E_dyn # [B, H, 26, 26]
            A = torch.softmax(logits, dim=-1)
            u = torch.matmul(A, Scur)                               # [B, H, 26, 3]
            Ba = torch.matmul(u, VT)                                # [B, H, 26, 3]
            Smid = s2_llg_fwd(Scur, Ba, com_a, gam_a)               # [B, H, 26, 3]

            # Axial Reaction MLP
            Smid_flat = Smid.permute(0, 2, 1, 3).reshape(B, N_NODES, D)
            ax = F.linear(Smid_flat, Pin_mid) + ax_s0
            hid = F.silu(F.linear(ax, W_up, b_up))
            dn = ax + F.linear(hid, W_dn, b_dn)
            Bm = F.linear(dn, Q_out, b_out).reshape(B, N_NODES, H, 3).permute(0, 2, 1, 3)
            Scur = s2_llg_fwd(Smid, Bm, com_m, gam_m)
        return Scur

    def _kadanoff_restrict(self, Scur, vrot_8):
        # Scur: [B, H, 26, 3], vrot_8: [8, H, 3] -> M_6: [B, H, 6, 3]
        # Linear linearity trick: pool per-(reg, slot) FIRST (tiny 48x26 matmul!), THEN rotate!
        B = Scur.shape[0]
        # S_rs[B, H, 6*8, 3] = reg_mem[48, 26] @ Scur[B, H, 26, 3]
        S_rs = torch.matmul(self.reg_mem.reshape(N_REGS * N_SLOTS, N_NODES), Scur).reshape(B, H, N_REGS, N_SLOTS, 3)
        R = cayley_rot3x3(vrot_8).permute(1, 0, 3, 2) # [H, 8, 3_in, 3_out]
        # [B, H, 6, 8, 1, 3] @ [1, H, 1, 8, 3, 3] -> sum over 8 slots -> [B, H, 6, 3]
        return torch.einsum("bhrsc,hscd->bhrd", S_rs, R)

    def forward(self, df, gcode, phi, omask, blot_w, return_zval=False, detach_jan=False):
        B = df.shape[0]
        # 1. S^2 Embedding -> head-major Scur[B, H, 26, 3]
        e = (self.pos_emb.unsqueeze(0) + torch.matmul(df, self.hopf_w)).reshape(B, N_NODES, H, 3)
        S0_nh = e * torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-12)
        S0_flat = S0_nh.reshape(B, N_NODES, D)
        Scur = S0_nh.permute(0, 2, 1, 3).contiguous() # [B, H, 26, 3]

        Scur = self._run_stage(Scur, S0_flat, gcode, 0, self.K1)

        # 2. Kadanoff Multigrid V-Cycle (26 -> 8 -> 26)
        if self.K1 > 0 and self.K2 > 0:
            vrot_all = torch.cat([self.V_rot_vc, self.V_rot[N_VC_UNTIED:]], dim=0) # [8, H, 3]
            M_6 = self._kadanoff_restrict(Scur, vrot_all)                           # [B, H, 6, 3]
            M_bl = torch.matmul(blot_w.view(B, 1, 1, N_NODES), Scur)                # [B, H, 1, 3]
            M_gl = Scur.mean(dim=2, keepdim=True)                                   # [B, H, 1, 3]
            M_vc = torch.cat([M_6, M_bl, M_gl], dim=2)                              # [B, H, 8, 3]
            # W_prol[H, 26, 8] = sum_k w_vc[H, k] * vc_mat[26, k, 8]
            W_prol = torch.einsum("hk,ikr->hir", self.w_vc, self.vc_mat)            # [H, 26, 8]
            B_vc = torch.matmul(W_prol.unsqueeze(0), M_vc)                          # [B, H, 26, 3]
            com_vc = (0.5 * F.softplus(self.omega_vc)).view(1, H, 1, 1)
            gam_vc = (0.8 * torch.sigmoid(self.gamma_vc)).view(1, H, 1, 1)
            Scur = s2_llg_fwd(Scur, B_vc, com_vc, gam_vc)

        Scur = self._run_stage(Scur, S0_flat, gcode, 1, self.K2)

        # 3. Final Kadanoff Restriction (26 -> 6 regions) + M_glb + M_norm
        M_glb = Scur.mean(dim=2).reshape(B, D)                                      # [B, 72]
        M_raw_h = self._kadanoff_restrict(Scur, self.V_rot)                         # [B, H, 6, 3]

        # Pre-macro spin coherence norms (4 head groups x 4 quadrants R0..R3 -> 16)
        nrm4 = torch.sqrt((M_raw_h[:, :, :4, :] ** 2).sum(dim=-1) + 1e-8)          # [B, 24, 4]
        M_norm = nrm4.reshape(B, 4, 6, 4).mean(dim=2).reshape(B, 16)

        # 4. 6-Region Front Macro-Spinor PDE (Km ticks, head-major [B, H, 6, 3]!)
        tb_h = self.m_type_bias.reshape(N_REGS, H, 3).permute(1, 0, 2).unsqueeze(0) # [1, H, 6, 3]
        x0 = M_raw_h + tb_h
        M0 = x0 * torch.rsqrt((x0 * x0).sum(dim=-1, keepdim=True) + 1e-12)
        M0_flat = M0.permute(0, 2, 1, 3).reshape(B, N_REGS, D)
        Mcur = M0

        MmT = build_mqk(self.m_mqk_abw, self.m_mqk_ang).transpose(-1, -2).unsqueeze(0)
        mVT = (self.m_v_scale.view(H, 1, 1) * cayley_rot3x3(self.m_r_V)).transpose(-1, -2).unsqueeze(0)
        m_beta = (0.1 + 9.9 * torch.sigmoid(self.m_beta)).view(1, H, 1, 1)
        m_coma = (0.5 * F.softplus(self.m_omega_a)).view(1, H, 1, 1)
        m_gama = (0.8 * torch.sigmoid(self.m_gamma_a)).view(1, H, 1, 1)
        m_comm = (0.5 * F.softplus(self.m_omega_m)).view(1, H, 1, 1)
        m_gamm = (0.8 * torch.sigmoid(self.m_gamma_m)).view(1, H, 1, 1)
        Emac = (self.m_E_bias.view(1, 36) + torch.matmul(self.m_E_U, self.m_E_V)).view(1, H, N_REGS, N_REGS)

        ax_phi = F.linear(phi, self.m_P_phi).unsqueeze(1)
        mPin_mid, mPin_m0 = self.m_P_in[:, :D], self.m_P_in[:, D:]
        ax_m0 = F.linear(M0_flat, mPin_m0) + ax_phi

        for _ in range(self.Km):
            Qm = torch.matmul(Mcur, MmT)
            lg = m_beta * torch.matmul(Qm, Mcur.transpose(-1, -2)) + Emac
            Am = torch.softmax(lg, dim=-1)
            um = torch.matmul(Am, Mcur)
            Ba = torch.matmul(um, mVT)
            Mmid = s2_llg_fwd(Mcur, Ba, m_coma, m_gama)

            Mmid_flat = Mmid.permute(0, 2, 1, 3).reshape(B, N_REGS, D)
            ax = F.linear(Mmid_flat, mPin_mid) + ax_m0
            hid = F.silu(F.linear(ax, self.m_W_up, self.m_b_up))
            dn = ax + F.linear(hid, self.m_W_dn, self.m_b_dn)
            Bm = F.linear(dn, self.m_Q_out, self.m_b_out).reshape(B, N_REGS, H, 3).permute(0, 2, 1, 3)
            Mcur = s2_llg_fwd(Mmid, Bm, m_comm, m_gamm)

        # 5. v13 Shared High-Rank Readout (R_ro = 9 shared FiLM features -> 6 probs + 4 cubeful residuals)
        Mflat = Mcur.permute(0, 2, 1, 3).reshape(B, N_REGS, D)
        q4 = Mflat[:, :4, :]
        q_std = torch.sqrt(((q4 - q4.mean(dim=1, keepdim=True)) ** 2).mean(dim=1) + 1e-6)
        zval = torch.cat([Mflat.reshape(B, N_REGS * D), M_glb, q_std, M_norm], dim=-1) # [B, 592]

        u_ro = F.linear(zval, self.V_ro)
        fg_ro = F.linear(phi, self.W_fg)
        fb_ro = F.linear(phi, self.W_fb)
        h_ro = F.silu((1.0 + torch.tanh(fg_ro)) * u_ro + fb_ro)
        lg6 = F.linear(u_ro, self.W_plin) + F.linear(h_ro, self.W_pres) + F.linear(phi, self.W_pphi) + self.b_p
        craw = F.linear(u_ro, self.W_clin) + F.linear(h_ro, self.W_cres) + F.linear(phi, self.W_cphi) + self.b_c

        # Masked 6-outcome softmax
        lg6_m = lg6.masked_fill(omask < 0.5, -1e9)
        p6 = torch.softmax(lg6_m, dim=-1) * omask
        p6 = p6 / p6.sum(dim=-1, keepdim=True).clamp(min=1e-30)

        pw = p6[:, 0] + p6[:, 1] + p6[:, 2]
        pgw = p6[:, 0] + p6[:, 1]
        pbw = p6[:, 0]
        pgl = p6[:, 4] + p6[:, 5]
        pbl = p6[:, 5]
        eq_cl = (2.0 * pw - 1.0) + (pgw - pgl) + (pbw - pbl)

        # v12: Zero-parameter closed-form Janowski baseline (x = 0.68) + bounded volatility vig residual
        pw_c = pw.clamp(1e-6, 1.0 - 1e-6)
        pl_c = 1.0 - pw_c
        ow = pl_c
        W = 1.0 + (pgl + pbl) / pl_c
        L = 1.0 + (pgw + pbw) / pw_c
        eq_cl_opp = (2.0 * ow - 1.0) + (pgl - pgw) + (pbl - pbw)
        eq_jac_opp = 2.0 * ow - 1.0
        a = (L - 0.5) / (L + 1.0)
        b = (W - 0.5) / (W + 1.0)
        CP = (1.0 - b) / (1.0 - a * b).clamp(min=1e-4)
        TP = a * CP
        lin_c = -1.0 + 2.0 * (ow - TP) / (CP - TP).clamp(min=1e-4)
        ones = torch.ones_like(ow)
        live0 = torch.where(ow >= CP, torch.maximum(ones, eq_cl_opp),
                torch.where(ow <= TP, torch.minimum(-ones, eq_cl_opp), lin_c))
        live1 = torch.where(ow >= CP, ones, torch.where(ow <= TP, -ones, lin_c))
        live2 = torch.where(ow <= TP, torch.minimum(-ones, eq_cl_opp),
                            W - ((1.0 - ow) / (1.0 - TP).clamp(min=1e-4)) * (1.0 + W))
        live3 = torch.where(ow >= CP, torch.maximum(ones, eq_cl_opp),
                            -L + (ow / CP.clamp(min=1e-4)) * (1.0 + L))
        nd_c0 = 0.32 * eq_cl_opp + 0.68 * live0
        nd_c1 = 0.32 * eq_jac_opp + 0.68 * live1
        nd_c2 = 0.32 * eq_cl_opp + 0.68 * live2
        nd_c3 = 0.32 * eq_cl_opp + 0.68 * live3
        dt_cap = torch.minimum(2.0 * nd_c2, ones)
        J4 = torch.stack([-torch.maximum(nd_c0, dt_cap), -torch.maximum(nd_c1, dt_cap),
                          -nd_c2, -torch.maximum(nd_c3, dt_cap)], dim=-1)
        cf4 = (J4.detach() if detach_jan else J4) + 0.75 * torch.tanh(craw)
        if return_zval:
            return p6, eq_cl, cf4, zval, J4
        return p6, eq_cl, cf4


# -----------------------------------------------------------------------------
# Exact Mars v4 MP-2S(p=1/4, rms_graft) + WSD 1 - sqrt(q) Optimizer
# -----------------------------------------------------------------------------
class Mp2sOptimizer:
    """Exact port of Gate-3 verified Mars v4 MP-2S(p=1/4, rms_graft) from src/mp2s_optimizer.h."""
    def __init__(self, model: Cirno9bgNet, max_dim=160, rms_mult=0.25, mat_lr_mult=1.40,
                 refresh_every=10, mu_mom=0.90, beta2=0.999, beta_cov=0.95, lam_min=0.05):
        self.model = model
        self.max_dim = max_dim
        self.rms_mult = rms_mult
        self.mat_lr_mult = mat_lr_mult
        self.refresh_every = refresh_every
        self.mu_mom = mu_mom
        self.beta2 = beta2
        self.beta_cov = beta_cov
        self.lam_min = lam_min
        self.step_num = 0
        self.spans = []
        off = 0
        for nm, dec, is_mat in model.span_meta:
            if nm.startswith("S_"):
                continue  # CirnoScreenV2 is trained cleanly in Phase S from .c9d boards!
            p = getattr(model, nm)
            n = p.numel()
            st = {"nm": nm, "off": off, "n": n, "shape": tuple(p.shape), "decay": dec, "is_mat": is_mat, "steps": 0}
            if is_mat:
                r, c = p.shape
                st["use_L"] = (r <= max_dim)
                st["use_R"] = (c <= max_dim)
                st["M_ema"] = torch.zeros((r, c), dtype=torch.float64)
                if st["use_L"]:
                    st["L_ema"] = torch.eye(r, dtype=torch.float64)
                    st["Z_L"]   = torch.eye(r, dtype=torch.float64)
                    st["P4_L"]  = torch.eye(r, dtype=torch.float64)
                if st["use_R"]:
                    st["R_ema"] = torch.eye(c, dtype=torch.float64)
                    st["Z_R"]   = torch.eye(c, dtype=torch.float64)
                    st["P4_R"]  = torch.eye(c, dtype=torch.float64)
            self.spans.append(st)
            off += n
        self.n_params = off
        self.m_flat = torch.zeros(self.n_params, dtype=torch.float32)
        self.v_flat = torch.zeros(self.n_params, dtype=torch.float32)

    @staticmethod
    def _ns_inv_sqrt_step(A, P):
        d = A.shape[0]
        S = P.T @ (A @ P)
        inf_n = float(S.abs().sum(dim=1).max().item())
        frob_b = 1.0 + float(torch.norm(S - torch.eye(d, dtype=torch.float64), p="fro").item())
        tr = max(1e-12, float(torch.trace(S).item()))
        alpha = max(1e-12, min(inf_n, frob_b, tr))
        s_fac = min(1.0, 2.0 / alpha)
        scale = 0.5 * math.sqrt(s_fac)
        return scale * (P @ (3.0 * torch.eye(d, dtype=torch.float64) - s_fac * S))

    @classmethod
    def _refresh_p4(cls, C_ema, Z, P4, d, n_eff, lam_min, iters):
        tr = float(torch.trace(C_ema).item())
        inv_tr = (d / tr) if tr > 1e-20 else 1.0
        lam_mp = max(lam_min, min(0.50, math.sqrt(d / max(1.0, n_eff))))
        C_sym = 0.5 * (C_ema + C_ema.T) * inv_tr
        C_hat = (1.0 - lam_mp) * C_sym + lam_mp * torch.eye(d, dtype=torch.float64)
        for _ in range(iters):
            Z = cls._ns_inv_sqrt_step(C_hat, Z)
            Z = 0.5 * (Z + Z.T)
        Y = 0.5 * (C_hat @ Z + (C_hat @ Z).T)
        for _ in range(iters):
            P4 = cls._ns_inv_sqrt_step(Y, P4)
        return Z, P4

    @staticmethod
    def _polar_ns5(M_in):
        fnorm = float(torch.norm(M_in, p="fro").item())
        if fnorm < 1e-7:
            return torch.zeros_like(M_in)
        X = M_in / (fnorm + 1e-7)
        tall = X.shape[0] > X.shape[1]
        if tall:
            X = X.T
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(5):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        return X.T if tall else X

    @torch.no_grad()
    def step(self, lr, wd, grad_clip=1.0):
        self.step_num += 1
        dev = self.model.pos_emb.device
        # Single GPU -> CPU transfer for all 31,938 gradients
        g_flat = torch.cat([
            (getattr(self.model, s["nm"]).grad if getattr(self.model, s["nm"]).grad is not None
             else torch.zeros(s["n"], device=dev)).reshape(-1)
            for s in self.spans
        ]).cpu()

        gnrm = float(torch.norm(g_flat).item())
        if not math.isfinite(gnrm):
            return
        if gnrm > grad_clip:
            g_flat.mul_(grad_clip / gnrm)

        bc1 = 1.0 - (self.mu_mom ** self.step_num)
        bc2 = 1.0 - (self.beta2 ** self.step_num)
        self.m_flat.mul_(self.mu_mom).add_(g_flat, alpha=1.0 - self.mu_mom)
        self.v_flat.mul_(self.beta2).addcmul_(g_flat, g_flat, value=1.0 - self.beta2)
        upd_flat = (self.m_flat / bc1) / (torch.sqrt(self.v_flat / bc2) + 1e-8)

        refresh = (self.step_num == 1) or (self.step_num % self.refresh_every == 0)
        eta_mat = lr * self.mat_lr_mult

        for s in self.spans:
            if not s["is_mat"]:
                continue
            s["steps"] += 1
            o, n, (m, k) = s["off"], s["n"], s["shape"]
            Gm = g_flat[o:o + n].view(m, k).to(torch.float64)
            g_f2 = float((Gm * Gm).sum().item())
            s["M_ema"].mul_(self.mu_mom).add_(Gm, alpha=1.0 - self.mu_mom)
            M_nes = self.mu_mom * s["M_ema"] + (1.0 - self.mu_mom) * Gm

            bc = 0.0 if s["steps"] == 1 else self.beta_cov
            if g_f2 > 1e-24:
                if s["use_L"]:
                    s["L_ema"].mul_(bc).add_(Gm @ Gm.T, alpha=(1.0 - bc) * (m / g_f2))
                if s["use_R"]:
                    s["R_ema"].mul_(bc).add_(Gm.T @ Gm, alpha=(1.0 - bc) * (k / g_f2))

            if refresh:
                n_eff = min(float(s["steps"]), 1.0 / max(1e-6, 1.0 - self.beta_cov)) * float(max(m, k))
                iters = 6 if s["steps"] <= self.refresh_every else 2
                if s["use_L"]:
                    s["Z_L"], s["P4_L"] = self._refresh_p4(s["L_ema"], s["Z_L"], s["P4_L"], m, n_eff, self.lam_min, iters)
                if s["use_R"]:
                    s["Z_R"], s["P4_R"] = self._refresh_p4(s["R_ema"], s["Z_R"], s["P4_R"], k, n_eff, self.lam_min, iters)

            M_tilde = M_nes
            if s["use_L"]: M_tilde = s["P4_L"].T @ M_tilde
            if s["use_R"]: M_tilde = M_tilde @ s["P4_R"]
            U_pol = self._polar_ns5(M_tilde)
            pol_f = float(torch.norm(U_pol, p="fro").item())
            if pol_f < 1e-12:
                upd_flat[o:o + n] = 0.0
                continue
            U_mp = U_pol
            if s["use_L"]: U_mp = s["P4_L"] @ U_mp
            if s["use_R"]: U_mp = U_mp @ s["P4_R"].T
            ump_f = float(torch.norm(U_mp, p="fro").item())
            if ump_f < 1e-12 or not math.isfinite(ump_f):
                upd_flat[o:o + n] = 0.0
                continue
            # Exact Mars v4 Frobenius RMS grafting: step_scale / lr applied directly to U_mp
            scale_over_lr = (eta_mat / max(lr, 1e-12)) * self.rms_mult * math.sqrt(float(max(m, k))) * (pol_f / ump_f)
            # Divide by sqrt(m*k) normalization: Wait -> match mp2s_optimizer.h line 404 verbatim!
            # In mp2s_optimizer.h: step_scale = eta_mat * rms_mult * sqrt(max(m,n)) * (pol_fnorm / ump_fnorm)
            # Wait: check ||step_scale * U_mp||_F = eta_mat * rms_mult * sqrt(max(m,n)) * pol_fnorm
            # Since pol_fnorm = sqrt(min(m,n)), ||Delta W||_F = eta_mat * rms_mult * sqrt(m*n)
            # -> RMS(Delta W) = eta_mat * rms_mult! EXACT!
            # Divide by sqrt(m*k) is ALREADY built into U_mp/ump_f * pol_f! (since pol_f = sqrt(min(m,k)) and ||U_mp/ump_f||_F = 1)
            upd_flat[o:o + n] = (U_mp * scale_over_lr).to(torch.float32).reshape(-1)

        # Single CPU -> GPU upload for all 31,938 updates!
        upd_dev = upd_flat.to(dev)
        for s in self.spans:
            p = getattr(self.model, s["nm"])
            if p.grad is None:
                continue
            if s["decay"]:
                p.mul_(1.0 - lr * wd)
            p.add_(upd_dev[s["off"]:s["off"] + s["n"]].view(s["shape"]), alpha=-lr)


def wsd_lr(prog, lr_max, lr_min, warmup=0.05, quench=0.75):
    if prog < warmup:
        return lr_max * max(1e-3, prog / warmup)
    if prog < quench:
        return lr_max
    q = min(1.0, max(0.0, (prog - quench) / (1.0 - quench)))
    return lr_min + (lr_max - lr_min) * (1.0 - math.sqrt(q))


# -----------------------------------------------------------------------------
# Zero-Overhead .l0bin Loader (Transparently Reads Both v1 phi[32] & v2 phi[48]!)
# -----------------------------------------------------------------------------
def compute_phi_extra16(boards):
    """Exact 16 zero-redundancy bounded [-1, 1] Backgammon invariants matching C++/Metal/CUDA bit-for-bit!"""
    N = boards.shape[0]
    pts = boards[:, 1:25].astype(np.int32)
    my_bar = boards[:, 25].astype(np.int32)
    op_bar = boards[:, 0].astype(np.int32)
    my_c = np.maximum(pts, 0)
    op_c = np.maximum(-pts, 0)
    my_on = my_c.sum(axis=1) + my_bar
    op_on = op_c.sum(axis=1) + op_bar
    idx = np.arange(1, 25, dtype=np.int32)[None, :]
    my_pips = (my_c * idx).sum(axis=1) + my_bar * 25
    op_pips = (op_c * (25 - idx)).sum(axis=1) + op_bar * 25

    def keith_side(c_home, pips_f):
        k = pips_f.astype(np.float32).copy()
        k += np.maximum(0, c_home[:, 0] - 1) * 2.0
        k += np.maximum(0, c_home[:, 1] - 1) * 1.0
        k += np.maximum(0, c_home[:, 2] - 3) * 1.0
        k += (c_home[:, 3] == 0).astype(np.float32) * 1.0
        k += (c_home[:, 4] == 0).astype(np.float32) * 1.0
        k += (c_home[:, 5] == 0).astype(np.float32) * 1.0
        return k

    k_my = keith_side(my_c[:, 0:6], my_pips)
    k_op = keith_side(op_c[:, 23:17:-1], op_pips)

    my_out_h = my_c[:, 6:].sum(axis=1) + my_bar
    op_out_h = op_c[:, :18].sum(axis=1) + op_bar

    q_my = (np.arange(24, dtype=np.int32) // 6)[None, :]
    q_op = ((23 - np.arange(24, dtype=np.int32)) // 6)[None, :]
    my_xov = (my_c * q_my).sum(axis=1) + my_bar * 4
    op_xov = (op_c * q_op).sum(axis=1) + op_bar * 4

    my_max = np.where(my_bar > 0, 25, np.where(my_c > 0, idx, 0).max(axis=1))
    op_min = np.where(op_bar > 0, 0, np.where(op_c > 0, idx, 25).min(axis=1))

    h_idx = np.arange(1, 7, dtype=np.int32)[None, :]
    my_gaps = ((my_c[:, 0:6] == 0) & (h_idx < my_max[:, None])).sum(axis=1)
    oh_idx = np.arange(19, 25, dtype=np.int32)[None, :]
    op_gaps = ((op_c[:, 18:24] == 0) & (oh_idx > op_min[:, None])).sum(axis=1)

    my_made = (my_c >= 2)
    op_made = (op_c >= 2)
    op_p_front = np.zeros(N, dtype=np.int32)
    cur = np.zeros(N, dtype=np.int32)
    for p in range(24):
        cur = np.where(op_made[:, p], cur + 1, 0)
        op_p_front = np.where(cur >= 3, np.maximum(op_p_front, p + 1), op_p_front)
    my_trapped = ((my_c * (idx > op_p_front[:, None])).sum(axis=1) + my_bar) * (op_p_front > 0)

    my_p_front = np.full(N, 25, dtype=np.int32)
    cur = np.zeros(N, dtype=np.int32)
    for p in range(23, -1, -1):
        cur = np.where(my_made[:, p], cur + 1, 0)
        my_p_front = np.where(cur >= 3, np.minimum(my_p_front, p + 1), my_p_front)
    op_trapped = ((op_c * (idx < my_p_front[:, None])).sum(axis=1) + op_bar) * (my_p_front < 25)

    my_in_op_h = my_c[:, 18:24].sum(axis=1) + my_bar
    op_in_my_h = op_c[:, 0:6].sum(axis=1) + op_bar
    my_blots = (pts == 1).sum(axis=1)
    op_blots = (pts == -1).sum(axis=1)

    ex = np.zeros((N, 16), dtype=np.float32)
    ex[:, 0]  = np.clip((op_pips - my_pips) / np.sqrt(my_pips + op_pips + 4.0) * 0.2, -1.0, 1.0)
    ex[:, 1]  = np.clip((k_op - k_my) / np.sqrt(k_my + k_op + 4.0) * 0.2, -1.0, 1.0)
    ex[:, 2]  = np.where((my_on & 1) == 1, 1.0, -1.0)
    ex[:, 3]  = np.where((op_on & 1) == 1, 1.0, -1.0)
    ex[:, 4]  = my_out_h / 15.0
    ex[:, 5]  = op_out_h / 15.0
    ex[:, 6]  = np.clip(my_xov / 30.0, 0.0, 1.0)
    ex[:, 7]  = np.clip(op_xov / 30.0, 0.0, 1.0)
    ex[:, 8]  = my_gaps / 6.0
    ex[:, 9]  = op_gaps / 6.0
    ex[:, 10] = np.clip(my_trapped * 0.2, 0.0, 1.0)
    ex[:, 11] = np.clip(op_trapped * 0.2, 0.0, 1.0)
    ex[:, 12] = np.clip(my_in_op_h * 0.2, 0.0, 1.0)
    ex[:, 13] = np.clip(op_in_my_h * 0.2, 0.0, 1.0)
    ex[:, 14] = np.clip(my_blots * 0.2, 0.0, 1.0)
    ex[:, 15] = np.clip(op_blots * 0.2, 0.0, 1.0)
    return ex


def _make_l0_dtype(pdim):
    return np.dtype([
        ("df",        np.float32, (N_NODES, K_HOPF)),
        ("gmask_lo",  np.uint32,  (N_NODES,)),
        ("gmask_hi",  np.uint32,  (N_NODES,)),
        ("phi",       np.float32, (pdim,)),
        ("omask",     np.uint8,   (6,)),
        ("has_cf",    np.uint8),
        ("pad0",      np.uint8),
        ("blot_mask", np.uint32),
        ("probs5",    np.float32, (5,)),
        ("t6",        np.float32, (6,)),
        ("t_eq",      np.float32),
        ("cf",        np.float32, (4,)),
        ("weight",    np.float32),
    ], align=False)

L0_DTYPE_V1 = _make_l0_dtype(32)
L0_DTYPE    = _make_l0_dtype(K_PHASE)


def load_l0bin(paths):
    if isinstance(paths, str):
        paths = [paths]
    arrs = []
    for path in paths:
        with open(path, "rb") as f:
            magic, ver, cnt, rec_sz = struct.unpack("<4I", f.read(16))
            assert magic == L0_MAGIC, f"Bad magic in {path}: {hex(magic)}"
            if rec_sz == L0_DTYPE.itemsize:
                arr = np.frombuffer(f.read(cnt * rec_sz), dtype=L0_DTYPE).copy()
            elif rec_sz == L0_DTYPE_V1.itemsize:
                a1 = np.frombuffer(f.read(cnt * rec_sz), dtype=L0_DTYPE_V1)
                c9d_path = path.replace(".l0bin", ".c9d")
                c9d = load_c9d(c9d_path)
                assert len(c9d) == cnt, f"Count mismatch {path} ({cnt}) vs {c9d_path} ({len(c9d)})"
                arr = np.empty(cnt, dtype=L0_DTYPE)
                for fn in L0_DTYPE.names:
                    if fn == "phi":
                        arr["phi"][:, :32] = a1["phi"]
                        arr["phi"][:, 32:] = compute_phi_extra16(c9d["board"])
                    else:
                        arr[fn] = a1[fn]
            else:
                raise RuntimeError(f"Unsupported l0bin record size {rec_sz} in {path}")
            arrs.append(arr)
    return np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]


def unpack_batch(arr, idx, device):
    sub = arr[idx]
    B = len(sub)
    df = torch.from_numpy(sub["df"]).to(device)
    phi = torch.from_numpy(sub["phi"]).to(device)
    omask = torch.from_numpy(sub["omask"].astype(np.float32)).to(device)
    t6 = torch.from_numpy(sub["t6"]).to(device)
    t_eq = torch.from_numpy(sub["t_eq"]).to(device)
    t_cf = torch.from_numpy(sub["cf"]).to(device)
    has_cf = torch.from_numpy(sub["has_cf"].astype(np.float32)).to(device)
    weight = torch.from_numpy(sub["weight"]).to(device)

    # Unpack 2-bit dice-gauge masks gcode[B, 26, 26] vectorized in numpy!
    lo = sub["gmask_lo"][:, :, None] # [B, 26, 1]
    hi = sub["gmask_hi"][:, :, None]
    j_lo = np.arange(0, 16, dtype=np.uint32)[None, None, :] * 2
    j_hi = np.arange(0, 10, dtype=np.uint32)[None, None, :] * 2
    gc_lo = (lo >> j_lo) & 3
    gc_hi = (hi >> j_hi) & 3
    gcode = np.concatenate([gc_lo, gc_hi], axis=2).astype(np.int64)
    gcode_t = torch.from_numpy(gcode).to(device)

    # Unpack blot weights blot_w[B, 26]
    bm = sub["blot_mask"][:, None]
    pts = np.arange(N_NODES, dtype=np.uint32)[None, :]
    is_bl = (((bm >> pts) & 1) & ((pts >= 1) & (pts <= 24))).astype(np.float32)
    cnt = is_bl.sum(axis=1, keepdims=True)
    blot_w = np.where(cnt > 0, is_bl / np.maximum(cnt, 1.0), 0.0).astype(np.float32)
    blot_w_t = torch.from_numpy(blot_w).to(device)

    return df, gcode_t, phi, omask, blot_w_t, t6, t_eq, t_cf, has_cf, weight


def compute_loss(p6, eq_cl, cf4, omask, t6, t_eq, t_cf, has_cf, weight,
                 lam_eq=2.0, lam_cf=2.0, live_boost=1.0, n_pairs_in_batch=0, lam_delta=0.0,
                 cf_state_w=(0.04, 0.22, 0.37, 0.37)):
    ce = -(t6 * omask * torch.log(p6.clamp(min=1e-12))).sum(dim=-1)
    l_eq = (eq_cl - t_eq) ** 2
    # Explicit gammon probability calibration (prevents pw vs pgw cancellation in cubeless equity!)
    pgw = p6[:, 0] + p6[:, 1]; t_gw = t6[:, 0] + t6[:, 1]
    pgl = p6[:, 4] + p6[:, 5]; t_gl = t6[:, 4] + t6[:, 5]
    l_gam = (pgw - t_gw) ** 2 + (pgl - t_gl) ** 2
    cw_vec = torch.tensor(cf_state_w, device=cf4.device, dtype=cf4.dtype)
    cf_err = (((cf4 - t_cf) ** 2) * cw_vec).sum(dim=-1)
    # Cross-state cube-vig & double/take margin consistency (sharpens double/redouble/take thresholds!)
    vig_own = ((cf4[:, 2] - cf4[:, 3]) - (t_cf[:, 2] - t_cf[:, 3])) ** 2
    vig_dbl = ((cf4[:, 1] - cf4[:, 2]) - (t_cf[:, 1] - t_cf[:, 2])) ** 2
    cf_err = cf_err + 0.40 * vig_own + 0.25 * vig_dbl
    if live_boost > 1.0:
        is_live = ((t_cf[:, 1].abs() < 1.15) | ((t_cf[:, 2] - t_cf[:, 3]).abs() > 0.12)).float()
        cf_wt = 1.0 + (live_boost - 1.0) * is_live
        l_cf = has_cf * cf_wt * cf_err
    else:
        l_cf = has_cf * cf_err
    base = (weight * (ce + lam_eq * l_eq + 0.50 * l_gam + lam_cf * l_cf)).mean()
    if n_pairs_in_batch > 0 and lam_delta > 0.0:
        # First 2*n_pairs_in_batch rows are consecutive sibling pairs (2*k, 2*k+1)!
        m = 2 * n_pairs_in_batch
        p_a, p_b = cf4[0:m:2], cf4[1:m:2]
        t_a, t_b = t_cf[0:m:2], t_cf[1:m:2]
        w_p = weight[0:m:2]
        d_pred = p_a - p_b
        d_targ = t_a - t_b
        l_delta = (w_p * (((d_pred - d_targ) ** 2) * cw_vec).sum(dim=-1)).mean()
        # Also sharpen cubeless sibling ranking directly on p6/eq_cl!
        l_eq_delta = (w_p * (((eq_cl[0:m:2] - eq_cl[1:m:2]) - (t_eq[0:m:2] - t_eq[1:m:2])) ** 2)).mean()
        return base + lam_delta * (l_delta + 0.25 * l_eq_delta)
    return base


def warmstart_cube_head(model, tr_arr, pair_arr, val_arr, device, lam_delta=12.0, live_boost=1.8, epochs=24):
    """Phase A: Frozen-backbone warm-start of v13 shared R_ro=9 readout cubeful head."""
    print("Phase A: Caching frozen-backbone embeddings for v13 R_ro=9 cubeful head warm-start...", flush=True)
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(20261227)
    n_s = min(len(tr_arr), 160000)
    sub_s = tr_arr[rng.choice(len(tr_arr), n_s, replace=False)]

    @torch.no_grad()
    def cache_arr(arr):
        N = len(arr)
        zv = torch.empty((N, VAL_FEAT), dtype=torch.float32)
        ph = torch.empty((N, K_PHASE), dtype=torch.float32)
        j4 = torch.empty((N, 4), dtype=torch.float32)
        tc = torch.empty((N, 4), dtype=torch.float32)
        wt = torch.empty((N,), dtype=torch.float32)
        for i in range(0, N, 1024):
            idx = np.arange(i, min(N, i + 1024))
            df, gc, phi, om, bw, _, _, t_cf, _, w = unpack_batch(arr, idx, device)
            _, _, _, zval, J4 = model(df, gc, phi, om, bw, return_zval=True)
            b = df.shape[0]
            zv[i:i+b] = zval.cpu(); ph[i:i+b] = phi.cpu()
            j4[i:i+b] = J4.cpu();   tc[i:i+b] = t_cf.cpu(); wt[i:i+b] = w.cpu()
        return zv.to(device), ph.to(device), j4.to(device), tc.to(device), wt.to(device)

    s_z, s_p, s_j, s_t, s_w = cache_arr(sub_s)
    v_z, v_p, v_j, v_t, _   = cache_arr(val_arr)
    has_p = (pair_arr is not None and len(pair_arr) >= 2)
    if has_p:
        p_z, p_p, p_j, p_t, p_w = cache_arr(pair_arr)
    print(f"  Cached {n_s:,} singles + {len(pair_arr)//2 if has_p else 0:,} pairs in {time.time()-t0:.1f}s", flush=True)

    # Warm-start cubeful output linear weights on frozen shared u_ro/h_ro features!
    with torch.no_grad():
        g = torch.Generator().manual_seed(20261227)
        model.W_clin.copy_(torch.randn(model.W_clin.shape, generator=g).mul_(0.04).to(device))
        model.W_cres.copy_(torch.randn(model.W_cres.shape, generator=g).mul_(0.03).to(device))
        model.W_cphi.copy_(torch.randn(model.W_cphi.shape, generator=g).mul_(0.03).to(device))
        model.b_c.zero_()

    # Precompute frozen u_ro, h_ro once for ultra-fast Phase A!
    @torch.no_grad()
    def make_uh(zv, ph):
        u = F.linear(zv, model.V_ro)
        fg = F.linear(ph, model.W_fg)
        fb = F.linear(ph, model.W_fb)
        h = F.silu((1.0 + torch.tanh(fg)) * u + fb)
        return u, h

    s_u, s_h = make_uh(s_z, s_p)
    v_u, v_h = make_uh(v_z, v_p)
    if has_p:
        p_u, p_h = make_uh(p_z, p_p)

    cube_params = [model.W_clin, model.W_cres, model.W_cphi, model.b_c]
    opt = torch.optim.AdamW(cube_params, lr=6e-3, weight_decay=1e-3)
    cw_vec = torch.tensor([0.05, 0.25, 0.35, 0.35], device=device, dtype=torch.float32)

    def fwd_cube(u, h, ph, j4):
        craw = F.linear(u, model.W_clin) + F.linear(h, model.W_cres) + F.linear(ph, model.W_cphi) + model.b_c
        return j4 + 0.75 * torch.tanh(craw)

    n_pairs_tot = (len(pair_arr) // 2) if has_p else 0
    for ep in range(epochs):
        perm = torch.randperm(n_s, device=device)
        lr = 6e-3 * (1.0 - math.sqrt((ep + 1) / (epochs + 1.0))) + 1e-4
        for pg in opt.param_groups:
            pg["lr"] = lr
        for i in range(0, n_s, 1024):
            idx = perm[i:i+1024]
            opt.zero_grad()
            pred = fwd_cube(s_u[idx], s_h[idx], s_p[idx], s_j[idx])
            is_live = ((s_t[idx, 1].abs() < 1.15) | ((s_t[idx, 2] - s_t[idx, 3]).abs() > 0.12)).float()
            cw = s_w[idx] * (1.0 + (live_boost - 1.0) * is_live)
            loss = (cw * (((pred - s_t[idx]) ** 2) * cw_vec).sum(dim=-1)).mean()
            if has_p:
                pi = torch.randint(0, n_pairs_tot, (256,), device=device)
                i0, i1 = 2 * pi, 2 * pi + 1
                pa = fwd_cube(p_u[i0], p_h[i0], p_p[i0], p_j[i0])
                pb = fwd_cube(p_u[i1], p_h[i1], p_p[i1], p_j[i1])
                loss_p_abs = (p_w[i0] * 0.5 * ((((pa - p_t[i0]) ** 2) * cw_vec).sum(-1) + (((pb - p_t[i1]) ** 2) * cw_vec).sum(-1))).mean()
                loss_p_del = (p_w[i0] * ((((pa - pb) - (p_t[i0] - p_t[i1])) ** 2) * cw_vec).sum(-1)).mean()
                loss = loss + 1.5 * loss_p_abs + (lam_delta * 0.5) * loss_p_del
            loss.backward()
            opt.step()
    with torch.no_grad():
        vp = fwd_cube(v_u, v_h, v_p, v_j)
        v_mae = float((vp - v_t).abs().mean().item())
        p_del_mae = 0.0
        if has_p:
            pa = fwd_cube(p_u[0::2], p_h[0::2], p_p[0::2], p_j[0::2])
            pb = fwd_cube(p_u[1::2], p_h[1::2], p_p[1::2], p_j[1::2])
            p_del_mae = float(((pa - pb) - (p_t[0::2] - p_t[1::2])).abs().mean().item())
        print(f"  Phase A Done ({time.time()-t0:.1f}s) | Frozen-Backbone Val CF MAE={v_mae:.4f} | Pair Delta MAE={p_del_mae:.4f}", flush=True)
    model.train()


C9D_DTYPE = np.dtype([
    ("board", np.int8, (26,)),
    ("pad0",  np.uint8, (2,)),
    ("probs", np.float32, (5,)),
    ("cf",    np.float32, (4,)),
    ("has_cf", np.uint8),
    ("pad1",  np.uint8, (3,)),
    ("weight", np.float32),
])

def load_c9d(paths):
    if isinstance(paths, str):
        paths = [paths]
    arrs = []
    for p in paths:
        with open(p, "rb") as f:
            magic, ver, cnt, flags = struct.unpack("<4I", f.read(16))
            assert magic == C9D_MAGIC, f"Bad c9d magic in {p}"
            arrs.append(np.frombuffer(f.read(cnt * C9D_DTYPE.itemsize), dtype=C9D_DTYPE, count=cnt))
    return np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]

def encode_screen_v2(boards):
    """Exact 176-dim CirnoScreenV2 encoding matching C++ EncodeScreenV2 bit-for-bit!"""
    N = boards.shape[0]
    X = np.zeros((N, SCR_IN), dtype=np.float32)
    pts = boards[:, 1:25].astype(np.int32)
    for p in range(24):
        v = pts[:, p]
        base = p * 6
        X[:, base + 0] = (v == 1)
        X[:, base + 1] = (v == 2)
        X[:, base + 2] = (v >= 3) * (0.75 + 0.25 * np.minimum(v - 2, 4))
        X[:, base + 3] = (v == -1)
        X[:, base + 4] = (v == -2)
        X[:, base + 5] = (v <= -3) * (0.75 + 0.25 * np.minimum(-v - 2, 4))
    my_bar = boards[:, 25].astype(np.int32)
    op_bar = boards[:, 0].astype(np.int32)
    my_on  = np.maximum(pts, 0).sum(axis=1) + my_bar
    op_on  = np.maximum(-pts, 0).sum(axis=1) + op_bar
    my_off = 15 - my_on
    op_off = 15 - op_on
    X[:, 144] = (my_bar >= 1); X[:, 145] = (my_bar >= 2); X[:, 146] = np.minimum(np.maximum(my_bar - 2, 0), 4) * 0.25
    X[:, 147] = (op_bar >= 1); X[:, 148] = (op_bar >= 2); X[:, 149] = np.minimum(np.maximum(op_bar - 2, 0), 4) * 0.25
    for k, th in enumerate([1, 3, 6, 9, 12, 14]):
        X[:, 150 + k] = (my_off >= th)
        X[:, 156 + k] = (op_off >= th)
    idx = np.arange(1, 25, dtype=np.float32)
    my_pips = (np.maximum(pts, 0) * idx).sum(axis=1) + my_bar * 25.0
    op_pips = (np.maximum(-pts, 0) * (25.0 - idx)).sum(axis=1) + op_bar * 25.0
    my_pos = np.where(pts > 0, idx, 0).max(axis=1)
    my_max = np.where(my_bar > 0, 25, my_pos)
    op_pos = np.where(pts < 0, idx, 25).min(axis=1)
    op_min = np.where(op_bar > 0, 0, op_pos)
    is_race = (my_max < op_min).astype(np.float32)
    my_blot = (pts == 1); op_occ = (pts < 0)
    op_blot = (pts == -1); my_occ = (pts > 0)
    my_dshots = np.zeros(N, dtype=np.float32)
    op_dshots = np.zeros(N, dtype=np.float32)
    my_home_hits = np.zeros(N, dtype=np.float32)
    for d in range(1, 7):
        hit_m = my_blot[:, d:] & op_occ[:, :-d]
        my_dshots += hit_m.any(axis=1)
        my_dshots += ((op_bar > 0) & my_blot[:, d - 1]) * 1.5
        # Points 1..12 (indices 0..11) hit by op_occ at p-d (indices d..11 in pts -> 0..(11-d) in hit_m)
        if 12 > d:
            my_home_hits += hit_m[:, :(12 - d)].sum(axis=1)
        hit_o = op_blot[:, :-d] & my_occ[:, d:]
        op_dshots += hit_o.any(axis=1)
        op_dshots += ((my_bar > 0) & op_blot[:, 24 - d]) * 1.5
    my_made = (pts >= 2); op_made = (pts <= -2)
    my_pr = np.zeros(N, dtype=np.int32); cur = np.zeros(N, dtype=np.int32)
    for p in range(24):
        cur = np.where(my_made[:, p], cur + 1, 0); my_pr = np.maximum(my_pr, cur)
    op_pr = np.zeros(N, dtype=np.int32); cur = np.zeros(N, dtype=np.int32)
    for p in range(24):
        cur = np.where(op_made[:, p], cur + 1, 0); op_pr = np.maximum(op_pr, cur)
    X[:, 162] = is_race
    X[:, 163] = np.clip((op_pips - my_pips) / 80.0, -2.0, 2.0)
    X[:, 164] = my_pips / 200.0
    X[:, 165] = op_pips / 200.0
    X[:, 166] = my_blot.sum(axis=1) / 6.0
    X[:, 167] = op_blot.sum(axis=1) / 6.0
    X[:, 168] = my_made[:, 0:6].sum(axis=1) / 6.0
    X[:, 169] = op_made[:, 18:24].sum(axis=1) / 6.0
    X[:, 170] = np.minimum(my_dshots, 6.0) / 6.0
    X[:, 171] = np.minimum(op_dshots, 6.0) / 6.0
    X[:, 172] = my_pr / 6.0
    X[:, 173] = op_pr / 6.0
    X[:, 174] = ((pts == 1) & (idx[None, :] > op_min[:, None])).sum(axis=1) / 5.0
    X[:, 175] = np.minimum(my_home_hits, 4.0) / 4.0
    return X

def train_screen_net(model, sing_c9d_paths, pair_c9d_paths, val_c9d_path, device, epochs=48):
    """Phase S: Train built-in 1,803-param CirnoScreenV2 (176->10->3) with pairwise sibling-move delta loss."""
    print("Phase S: Training built-in 1,803-param CirnoScreenV2 reply screener...", flush=True)
    t0 = time.time()
    s_arr = load_c9d(sing_c9d_paths)
    p_arr = load_c9d(pair_c9d_paths) if pair_c9d_paths else None
    v_arr = load_c9d(val_c9d_path)
    X_s = torch.from_numpy(encode_screen_v2(s_arr["board"])).to(device)
    Y_s = torch.from_numpy(s_arr["cf"][:, 1:4].copy()).to(device)
    X_v = torch.from_numpy(encode_screen_v2(v_arr["board"])).to(device)
    Y_v = torch.from_numpy(v_arr["cf"][:, 1:4].copy()).to(device)
    has_p = (p_arr is not None and len(p_arr) >= 2)
    if has_p:
        n_p = len(p_arr) // 2
        p_arr = p_arr[: 2 * n_p]
        X_p = torch.from_numpy(encode_screen_v2(p_arr["board"])).to(device)
        Y_p = torch.from_numpy(p_arr["cf"][:, 1:4].copy()).to(device)
        W_p = torch.from_numpy(p_arr["weight"][0::2].copy()).to(device)
    with torch.no_grad():
        g = torch.Generator().manual_seed(20261227)
        model.S_w1.copy_(torch.randn(model.S_w1.shape, generator=g).mul_(0.15).to(device))
        model.S_b1.zero_()
        model.S_w2.copy_(torch.randn(model.S_w2.shape, generator=g).mul_(0.15).to(device))
        model.S_b2.zero_()
    params = [model.S_w1, model.S_b1, model.S_w2, model.S_b2]
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cw3 = torch.tensor([0.26, 0.37, 0.37], device=device, dtype=torch.float32)

    def fwd_scr(x):
        return F.linear(F.silu(F.linear(x, model.S_w1, model.S_b1)), model.S_w2, model.S_b2)

    for ep in range(epochs):
        perm = torch.randperm(len(X_s), device=device)
        for i in range(0, len(X_s), 1024):
            idx = perm[i:i+1024]
            opt.zero_grad()
            pred = fwd_scr(X_s[idx])
            loss = (((pred - Y_s[idx]) ** 2) * cw3).sum(dim=-1).mean()
            if has_p:
                pi = torch.randint(0, n_p, (256,), device=device)
                pa = fwd_scr(X_p[2 * pi]); pb = fwd_scr(X_p[2 * pi + 1])
                ta = Y_p[2 * pi]; tb = Y_p[2 * pi + 1]
                wp = W_p[pi]
                l_del = (wp * ((((pa - pb) - (ta - tb)) ** 2) * cw3).sum(-1)).mean()
                l_abs = (wp * 0.5 * ((((pa - ta) ** 2) * cw3).sum(-1) + (((pb - tb) ** 2) * cw3).sum(-1))).mean()
                loss = loss + 12.0 * l_del + 1.0 * l_abs
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        val_mae = float((fwd_scr(X_v) - Y_v).abs().mean().item())
        rec_s = ""
        if has_p:
            pp = fwd_scr(X_p)
            d_pred = pp[0::2] - pp[1::2]; d_true = Y_p[0::2] - Y_p[1::2]
            better0 = (Y_p[0::2] > Y_p[1::2])
            gap_w = torch.where(better0, pp[1::2] - pp[0::2], pp[0::2] - pp[1::2])
            sig = (d_true.abs() > 0.015)
            g_sig = gap_w[sig]
            rec_s = (f" | PairDeltaMAE={(d_pred-d_true).abs().mean():.4f}"
                     f" | Rec@0.18={(g_sig<=0.18).float().mean()*100:.1f}%"
                     f" @0.20={(g_sig<=0.20).float().mean()*100:.1f}%"
                     f" @0.25={(g_sig<=0.25).float().mean()*100:.1f}%")
        print(f"  Phase S Done ({time.time()-t0:.1f}s) | Val CF MAE={val_mae:.4f}{rec_s}", flush=True)


@torch.no_grad()
def evaluate_val(model, val_arr, batch_size, device):
    model.eval()
    N = len(val_arr)
    mae_cl, mae_cf, mae_pw, n_cf = 0.0, 0.0, 0.0, 0.0
    for i in range(0, N, batch_size):
        idx = np.arange(i, min(N, i + batch_size))
        df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, _ = unpack_batch(val_arr, idx, device)
        p6, eq_cl, cf4 = model(df, gc, phi, om, bw)
        pw = p6[:, 0] + p6[:, 1] + p6[:, 2]
        t_pw = t6[:, 0] + t6[:, 1] + t6[:, 2]
        mae_cl += float((eq_cl - t_eq).abs().sum().item())
        mae_pw += float((pw - t_pw).abs().sum().item())
        mask_cf = has_cf > 0.5
        if mask_cf.any():
            mae_cf += float((cf4[mask_cf] - t_cf[mask_cf]).abs().mean(dim=-1).sum().item())
            n_cf += float(mask_cf.sum().item())
    model.train()
    return mae_cl / N, (mae_cf / n_cf if n_cf > 0 else 0.0), mae_pw / N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="One or more .l0bin training files")
    ap.add_argument("--pairs", nargs="*", default=[], help="Optional paired-sibling .l0bin files (consecutive 2k, 2k+1)")
    ap.add_argument("--val", required=True, help="Held-out .l0bin validation file")
    ap.add_argument("--out", required=True, help="Output C9BG v12 checkpoint path")
    ap.add_argument("--init", default="", help="Optional initial C9BG checkpoint")
    ap.add_argument("--K1", type=int, default=1, help="Stage 0 spinor PDE ticks")
    ap.add_argument("--K2", type=int, default=2, help="Stage 1 spinor PDE ticks")
    ap.add_argument("--Km", type=int, default=2, help="Macro-spinor PDE ticks")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--pair-batch", type=int, default=128, help="Sibling pairs (=2*pair_batch boards) mixed per step")
    ap.add_argument("--lr", type=float, default=4.5e-3)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.008)
    ap.add_argument("--lam-eq", type=float, default=2.5)
    ap.add_argument("--lam-cf", type=float, default=2.5)
    ap.add_argument("--lam-delta", type=float, default=12.0, help="Pairwise sibling-move cubeful delta loss weight")
    ap.add_argument("--live-boost", type=float, default=1.0, help="Upweight factor for live-cube window positions")
    ap.add_argument("--warmstart-cube", action="store_true", help="Run Phase A frozen-backbone Janowski cube-head warm-start")
    ap.add_argument("--train-screen", action="store_true", help="Run Phase S CirnoScreenV2 training from matching .c9d files")
    ap.add_argument("--detach-janowski", action="store_true", help="Stop cubeful MSE gradients from distorting p6 via Janowski slope")
    ap.add_argument("--swa-tail", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=0, help="Evaluate & log every N steps (0 = per epoch)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.device == "auto":
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    model = Cirno9bgNet(K1=args.K1, K2=args.K2, Km=args.Km).to(dev)
    if args.init:
        model.load_c9bg(args.init)
        print(f"Loaded initial checkpoint from {args.init}")

    val_arr = load_l0bin(args.val)
    if args.verify_only:
        df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, _ = unpack_batch(val_arr, np.arange(4), dev)
        with torch.no_grad():
            p6, eq_cl, cf4 = model(df, gc, phi, om, bw, detach_jan=args.detach_janowski)
        print("Verify sample 0..3 eq_cl:", eq_cl.cpu().numpy())
        print("Verify sample 0..3 cf[0]:", cf4[:, 0].cpu().numpy())
        return

    train_arr = load_l0bin(args.train)
    pair_arr = load_l0bin(args.pairs) if args.pairs else None
    n_pairs_tot = (len(pair_arr) // 2) if pair_arr is not None else 0
    if pair_arr is not None:
        pair_arr = pair_arr[: 2 * n_pairs_tot]

    if args.train_screen:
        s_c9d = [p.replace(".l0bin", ".c9d") for p in args.train]
        p_c9d = [p.replace(".l0bin", ".c9d") for p in args.pairs] if args.pairs else []
        v_c9d = args.val.replace(".l0bin", ".c9d")
        train_screen_net(model, s_c9d, p_c9d, v_c9d, dev)

    if args.warmstart_cube:
        warmstart_cube_head(model, train_arr, pair_arr, val_arr, dev,
                            lam_delta=args.lam_delta, live_boost=max(1.0, args.live_boost))

    use_pairs = (n_pairs_tot > 0 and args.pair_batch > 0)
    b_pair = min(args.pair_batch, args.batch // 2) if use_pairs else 0
    b_sing = args.batch - 2 * b_pair
    N_tr = len(train_arr)
    steps_ep = max(1, N_tr // max(1, b_sing))
    total_steps = args.epochs * steps_ep
    opt = Mp2sOptimizer(model, max_dim=160, rms_mult=0.25, mat_lr_mult=1.35, refresh_every=10)

    print("=" * 80)
    print(f"CIRNO9BG PYTORCH-{str(dev).upper()} v14 TRAINER [31,741 params | Tied Micro (K1={args.K1},K2={args.K2},Km={args.Km}) + R_ro=18 + phi48 + CirnoScreenV2]")
    print(f"  Singles={N_tr:,} ({b_sing}/st) | Pairs={n_pairs_tot:,} ({b_pair}x2/st) | Val={len(val_arr):,} | "
          f"lam_cf={args.lam_cf} lam_delta={args.lam_delta} live_boost={args.live_boost} | Steps/ep={steps_ep}")

    rng = np.random.default_rng(20261227)
    best_metric = 1e9
    swa_sum = None
    swa_cnt = 0
    gstep = 0
    swa_start_step = int(total_steps * 0.80)
    eval_every = args.eval_every if args.eval_every > 0 else steps_ep

    def record_eval(tag, avg_loss, sec_span, n_seen):
        nonlocal best_metric, swa_sum, swa_cnt
        mae_cl, mae_cf, mae_pw = evaluate_val(model, val_arr, 1024, dev)
        lr_cur = wsd_lr((gstep - 1) / max(1, total_steps - 1), args.lr, args.lr_min)
        print(f"  {tag:14s} | lr={lr_cur:.2e} | loss={avg_loss:.4f} | "
              f"val_cl_ER={mae_cl*1000:.2f}mp (PR={mae_cl*500:.2f}) | val_cf_MAE={mae_cf:.4f} | "
              f"val_pw_MAE={mae_pw:.4f} | {sec_span:.1f}s ({n_seen/max(sec_span,1e-3)/1000:.2f}K bd/s)", flush=True)
        metric = 0.6 * mae_cl + 1.4 * mae_cf if use_pairs else (mae_cl + 0.7 * mae_cf)
        if metric < best_metric:
            best_metric = metric
            model.save_c9bg(args.out + ".best")
            model.save_c9bg(args.out)

    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(N_tr)
        t_win = time.time()
        win_loss = 0.0
        win_steps = 0
        for st in range(steps_ep):
            s_idx = perm[st * b_sing : (st + 1) * b_sing]
            if use_pairs:
                p_ids = rng.integers(0, n_pairs_tot, size=b_pair)
                p_idx = np.empty(2 * b_pair, dtype=np.int64)
                p_idx[0::2] = 2 * p_ids
                p_idx[1::2] = 2 * p_ids + 1
                sub_arr = np.concatenate([pair_arr[p_idx], train_arr[s_idx]], axis=0)
                df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, wt = unpack_batch(sub_arr, np.arange(len(sub_arr)), dev)
            else:
                df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, wt = unpack_batch(train_arr, s_idx, dev)
            model.zero_grad(set_to_none=True)
            p6, eq_cl, cf4 = model(df, gc, phi, om, bw, detach_jan=args.detach_janowski)
            loss = compute_loss(p6, eq_cl, cf4, om, t6, t_eq, t_cf, has_cf, wt,
                                args.lam_eq, args.lam_cf, args.live_boost, b_pair, args.lam_delta)
            loss.backward()
            lr = wsd_lr(gstep / max(1, total_steps - 1), args.lr, args.lr_min)
            opt.step(lr, args.wd, grad_clip=1.0)
            win_loss += float(loss.item())
            win_steps += 1
            gstep += 1

            if gstep >= swa_start_step and (gstep % 120 == 0 or gstep == total_steps):
                vec = np.concatenate([getattr(model, nm).detach().cpu().float().numpy().ravel()
                                      for nm, _, _ in model.span_meta]).astype(np.float64)
                swa_sum = vec if swa_sum is None else (swa_sum + vec)
                swa_cnt += 1

            if (gstep % eval_every == 0) or (st + 1 == steps_ep):
                sec = time.time() - t_win
                record_eval(f"ep {ep:2d} s{gstep:4d}", win_loss / max(1, win_steps), sec, win_steps * args.batch)
                t_win = time.time()
                win_loss = 0.0
                win_steps = 0

    if swa_cnt > 0:
        swa_avg = (swa_sum / swa_cnt).astype(np.float32)
        with torch.no_grad():
            off = 0
            for nm, _, _ in model.span_meta:
                p = getattr(model, nm)
                n = p.numel()
                p.copy_(torch.from_numpy(swa_avg[off:off + n].reshape(p.shape)).to(dev))
                off += n
        mae_cl, mae_cf, mae_pw = evaluate_val(model, val_arr, 1024, dev)
        print(f"  SWA({swa_cnt}) Final Val | val_cl_ER={mae_cl*1000:.2f}mp (PR={mae_cl*500:.2f}) | "
              f"val_cf_MAE={mae_cf:.4f} | val_pw_MAE={mae_pw:.4f}", flush=True)
        model.save_c9bg(args.out)
        print(f"Saved SWA checkpoint -> {args.out} (and best snapshot -> {args.out}.best)", flush=True)
    else:
        model.save_c9bg(args.out)


if __name__ == "__main__":
    main()
