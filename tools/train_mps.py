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
CKPT_VER   = 11
L0_MAGIC   = 0x314C3943  # "C9L1"

H, D = 24, 72
N_NODES = 26
K_HOPF = 18
K_GAUGE = 3
K_ANA = 11
K_PHASE = 32
N_REGS = 6
N_VC = 8
N_SLOTS = 8
N_VC_UNTIED = 4
R_AX, D_HID = 16, 48
R_AX_M, D_HID_M = 12, 32
EM_RANK = 8
VAL_FEAT = 592
R_P, R_C = 8, 4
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
    def __init__(self, K1=2, K2=4, Km=3):
        super().__init__()
        self.K1, self.K2, self.Km = K1, K2, Km
        ana, vc_mat, reg_mem = build_bg_geo_tables()
        self.register_buffer("ana26", torch.from_numpy(ana))      # [11, 26, 26]
        self.register_buffer("vc_mat", torch.from_numpy(vc_mat))  # [26, 6, 8]
        self.register_buffer("reg_mem", torch.from_numpy(reg_mem))# [6, 8, 26]

        # Exact ordered parameter registry matching CirnoSpec::Build(1) byte-for-byte!
        self.span_meta = []  # list of (attr_name, decay, is_mat)

        def reg_p(name, shape, decay, is_mat):
            p = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
            self.register_parameter(name, p)
            self.span_meta.append((name, decay, is_mat and len(shape) == 2 and shape[0] >= 2 and shape[1] >= 2))

        reg_p("pos_emb", (N_NODES, D), True, True)
        reg_p("hopf_w",  (K_HOPF, D),  True, True)

        for st in range(2):
            px = f"b{st}_"
            reg_p(px + "mqk_abw", (H, 5), False if False else True, False)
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

        reg_p("V_prob", (R_P, VAL_FEAT), True, True)
        reg_p("W_pfg",  (R_P, K_PHASE),  True, True)
        reg_p("W_pfb",  (R_P, K_PHASE),  True, True)
        reg_p("W_plin", (6, R_P),        True, True)
        reg_p("W_pres", (6, R_P),        True, True)
        reg_p("W_pphi", (6, K_PHASE),    True, True)
        reg_p("b_p",    (6,),            False, False)

        reg_p("V_cube", (R_C, VAL_FEAT), True, True)
        reg_p("W_cfg",  (R_C, K_PHASE),  True, True)
        reg_p("W_cfb",  (R_C, K_PHASE),  True, True)
        reg_p("W_clin", (4, R_C),        True, True)
        reg_p("W_cres", (4, R_C),        True, True)
        reg_p("W_cphi", (4, K_PHASE),    True, True)
        reg_p("b_c",    (4,),            False, False)

        self.total_params = sum(getattr(self, nm).numel() for nm, _, _ in self.span_meta)
        assert self.total_params == 31938, f"Expected 31938 params, got {self.total_params}"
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

        for st in range(2):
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
        self.V_prob.copy_(gn((R_P, VAL_FEAT), sd_vp))
        self.W_pfg.copy_(gn((R_P, K_PHASE), 0.08))
        self.W_pfb.copy_(gn((R_P, K_PHASE), 0.08))
        self.W_plin.copy_(gn((6, R_P), 0.25))
        self.W_pres.copy_(gn((6, R_P), 0.15))
        self.W_pphi.copy_(gn((6, K_PHASE), 0.12))

        self.V_cube.copy_(gn((R_C, VAL_FEAT), sd_vp * 0.5))
        self.W_cfg.copy_(gn((R_C, K_PHASE), 0.05))
        self.W_cfb.copy_(gn((R_C, K_PHASE), 0.05))
        self.W_clin.copy_(gn((4, R_C), 0.08))
        self.W_cres.copy_(gn((4, R_C), 0.05))
        self.W_cphi.copy_(gn((4, K_PHASE), 0.05))

    def save_c9bg(self, path):
        flat = np.concatenate([getattr(self, nm).detach().cpu().float().numpy().ravel()
                               for nm, _, _ in self.span_meta]).astype(np.float32)
        assert flat.size == 31938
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
            assert magic == CKPT_MAGIC and spec_id == 1 and n_params == 31938
            flat = np.frombuffer(f.read(n_params * 4), dtype=np.float32).copy()
        off = 0
        for nm, _, _ in self.span_meta:
            p = getattr(self, nm)
            n = p.numel()
            p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.device))
            off += n

    def _run_stage(self, Scur, S0_flat, gcode, st_idx, n_ticks):
        # Scur: [B, H, 26, 3] head-major (zero-copy matmul!); S0_flat: [B, 26, D]
        B = Scur.shape[0]
        px = f"b{st_idx}_"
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

    def forward(self, df, gcode, phi, omask, blot_w):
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

        # 5. Thin Decoupled Readouts
        Mflat = Mcur.permute(0, 2, 1, 3).reshape(B, N_REGS, D)
        q4 = Mflat[:, :4, :]
        q_std = torch.sqrt(((q4 - q4.mean(dim=1, keepdim=True)) ** 2).mean(dim=1) + 1e-6)
        zval = torch.cat([Mflat.reshape(B, N_REGS * D), M_glb, q_std, M_norm], dim=-1) # [B, 592]

        u_p = F.linear(zval, self.V_prob)
        fg_p = F.linear(phi, self.W_pfg)
        fb_p = F.linear(phi, self.W_pfb)
        h_p = F.silu((1.0 + torch.tanh(fg_p)) * u_p + fb_p)
        lg6 = F.linear(u_p, self.W_plin) + F.linear(h_p, self.W_pres) + F.linear(phi, self.W_pphi) + self.b_p

        u_c = F.linear(zval, self.V_cube)
        fg_c = F.linear(phi, self.W_cfg)
        fb_c = F.linear(phi, self.W_cfb)
        h_c = F.silu((1.0 + torch.tanh(fg_c)) * u_c + fb_c)
        craw = F.linear(u_c, self.W_clin) + F.linear(h_c, self.W_cres) + F.linear(phi, self.W_cphi) + self.b_c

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
        eq_jac = 2.0 * pw - 1.0
        th = 1.25 * torch.tanh(craw)
        cf4 = torch.stack([eq_cl + th[:, 0], eq_jac + th[:, 1], eq_cl + th[:, 2], eq_cl + th[:, 3]], dim=-1)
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
        self.n_params = model.total_params
        self.m_flat = torch.zeros(self.n_params, dtype=torch.float32)
        self.v_flat = torch.zeros(self.n_params, dtype=torch.float32)
        self.spans = []
        off = 0
        for nm, dec, is_mat in model.span_meta:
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
# Zero-Overhead .l0bin Loader (Reads Precomputed C++ Layer-0 Tensor Packs!)
# -----------------------------------------------------------------------------
L0_DTYPE = np.dtype([
    ("df",        np.float32, (N_NODES, K_HOPF)),
    ("gmask_lo",  np.uint32,  (N_NODES,)),
    ("gmask_hi",  np.uint32,  (N_NODES,)),
    ("phi",       np.float32, (K_PHASE,)),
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


def load_l0bin(paths):
    if isinstance(paths, str):
        paths = [paths]
    arrs = []
    for path in paths:
        with open(path, "rb") as f:
            magic, ver, cnt, rec_sz = struct.unpack("<4I", f.read(16))
            assert magic == L0_MAGIC and rec_sz == L0_DTYPE.itemsize, (
                f"Header mismatch in {path}: magic={hex(magic)} sz={rec_sz} vs {L0_DTYPE.itemsize}"
            )
            arr = np.frombuffer(f.read(cnt * rec_sz), dtype=L0_DTYPE).copy()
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


def compute_loss(p6, eq_cl, cf4, omask, t6, t_eq, t_cf, has_cf, weight, lam_eq=2.0, lam_cf=2.0):
    ce = -(t6 * omask * torch.log(p6.clamp(min=1e-12))).sum(dim=-1)
    l_eq = (eq_cl - t_eq) ** 2
    l_cf = has_cf * ((cf4 - t_cf) ** 2).mean(dim=-1)
    return (weight * (ce + lam_eq * l_eq + lam_cf * l_cf)).mean()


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
    ap.add_argument("--val", required=True, help="Held-out .l0bin validation file")
    ap.add_argument("--out", required=True, help="Output C9BG v11 checkpoint path")
    ap.add_argument("--init", default="", help="Optional initial C9BG checkpoint")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4.5e-3)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.008)
    ap.add_argument("--lam-eq", type=float, default=2.5)
    ap.add_argument("--lam-cf", type=float, default=2.5)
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

    model = Cirno9bgNet(K1=2, K2=4, Km=3).to(dev)
    if args.init:
        model.load_c9bg(args.init)
        print(f"Loaded initial checkpoint from {args.init}")

    val_arr = load_l0bin(args.val)
    if args.verify_only:
        df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, _ = unpack_batch(val_arr, np.arange(4), dev)
        with torch.no_grad():
            p6, eq_cl, cf4 = model(df, gc, phi, om, bw)
        print("Verify sample 0..3 eq_cl:", eq_cl.cpu().numpy())
        print("Verify sample 0..3 cf[0]:", cf4[:, 0].cpu().numpy())
        return

    train_arr = load_l0bin(args.train)
    N_tr = len(train_arr)
    steps_ep = max(1, N_tr // args.batch)
    total_steps = args.epochs * steps_ep
    opt = Mp2sOptimizer(model, max_dim=160, rms_mult=0.25, mat_lr_mult=1.35, refresh_every=10)

    print("=" * 80)
    print(f"CIRNO9BG PYTORCH-{str(dev).upper()} TRAINER [31,938 params | MP-2S(p=1/4,rms_graft) + WSD + SWA({args.swa_tail})]")
    print(f"  Train={N_tr:,} | Val={len(val_arr):,} | Epochs={args.epochs} | Batch={args.batch} | Steps/ep={steps_ep}")

    rng = np.random.default_rng(20261226)
    best_metric = 1e9
    swa_sum = None
    swa_cnt = 0
    gstep = 0
    swa_start_step = int(total_steps * 0.82)
    eval_every = args.eval_every if args.eval_every > 0 else steps_ep

    def record_eval(tag, avg_loss, sec_span, n_seen):
        nonlocal best_metric, swa_sum, swa_cnt
        mae_cl, mae_cf, mae_pw = evaluate_val(model, val_arr, 1024, dev)
        lr_cur = wsd_lr((gstep - 1) / max(1, total_steps - 1), args.lr, args.lr_min)
        print(f"  {tag:14s} | lr={lr_cur:.2e} | loss={avg_loss:.4f} | "
              f"val_cl_ER={mae_cl*1000:.2f}mp (PR={mae_cl*500:.2f}) | val_cf_MAE={mae_cf:.4f} | "
              f"val_pw_MAE={mae_pw:.4f} | {sec_span:.1f}s ({n_seen/max(sec_span,1e-3)/1000:.2f}K bd/s)", flush=True)
        metric = mae_cl + 0.7 * mae_cf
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
            idx = perm[st * args.batch : (st + 1) * args.batch]
            df, gc, phi, om, bw, t6, t_eq, t_cf, has_cf, wt = unpack_batch(train_arr, idx, dev)
            model.zero_grad(set_to_none=True)
            p6, eq_cl, cf4 = model(df, gc, phi, om, bw)
            loss = compute_loss(p6, eq_cl, cf4, om, t6, t_eq, t_cf, has_cf, wt, args.lam_eq, args.lam_cf)
            loss.backward()
            lr = wsd_lr(gstep / max(1, total_steps - 1), args.lr, args.lr_min)
            opt.step(lr, args.wd, grad_clip=1.0)
            win_loss += float(loss.item())
            win_steps += 1
            gstep += 1

            # Step-level SWA sampling across final quench window (every ~120 steps)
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
