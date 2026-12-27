// =============================================================================
// Cirno9bg — Apple Silicon Metal 3.1 Runtime Engine Implementation
// Compiles embedded shader source via MTLCompilerService (zero Metal Toolchain!),
// uses MTLFunctionConstantValues, and dispatches all ticks in ONE command buffer.
// =============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <AvailabilityMacros.h>

#include "cirno9bg_metal_engine.h"
#include "cirno9bg_metal_src.inc"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace cirno9bg {

namespace {

// Must match mac/cirno9bg_metal.metal struct layouts byte-for-byte!
struct MtlBoardPack {
    int8_t b[26];
    int8_t pad[6];
};

struct MtlEvalOut {
    float probs[5];
    float cf[4];
    float cl_equity;
};
static_assert(sizeof(MtlEvalOut) == sizeof(BgEval), "MtlEvalOut must match BgEval");
static_assert(offsetof(MtlEvalOut, cf) == offsetof(BgEval, cf), "cf offset mismatch");
static_assert(offsetof(MtlEvalOut, cl_equity) == offsetof(BgEval, cl_equity), "cl_equity offset mismatch");

struct MtlGeoTables {
    int    reg_len[6];
    int    reg_sq[6][16];
    int    reg_slot[6][16];
    int    vc_idx[26][6][2];
    float  vc_wt[26][6][2];
    int8_t dice_d1[21];
    int8_t dice_d2[21];
    int8_t dice_w[21];
    int8_t pad[1];
};

struct MtlStageWeights {
    float    Mqk_log2[24][9];
    float    Vmat[24][9];
    float    Efull_log2[24][26 * 32];
    float    wg_log2[24][4];
    float    com_a[24];
    float    gam_a[24];
    float    com_m[24];
    float    gam_m[24];
    __fp16   pin_mid[16 * 72];
    __fp16   pin_s0[16 * 72];
    __fp16   W_up[48 * 16];
    __fp16   b_up[48];
    __fp16   W_dn[16 * 48];
    __fp16   b_dn[16];
    __fp16   Q_out[72 * 16];
    float    b_out[72];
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

} // namespace

struct CirnoMetalEngine::Impl {
    id<MTLDevice>               device = nil;
    id<MTLCommandQueue>         queue  = nil;
    id<MTLComputePipelineState> pso_l0 = nil;
    id<MTLComputePipelineState> pso_attn = nil;
    id<MTLComputePipelineState> pso_react = nil;
    id<MTLComputePipelineState> pso_vc = nil;
    id<MTLComputePipelineState> pso_macro = nil;

    id<MTLBuffer> buf_W = nil;
    id<MTLBuffer> buf_geo = nil;
    id<MTLBuffer> buf_boards = nil;
    id<MTLBuffer> buf_S0 = nil;
    id<MTLBuffer> buf_Scur = nil;
    id<MTLBuffer> buf_Smid = nil;
    id<MTLBuffer> buf_gmask = nil;
    id<MTLBuffer> buf_phi = nil;
    id<MTLBuffer> buf_omask = nil;
    id<MTLBuffer> buf_blot = nil;
    id<MTLBuffer> buf_out = nil;

    CirnoSpec sp{};
    int max_batch = 0;
    std::string dev_info;
    bool ready = false;
    std::vector<int> nn_idx;

    void EncodeForward(id<MTLCommandBuffer> cb, int B) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Layer-0 + S^2 Embed
        [enc setComputePipelineState:pso_l0];
        [enc setBuffer:buf_boards offset:0 atIndex:0];
        [enc setBuffer:buf_W      offset:0 atIndex:1];
        [enc setBuffer:buf_geo    offset:0 atIndex:2];
        [enc setBytes:&B          length:sizeof(int) atIndex:3];
        [enc setBuffer:buf_S0     offset:0 atIndex:4];
        [enc setBuffer:buf_Scur   offset:0 atIndex:5];
        [enc setBuffer:buf_gmask  offset:0 atIndex:6];
        [enc setBuffer:buf_phi    offset:0 atIndex:7];
        [enc setBuffer:buf_omask  offset:0 atIndex:8];
        [enc setBuffer:buf_blot   offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(NSUInteger((B + 3) / 4), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        auto encode_stage = [&](int stage, int n_ticks) {
            for (int k = 0; k < n_ticks; ++k) {
                [enc setComputePipelineState:pso_attn];
                [enc setBuffer:buf_Scur  offset:0 atIndex:0];
                [enc setBuffer:buf_gmask offset:0 atIndex:1];
                [enc setBuffer:buf_W     offset:0 atIndex:2];
                [enc setBytes:&stage     length:sizeof(int) atIndex:3];
                [enc setBytes:&B         length:sizeof(int) atIndex:4];
                [enc setBuffer:buf_Smid  offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(B), 3, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_react];
                [enc setBuffer:buf_Smid  offset:0 atIndex:0];
                [enc setBuffer:buf_S0    offset:0 atIndex:1];
                [enc setBuffer:buf_W     offset:0 atIndex:2];
                [enc setBytes:&stage     length:sizeof(int) atIndex:3];
                [enc setBytes:&B         length:sizeof(int) atIndex:4];
                [enc setBuffer:buf_Scur  offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(B), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };

        encode_stage(0, sp.K1);

        if (sp.K1 > 0 && sp.K2 > 0) {
            [enc setComputePipelineState:pso_vc];
            [enc setBuffer:buf_Scur  offset:0 atIndex:0];
            [enc setBuffer:buf_blot  offset:0 atIndex:1];
            [enc setBuffer:buf_W     offset:0 atIndex:2];
            [enc setBuffer:buf_geo   offset:0 atIndex:3];
            [enc setBytes:&B         length:sizeof(int) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(B), 3, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        encode_stage(1, sp.K2);

        // 5. Fused Macro + Readout
        [enc setComputePipelineState:pso_macro];
        [enc setBuffer:buf_Scur  offset:0 atIndex:0];
        [enc setBuffer:buf_phi   offset:0 atIndex:1];
        [enc setBuffer:buf_omask offset:0 atIndex:2];
        [enc setBuffer:buf_W     offset:0 atIndex:3];
        [enc setBuffer:buf_geo   offset:0 atIndex:4];
        [enc setBytes:&B         length:sizeof(int) atIndex:5];
        [enc setBuffer:buf_out   offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NSUInteger(B), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        [enc endEncoding];
    }
};

CirnoMetalEngine::CirnoMetalEngine() : impl_(new Impl()) {}
CirnoMetalEngine::~CirnoMetalEngine() { delete impl_; }

bool CirnoMetalEngine::IsReady() const { return impl_ && impl_->ready; }
std::string CirnoMetalEngine::DeviceInfo() const { return impl_ ? impl_->dev_info : ""; }

bool CirnoMetalEngine::Init(const CirnoSpec& sp, const std::vector<float>& P, int max_batch) {
    @autoreleasepool {
        InitBgGeoTables();
        impl_->ready = false;
        impl_->sp = sp;
        impl_->max_batch = max_batch;

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            std::fprintf(stderr, "Metal error: MTLCreateSystemDefaultDevice() returned nil.\n");
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        char info_buf[256];
        std::snprintf(info_buf, sizeof(info_buf), "%s (maxTGMem=%lu B, unified=%d)",
                      [[impl_->device name] UTF8String],
                      (unsigned long)[impl_->device maxThreadgroupMemoryLength],
                      [impl_->device hasUnifiedMemory] ? 1 : 0);
        impl_->dev_info = info_buf;

        // Runtime shader compile via MTLCompilerService (zero Metal Toolchain required!)
        NSString* src = [[NSString alloc] initWithBytes:cirno9bg_metal_metal
                                                 length:cirno9bg_metal_metal_len
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = YES;
#endif
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal shader compile error:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
        int fc_km = sp.Km;
        [fcv setConstantValue:&fc_km type:MTLDataTypeInt atIndex:0];

        auto make_pso = [&](NSString* name, bool use_fc) -> id<MTLComputePipelineState> {
            NSError* ferr = nil;
            id<MTLFunction> fn = use_fc
                ? [lib newFunctionWithName:name constantValues:fcv error:&ferr]
                : [lib newFunctionWithName:name];
            if (!fn) {
                std::fprintf(stderr, "Metal function %s missing: %s\n",
                             [name UTF8String], ferr ? [[ferr localizedDescription] UTF8String] : "");
                return nil;
            }
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&ferr];
            if (!pso) {
                std::fprintf(stderr, "Metal PSO %s failed: %s\n",
                             [name UTF8String], ferr ? [[ferr localizedDescription] UTF8String] : "");
            }
            return pso;
        };

        impl_->pso_l0    = make_pso(@"k_cirno_l0_embed_mtl", false);
        impl_->pso_attn  = make_pso(@"k_cirno_attn_mtl", false);
        impl_->pso_react = make_pso(@"k_cirno_react_llg_mtl", false);
        impl_->pso_vc    = make_pso(@"k_cirno_vcycle_mtl", false);
        impl_->pso_macro = make_pso(@"k_cirno_macro_readout_mtl", true);
        if (!impl_->pso_l0 || !impl_->pso_attn || !impl_->pso_react || !impl_->pso_vc || !impl_->pso_macro) {
            return false;
        }

        // Load-time algebraic pre-folding in unified shared memory!
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        impl_->buf_W   = [impl_->device newBufferWithLength:sizeof(MtlWeights) options:shared];
        impl_->buf_geo = [impl_->device newBufferWithLength:sizeof(MtlGeoTables) options:shared];

        MtlGeoTables* g = reinterpret_cast<MtlGeoTables*>([impl_->buf_geo contents]);
        std::memset(g, 0, sizeof(MtlGeoTables));
        const auto& G = GeoTables();
        std::memcpy(g->reg_len,  G.reg_len,  sizeof(g->reg_len));
        std::memcpy(g->reg_sq,   G.reg_sq,   sizeof(g->reg_sq));
        std::memcpy(g->reg_slot, G.reg_slot, sizeof(g->reg_slot));
        std::memcpy(g->vc_idx,   G.vc_idx,   sizeof(g->vc_idx));
        std::memcpy(g->vc_wt,    G.vc_wt,    sizeof(g->vc_wt));
        for (int r = 0; r < 21; ++r) {
            g->dice_d1[r] = kDice21[r].d1;
            g->dice_d2[r] = kDice21[r].d2;
            g->dice_w[r]  = kDice21[r].weight;
        }

        CirnoCpuModel cpu;
        cpu.Init(sp, P);
        MtlWeights* mw = reinterpret_cast<MtlWeights*>([impl_->buf_W contents]);
        std::memset(mw, 0, sizeof(MtlWeights));
        std::memcpy(mw->pos_emb, P.data() + sp.off_pos_emb, sizeof(mw->pos_emb));
        std::memcpy(mw->hopf_w,  P.data() + sp.off_hopf_w,  sizeof(mw->hopf_w));

        for (int s = 0; s < 2; ++s) {
            const auto& b  = sp.blk[s];
            const auto& cs = cpu.st[s];
            auto& ms = mw->st[s];
            std::memcpy(ms.Mqk_log2, cs.Mqk_log2, sizeof(ms.Mqk_log2));
            std::memcpy(ms.Vmat,     cs.Vmat,     sizeof(ms.Vmat));
            std::memcpy(ms.wg_log2,  cs.wg_log2,  sizeof(ms.wg_log2));
            std::memcpy(ms.com_a,    cs.com_a,    sizeof(ms.com_a));
            std::memcpy(ms.gam_a,    cs.gam_a,    sizeof(ms.gam_a));
            std::memcpy(ms.com_m,    cs.com_m,    sizeof(ms.com_m));
            std::memcpy(ms.gam_m,    cs.gam_m,    sizeof(ms.gam_m));
            for (int h = 0; h < 24; ++h)
                for (int i = 0; i < 26; ++i)
                    for (int j = 0; j < 26; ++j)
                        ms.Efull_log2[h][i * 32 + j] = cs.Efull_log2[h][i * 26 + j];
            for (int i = 0; i < 16 * 72; ++i) {
                ms.pin_mid[i] = __fp16(cs.pin_mid[size_t(i)]);
                ms.pin_s0[i]  = __fp16(cs.pin_s0[size_t(i)]);
            }
            for (int i = 0; i < 48 * 16; ++i) ms.W_up[i]  = __fp16(P[size_t(b.W_up + i)]);
            for (int i = 0; i < 48; ++i)      ms.b_up[i]  = __fp16(P[size_t(b.b_up + i)]);
            for (int i = 0; i < 16 * 48; ++i) ms.W_dn[i]  = __fp16(P[size_t(b.W_dn + i)]);
            for (int i = 0; i < 16; ++i)      ms.b_dn[i]  = __fp16(P[size_t(b.b_dn + i)]);
            for (int i = 0; i < 72 * 16; ++i) ms.Q_out[i] = __fp16(P[size_t(b.Q_out + i)]);
            std::memcpy(ms.b_out, P.data() + b.b_out, sizeof(ms.b_out));
        }

        std::memcpy(mw->Rmat_vc, cpu.Rmat_vc, sizeof(mw->Rmat_vc));
        std::memcpy(mw->Rmat,    cpu.Rmat,    sizeof(mw->Rmat));
        std::memcpy(mw->w_vc,    P.data() + sp.off_wvc, sizeof(mw->w_vc));
        std::memcpy(mw->com_vc,  cpu.com_vc,  sizeof(mw->com_vc));
        std::memcpy(mw->gam_vc,  cpu.gam_vc,  sizeof(mw->gam_vc));

        std::memcpy(mw->m_tbias,    P.data() + sp.off_m_tbias, sizeof(mw->m_tbias));
        std::memcpy(mw->m_Mqk_log2, cpu.m_Mqk_log2, sizeof(mw->m_Mqk_log2));
        std::memcpy(mw->m_Vmat,     cpu.m_Vmat,     sizeof(mw->m_Vmat));
        for (int h = 0; h < 24; ++h)
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    mw->m_Emac_log2[h][i * 8 + j] = cpu.m_Emac_log2[h][i * 6 + j];
        std::memcpy(mw->m_com_a, cpu.m_com_a, sizeof(mw->m_com_a));
        std::memcpy(mw->m_gam_a, cpu.m_gam_a, sizeof(mw->m_gam_a));
        std::memcpy(mw->m_com_m, cpu.m_com_m, sizeof(mw->m_com_m));
        std::memcpy(mw->m_gam_m, cpu.m_gam_m, sizeof(mw->m_gam_m));
        std::memcpy(mw->m_pin,  P.data() + sp.off_m_pin,  sizeof(mw->m_pin));
        std::memcpy(mw->m_pphi, P.data() + sp.off_m_pphi, sizeof(mw->m_pphi));
        std::memcpy(mw->m_Wup,  P.data() + sp.off_m_wup,  sizeof(mw->m_Wup));
        std::memcpy(mw->m_bup,  P.data() + sp.off_m_bup,  sizeof(mw->m_bup));
        std::memcpy(mw->m_Wdn,  P.data() + sp.off_m_wdn,  sizeof(mw->m_Wdn));
        std::memcpy(mw->m_bdn,  P.data() + sp.off_m_bdn,  sizeof(mw->m_bdn));
        std::memcpy(mw->m_Qout, P.data() + sp.off_m_qout, sizeof(mw->m_Qout));
        std::memcpy(mw->m_bout, P.data() + sp.off_m_bout, sizeof(mw->m_bout));

        std::memcpy(mw->V_prob, P.data() + sp.off_V_prob, sizeof(mw->V_prob));
        std::memcpy(mw->W_pfg,  P.data() + sp.off_W_pfg,  sizeof(mw->W_pfg));
        std::memcpy(mw->W_pfb,  P.data() + sp.off_W_pfb,  sizeof(mw->W_pfb));
        std::memcpy(mw->W_plin, P.data() + sp.off_W_plin, sizeof(mw->W_plin));
        std::memcpy(mw->W_pres, P.data() + sp.off_W_pres, sizeof(mw->W_pres));
        std::memcpy(mw->W_pphi, P.data() + sp.off_W_pphi, sizeof(mw->W_pphi));
        std::memcpy(mw->b_p,    P.data() + sp.off_b_p,    sizeof(mw->b_p));

        std::memcpy(mw->V_cube, P.data() + sp.off_V_cube, sizeof(mw->V_cube));
        std::memcpy(mw->W_cfg,  P.data() + sp.off_W_cfg,  sizeof(mw->W_cfg));
        std::memcpy(mw->W_cfb,  P.data() + sp.off_W_cfb,  sizeof(mw->W_cfb));
        std::memcpy(mw->W_clin, P.data() + sp.off_W_clin, sizeof(mw->W_clin));
        std::memcpy(mw->W_cres, P.data() + sp.off_W_cres, sizeof(mw->W_cres));
        std::memcpy(mw->W_cphi, P.data() + sp.off_W_cphi, sizeof(mw->W_cphi));
        std::memcpy(mw->b_c,    P.data() + sp.off_b_c,    sizeof(mw->b_c));

        MTLResourceOptions priv = MTLResourceStorageModePrivate;
        impl_->buf_boards = [impl_->device newBufferWithLength:size_t(max_batch) * sizeof(MtlBoardPack) options:shared];
        impl_->buf_out    = [impl_->device newBufferWithLength:size_t(max_batch) * sizeof(MtlEvalOut)   options:shared];
        impl_->buf_S0     = [impl_->device newBufferWithLength:size_t(max_batch) * 24 * 26 * 8          options:priv];
        impl_->buf_Scur   = [impl_->device newBufferWithLength:size_t(max_batch) * 24 * 26 * 8          options:priv];
        impl_->buf_Smid   = [impl_->device newBufferWithLength:size_t(max_batch) * 24 * 26 * 8          options:priv];
        impl_->buf_gmask  = [impl_->device newBufferWithLength:size_t(max_batch) * 26 * sizeof(uint64_t) options:priv];
        impl_->buf_phi    = [impl_->device newBufferWithLength:size_t(max_batch) * 32 * sizeof(float)    options:priv];
        impl_->buf_omask  = [impl_->device newBufferWithLength:size_t(max_batch) * 8                     options:priv];
        impl_->buf_blot   = [impl_->device newBufferWithLength:size_t(max_batch) * sizeof(uint32_t)      options:priv];

        impl_->ready = true;
        return true;
    }
}

void CirnoMetalEngine::EvalBatch(const Board* boards, int n, BgEval* out,
                                 const ExactBearoffSolver* bearoff) {
    if (!impl_->ready || n <= 0) return;
    @autoreleasepool {
        auto& nn_idx = impl_->nn_idx;
        nn_idx.clear();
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
        MtlBoardPack* bp = reinterpret_cast<MtlBoardPack*>([impl_->buf_boards contents]);
        const MtlEvalOut* eo = reinterpret_cast<const MtlEvalOut*>([impl_->buf_out contents]);

        for (int off = 0; off < tot; off += impl_->max_batch) {
            const int chunk = std::min(impl_->max_batch, tot - off);
            for (int k = 0; k < chunk; ++k) {
                std::memcpy(bp[k].b, boards[nn_idx[size_t(off + k)]].data(), 26);
            }
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            impl_->EncodeForward(cb, chunk);
            [cb commit];
            [cb waitUntilCompleted];
            for (int k = 0; k < chunk; ++k) {
                std::memcpy(&out[nn_idx[size_t(off + k)]], &eo[k], sizeof(BgEval));
            }
        }
    }
}

double CirnoMetalEngine::BenchmarkBatch(int B, int iters) {
    if (!impl_->ready) return 0.0;
    @autoreleasepool {
        if (B > impl_->max_batch) B = impl_->max_batch;
        MtlBoardPack* bp = reinterpret_cast<MtlBoardPack*>([impl_->buf_boards contents]);
        for (int i = 0; i < B; ++i) std::memcpy(bp[i].b, kStartingBoard.data(), 26);

        // Warmup
        for (int i = 0; i < 5; ++i) {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            impl_->EncodeForward(cb, B);
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Pipelined GPU throughput measurement (queue depth 4)
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> last_cb = nil;
        for (int i = 0; i < iters; ++i) {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            impl_->EncodeForward(cb, B);
            [cb commit];
            last_cb = cb;
        }
        [last_cb waitUntilCompleted];
        double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return ms / double(iters);
    }
}

} // namespace cirno9bg
