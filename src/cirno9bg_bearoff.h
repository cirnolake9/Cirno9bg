// =============================================================================
// Cirno9bg — Zero-Parameter Exact 1-Sided 6-Point 15-Checker Bearoff Solver
// Deterministically solves all C(21, 6) = 54,264 bearoff states via backward
// induction (0 learned parameters). Computes exact cubeless [P(win), P(gw),
// 0, P(gl), 0] in < 50 ns per lookup.
// =============================================================================
#pragma once

#include "backgammon.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace cirno9bg {

class ExactBearoffSolver {
public:
    static constexpr int kPoints = 6;
    static constexpr int kCheckers = 15;
    static constexpr int kMaxRolls = 32;
    static constexpr int kNumPos = 54264; // C(21, 6)
    static constexpr uint32_t kMagic = 0x4F423943u; // "C9BO"

    ExactBearoffSolver() { InitCombTable(); }

    bool IsReady() const { return ready_; }

    // Load cached deterministic table if present, otherwise generate in ~0.4 s
    bool LoadOrGenerate(const std::string& cache_path = "") {
        if (!cache_path.empty() && Load(cache_path)) return true;
        Generate();
        if (!cache_path.empty()) Save(cache_path);
        return true;
    }

    bool Load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != kMagic || hdr[1] != 1u || hdr[2] != kNumPos) return false;
        dist_.resize(kNumPos);
        gam_idx_.resize(kNumPos);
        const uint32_t n_gam = hdr[3];
        gam_dist_.resize(n_gam);
        mean_rolls_.resize(kNumPos);
        f.read(reinterpret_cast<char*>(dist_.data()), dist_.size() * sizeof(dist_[0]));
        f.read(reinterpret_cast<char*>(mean_rolls_.data()), mean_rolls_.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(gam_idx_.data()), gam_idx_.size() * sizeof(int32_t));
        f.read(reinterpret_cast<char*>(gam_dist_.data()), gam_dist_.size() * sizeof(gam_dist_[0]));
        ready_ = bool(f);
        return ready_;
    }

    bool Save(const std::string& path) const {
        if (!ready_) return false;
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[4] = {kMagic, 1u, kNumPos, static_cast<uint32_t>(gam_dist_.size())};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(dist_.data()), dist_.size() * sizeof(dist_[0]));
        f.write(reinterpret_cast<const char*>(mean_rolls_.data()), mean_rolls_.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(gam_idx_.data()), gam_idx_.size() * sizeof(int32_t));
        f.write(reinterpret_cast<const char*>(gam_dist_.data()), gam_dist_.size() * sizeof(gam_dist_[0]));
        return bool(f);
    }

    // Combinatorial index of 6 home-board counts (sum <= 15) in [0, 54263]
    uint32_t PositionIndex(const int c[6]) const {
        uint32_t idx = 0;
        int sum = 0;
        for (int i = 0; i < 6; ++i) {
            sum += c[i];
            idx += comb_[sum + i][i + 1];
        }
        return idx;
    }

    uint32_t BoardMyIndex(const Board& b) const {
        int c[6];
        for (int i = 0; i < 6; ++i) c[i] = std::max<int>(0, b[i + 1]);
        return PositionIndex(c);
    }

    uint32_t BoardOppIndex(const Board& b) const {
        int c[6];
        for (int i = 0; i < 6; ++i) c[i] = std::max<int>(0, -b[24 - i]);
        return PositionIndex(c);
    }

    float MeanRolls(uint32_t idx) const { return mean_rolls_[idx]; }

    // Exact 2-sided cubeless probabilities for any bearoff position.
    // post_move=true: mover just moved, OPPONENT rolls first (matches NN semantics!).
    // post_move=false: side-to-move rolls first.
    void LookupProbs(const Board& b, bool post_move, float out[5]) const {
        const uint32_t my_i = BoardMyIndex(b);
        const uint32_t op_i = BoardOppIndex(b);
        if (my_i == 0) {
            const int oc = CheckersFromIdx(op_i);
            out[0] = 1.0f; out[1] = (oc == 15) ? 1.0f : 0.0f;
            out[2] = 0.0f; out[3] = 0.0f; out[4] = 0.0f;
            return;
        }
        if (op_i == 0) {
            const int mc = CheckersFromIdx(my_i);
            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
            out[3] = (mc == 15) ? 1.0f : 0.0f; out[4] = 0.0f;
            return;
        }

        const auto& md = dist_[my_i];
        const auto& od = dist_[op_i];
        double sm = 0.0, so = 0.0;
        for (int k = 1; k < kMaxRolls; ++k) { sm += md[k]; so += od[k]; }
        const double inv_m = (sm > 0.0) ? (1.0 / sm) : (1.0 / 65535.0);
        const double inv_o = (so > 0.0) ? (1.0 / so) : (1.0 / 65535.0);
        constexpr double inv = 1.0 / 65535.0;

        // If post_move=true: opp rolls first -> my wins iff my_rolls < opp_rolls
        // If post_move=false: my rolls first -> my wins iff my_rolls <= opp_rolls
        double p_win = 0.0;
        double opp_tail = 0.0;
        if (post_move) {
            for (int k = kMaxRolls - 1; k >= 1; --k) {
                p_win += (md[k] * inv_m) * opp_tail;
                opp_tail += od[k] * inv_o;
            }
        } else {
            for (int k = kMaxRolls - 1; k >= 1; --k) {
                opp_tail += od[k] * inv_o;
                p_win += (md[k] * inv_m) * opp_tail;
            }
        }

        // Gammon probabilities (only nonzero if opponent / self still has all 15 checkers!)
        double p_gw = 0.0, p_gl = 0.0;
        if (gam_idx_[op_i] >= 0) {
            const auto& og = gam_dist_[size_t(gam_idx_[op_i])];
            // My finishes in k rolls; opp has taken k-1 rolls (post_move=false) or k rolls (post_move=true)
            for (int k = 1; k < kMaxRolls; ++k) {
                const int ok = post_move ? k : (k - 1);
                p_gw += (md[k] * inv_m) * (og[ok] * inv);
            }
        }
        if (gam_idx_[my_i] >= 0) {
            const auto& mg = gam_dist_[size_t(gam_idx_[my_i])];
            // Opp finishes in k rolls; my has taken k-1 rolls (post_move=true) or k rolls (post_move=false)
            for (int k = 1; k < kMaxRolls; ++k) {
                const int mk = post_move ? (k - 1) : k;
                p_gl += (od[k] * inv_o) * (mg[mk] * inv);
            }
        }

        out[0] = std::clamp(float(p_win), 0.0f, 1.0f);
        out[1] = std::clamp(float(p_gw), 0.0f, out[0]);
        out[2] = 0.0f;
        out[3] = std::clamp(float(p_gl), 0.0f, 1.0f - out[0]);
        out[4] = 0.0f;
    }

    void Generate() {
        dist_.assign(kNumPos, {});
        mean_rolls_.assign(kNumPos, 0.0f);
        gam_idx_.assign(kNumPos, -1);
        gam_dist_.clear();
        checkers_cnt_.assign(kNumPos, 0);

        // Index 0 = empty board (0 rolls with prob 1.0)
        dist_[0][0] = 65535;
        mean_rolls_[0] = 0.0f;

        // Enumerate positions grouped by total checker count (1..15) and pip sum (ascending)
        // so every successor has strictly fewer checkers or strictly smaller pip sum!
        struct StateDesc { int c[6]; uint32_t idx; int total; int pips; };
        std::vector<StateDesc> states;
        states.reserve(kNumPos);

        int cur[6]{};
        auto enum_rec = [&](auto&& self, int pt, int rem, int total, int pips) -> void {
            if (pt == 6) {
                const uint32_t idx = PositionIndex(cur);
                checkers_cnt_[idx] = static_cast<uint8_t>(total);
                if (total > 0) {
                    StateDesc sd;
                    std::memcpy(sd.c, cur, sizeof(cur));
                    sd.idx = idx;
                    sd.total = total;
                    sd.pips = pips;
                    states.push_back(sd);
                }
                return;
            }
            for (int k = 0; k <= rem; ++k) {
                cur[pt] = k;
                self(self, pt + 1, rem - k, total + k, pips + k * (pt + 1));
            }
        };
        enum_rec(enum_rec, 0, kCheckers, 0, 0);

        // Sort strictly by (total, pips) so all legal bearoff successors are ALREADY solved!
        std::sort(states.begin(), states.end(), [](const StateDesc& a, const StateDesc& b) {
            if (a.total != b.total) return a.total < b.total;
            return a.pips < b.pips;
        });

        // Pre-assign gammon table indices for 15-checker states
        for (const auto& st : states) {
            if (st.total == kCheckers) {
                gam_idx_[st.idx] = static_cast<int32_t>(gam_dist_.size());
                gam_dist_.push_back({});
            }
        }

        // Exact 1-sided move generator minimizing expected rolls (exact optimal 1-sided bearoff!)
        auto best_after_roll = [&](const int c[6], int d1, int d2, uint32_t& best_idx,
                                   uint32_t& best_save_idx) {
            best_idx = 0;
            best_save_idx = 0;
            float best_mr = 1e9f;
            float best_gam_mr = 1e9f;
            int best_gam_off = -1;

            auto consider = [&](const int nc[6]) {
                const uint32_t ni = PositionIndex(nc);
                const float mr = mean_rolls_[ni];
                if (mr < best_mr) {
                    best_mr = mr;
                    best_idx = ni;
                }
                int sum = nc[0] + nc[1] + nc[2] + nc[3] + nc[4] + nc[5];
                int off = kCheckers - sum;
                if (off > best_gam_off || (off == best_gam_off && mr < best_gam_mr)) {
                    best_gam_off = off;
                    best_gam_mr = mr;
                    best_save_idx = ni;
                }
            };

            auto play_die = [](const int in[6], int die, int max_p, auto&& cb) {
                int hi = 5;
                while (hi >= 0 && in[hi] == 0) --hi;
                if (hi < 0) { cb(in, -1); return; }
                const int start = std::min(hi, max_p);
                for (int p = start; p >= 0; --p) {
                    if (in[p] == 0) continue;
                    const int dst = p - die;
                    if (dst >= 0) {
                        int nc[6]; std::memcpy(nc, in, 24);
                        --nc[p]; ++nc[dst];
                        cb(nc, p);
                    } else if (dst == -1 || p == hi) {
                        int nc[6]; std::memcpy(nc, in, 24);
                        --nc[p];
                        cb(nc, p);
                    }
                }
            };

            if (d1 == d2) {
                play_die(c, d1, 5, [&](const int s1[6], int p1) {
                    play_die(s1, d1, p1 < 0 ? 5 : p1, [&](const int s2[6], int p2) {
                        play_die(s2, d1, p2 < 0 ? 5 : p2, [&](const int s3[6], int p3) {
                            play_die(s3, d1, p3 < 0 ? 5 : p3, [&](const int s4[6], int) {
                                consider(s4);
                            });
                        });
                    });
                });
            } else {
                play_die(c, d1, 5, [&](const int s1[6], int) {
                    play_die(s1, d2, 5, [&](const int s2[6], int) {
                        consider(s2);
                    });
                });
                play_die(c, d2, 5, [&](const int s1[6], int) {
                    play_die(s1, d1, 5, [&](const int s2[6], int) {
                        consider(s2);
                    });
                });
            }
        };

        for (const auto& st : states) {
            double acc[kMaxRolls]{};
            double gacc[kMaxRolls]{};
            double mr_sum = 0.0;
            const bool is_gam = (st.total == kCheckers);
            if (is_gam) gacc[0] = 1.0;

            for (int r = 0; r < 21; ++r) {
                uint32_t bi = 0, bgi = 0;
                best_after_roll(st.c, kDice21[r].d1, kDice21[r].d2, bi, bgi);
                const double w = double(kDice21[r].weight) / 36.0;
                mr_sum += w * (1.0 + double(mean_rolls_[bi]));
                const auto& bd = dist_[bi];
                for (int k = 0; k < kMaxRolls - 1; ++k) {
                    acc[k + 1] += w * (bd[k] / 65535.0);
                }
                if (is_gam && gam_idx_[bgi] >= 0) {
                    const auto& bg = gam_dist_[size_t(gam_idx_[bgi])];
                    for (int k = 0; k < kMaxRolls - 1; ++k) {
                        gacc[k + 1] += w * (bg[k] / 65535.0);
                    }
                }
            }

            mean_rolls_[st.idx] = float(mr_sum);
            for (int k = 0; k < kMaxRolls; ++k) {
                dist_[st.idx][k] = static_cast<uint16_t>(std::clamp(int(std::llround(acc[k] * 65535.0)), 0, 65535));
            }
            if (is_gam) {
                auto& gd = gam_dist_[size_t(gam_idx_[st.idx])];
                for (int k = 0; k < kMaxRolls; ++k) {
                    gd[k] = static_cast<uint16_t>(std::clamp(int(std::llround(gacc[k] * 65535.0)), 0, 65535));
                }
            }
        }
        ready_ = true;
    }

private:
    void InitCombTable() {
        std::memset(comb_, 0, sizeof(comb_));
        for (int n = 0; n < 24; ++n) {
            comb_[n][0] = 1;
            for (int k = 1; k <= std::min(n, 7); ++k) {
                comb_[n][k] = comb_[n - 1][k - 1] + comb_[n - 1][k];
            }
        }
    }

    int CheckersFromIdx(uint32_t idx) const {
        if (!checkers_cnt_.empty()) return checkers_cnt_[idx];
        return (gam_idx_[idx] >= 0) ? 15 : 1;
    }

    uint32_t comb_[24][8]{};
    std::vector<std::array<uint16_t, kMaxRolls>> dist_;
    std::vector<float> mean_rolls_;
    std::vector<int32_t> gam_idx_;
    std::vector<std::array<uint16_t, kMaxRolls>> gam_dist_;
    std::vector<uint8_t> checkers_cnt_;
    bool ready_ = false;
};

} // namespace cirno9bg
