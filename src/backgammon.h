// =============================================================================
// Cirno9bg — Fast Standalone Backgammon Rules, Movegen, Hashing & Cube Engine
// Board layout matches Open Sage / GNUbg convention:
//   b[0]     : opponent checkers on the bar (>= 0)
//   b[1..24] : board points (+ = side to move moving 24->1, - = opp moving 1->24)
//   b[25]    : side-to-move checkers on the bar (>= 0)
// =============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cirno9bg {

using Board = std::array<int8_t, 26>;

inline constexpr Board kStartingBoard = {
    0,                          // [0] opp bar
    -2, 0, 0, 0, 0, 5,          // [1..6] my home / opp outer
    0, 3, 0, 0, 0, -5,          // [7..12] my outer / opp outer
    5, 0, 0, 0, -3, 0,          // [13..18] opp outer / my outer
    -5, 0, 0, 0, 0, 2,          // [19..24] opp home / my back
    0                           // [25] my bar
};

// 21 distinct dice rolls: 6 doubles (weight 1/36) + 15 non-doubles (weight 2/36)
struct DiceRoll {
    int8_t d1, d2;
    float prob;
    int8_t weight; // 1 for doubles, 2 for non-doubles
};

inline constexpr DiceRoll kDice21[21] = {
    {1, 1, 1.0f / 36.0f, 1}, {2, 2, 1.0f / 36.0f, 1}, {3, 3, 1.0f / 36.0f, 1},
    {4, 4, 1.0f / 36.0f, 1}, {5, 5, 1.0f / 36.0f, 1}, {6, 6, 1.0f / 36.0f, 1},
    {2, 1, 2.0f / 36.0f, 2}, {3, 1, 2.0f / 36.0f, 2}, {3, 2, 2.0f / 36.0f, 2},
    {4, 1, 2.0f / 36.0f, 2}, {4, 2, 2.0f / 36.0f, 2}, {4, 3, 2.0f / 36.0f, 2},
    {5, 1, 2.0f / 36.0f, 2}, {5, 2, 2.0f / 36.0f, 2}, {5, 3, 2.0f / 36.0f, 2},
    {5, 4, 2.0f / 36.0f, 2}, {6, 1, 2.0f / 36.0f, 2}, {6, 2, 2.0f / 36.0f, 2},
    {6, 3, 2.0f / 36.0f, 2}, {6, 4, 2.0f / 36.0f, 2}, {6, 5, 2.0f / 36.0f, 2}
};

// Flip board to opponent's perspective (exact Z_2 perspective involution)
static inline Board FlipBoard(const Board& b) {
    Board out{};
    out[0] = b[25];
    out[25] = b[0];
    for (int i = 1; i <= 24; ++i) {
        out[i] = static_cast<int8_t>(-b[25 - i]);
    }
    return out;
}

static inline uint64_t HashBoard(const Board& b) {
    // Fast 64-bit mixing over 26 bytes (3 x 8 bytes + 2 bytes)
    uint64_t w0, w1, w2;
    uint16_t w3;
    std::memcpy(&w0, b.data() + 0, 8);
    std::memcpy(&w1, b.data() + 8, 8);
    std::memcpy(&w2, b.data() + 16, 8);
    std::memcpy(&w3, b.data() + 24, 2);
    uint64_t h = w0 * 0x9E3779B97F4A7C15ULL;
    h ^= (w1 + 0xBF58476D1CE4E5B9ULL) * 0x94D049BB133111EBULL;
    h ^= (w2 + 0x94D049BB133111EBULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= uint64_t(w3) * 0xD6E8FEB86659FD93ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h ? h : 1ULL;
}

static inline int MyOnBoard(const Board& b) {
    int s = b[25];
    for (int i = 1; i <= 24; ++i) if (b[i] > 0) s += b[i];
    return s;
}

static inline int OppOnBoard(const Board& b) {
    int s = b[0];
    for (int i = 1; i <= 24; ++i) if (b[i] < 0) s -= b[i];
    return s;
}

static inline int MyBorneOff(const Board& b) { return 15 - MyOnBoard(b); }
static inline int OppBorneOff(const Board& b) { return 15 - OppOnBoard(b); }

// Check game over from POV of side-to-move (+1/+2/+3 win, -1/-2/-3 loss, 0 not over)
static inline int CheckGameOver(const Board& b) {
    const int my_on = MyOnBoard(b);
    if (my_on == 0) {
        const int opp_on = OppOnBoard(b);
        if (opp_on < 15) return 1;
        // Opponent has 0 borne off: check for backgammon (opp on bar or in my home 1..6)
        if (b[0] > 0) return 3;
        for (int i = 1; i <= 6; ++i) if (b[i] < 0) return 3;
        return 2;
    }
    const int opp_on = OppOnBoard(b);
    if (opp_on == 0) {
        if (my_on < 15) return -1;
        if (b[25] > 0) return -3;
        for (int i = 19; i <= 24; ++i) if (b[i] > 0) return -3;
        return -2;
    }
    return 0;
}

static inline bool IsRace(const Board& b) {
    if (b[0] > 0 || b[25] > 0) return false;
    int my_max = 0;
    for (int i = 24; i >= 1; --i) {
        if (b[i] > 0) { my_max = i; break; }
    }
    if (my_max == 0) return true;
    for (int i = 1; i < my_max; ++i) {
        if (b[i] < 0) return false;
    }
    return true;
}

static inline bool IsBearoff(const Board& b) {
    if (b[0] > 0 || b[25] > 0) return false;
    for (int i = 7; i <= 24; ++i) if (b[i] > 0) return false;
    for (int i = 1; i <= 18; ++i) if (b[i] < 0) return false;
    return true;
}

static inline bool IsCrashed(const Board& b) {
    auto side_crashed = [&](bool my) {
        if (my) {
            if (b[25] > 0 || b[6] > 0) return false;
            int outfield = 0, opp_home = 0;
            for (int i = 7; i <= 18; ++i) if (b[i] > 0) outfield += b[i];
            for (int i = 19; i <= 24; ++i) if (b[i] > 0) opp_home += b[i];
            return outfield == 0 && opp_home > 0;
        } else {
            if (b[0] > 0 || b[19] < 0) return false;
            int outfield = 0, my_home = 0;
            for (int i = 7; i <= 18; ++i) if (b[i] < 0) outfield -= b[i];
            for (int i = 1; i <= 6; ++i) if (b[i] < 0) my_home -= b[i];
            return outfield == 0 && my_home > 0;
        }
    };
    return !IsRace(b) && (side_crashed(true) || side_crashed(false));
}

static inline std::pair<int, int> PipCounts(const Board& b) {
    int mp = 25 * b[25];
    int op = 25 * b[0];
    for (int i = 1; i <= 24; ++i) {
        if (b[i] > 0) mp += i * b[i];
        else if (b[i] < 0) op += (25 - i) * (-b[i]);
    }
    return {mp, op};
}

// Keith Count (Tom Keith's race evaluation adjustment) for both sides
static inline std::pair<float, float> KeithCounts(const Board& b) {
    auto pips = PipCounts(b);
    float mk = float(pips.first);
    float ok = float(pips.second);
    // My penalties: >1 on 1-pt (+2 each), >1 on 2-pt (+1 each), >3 on 3-pt (+1 each),
    // empty 4/5/6-pts (+1 each)
    if (b[1] > 1) mk += 2.0f * (b[1] - 1);
    if (b[2] > 1) mk += 1.0f * (b[2] - 1);
    if (b[3] > 3) mk += 1.0f * (b[3] - 3);
    if (b[4] <= 0) mk += 1.0f;
    if (b[5] <= 0) mk += 1.0f;
    if (b[6] <= 0) mk += 1.0f;
    // Opp penalties (points 24, 23, 22, 21, 20, 19)
    if (-b[24] > 1) ok += 2.0f * (-b[24] - 1);
    if (-b[23] > 1) ok += 1.0f * (-b[23] - 1);
    if (-b[22] > 3) ok += 1.0f * (-b[22] - 3);
    if (b[21] >= 0) ok += 1.0f;
    if (b[20] >= 0) ok += 1.0f;
    if (b[19] >= 0) ok += 1.0f;
    return {mk, ok};
}

// -----------------------------------------------------------------------------
// Fast Legal Move Generator (Exact Backgammon Rules + O(1) Deduplication)
// Always returns at least 1 board (input board unchanged if no legal move).
// -----------------------------------------------------------------------------
namespace detail {

static inline bool CanBearOff(const Board& b) {
    if (b[25] > 0) return false;
    for (int i = 7; i <= 24; ++i) if (b[i] > 0) return false;
    return true;
}

static inline int HighestMyPoint(const Board& b) {
    for (int i = 6; i >= 1; --i) if (b[i] > 0) return i;
    return 0;
}

static inline void ApplySingleMove(Board& b, int from, int to) {
    --b[from];
    if (to >= 1) {
        if (b[to] == -1) {
            b[to] = 1;
            ++b[0]; // hit opponent blot onto opp bar
        } else {
            ++b[to];
        }
    }
}

struct SmallBoardSet {
    std::vector<uint64_t> keys;
    std::vector<int32_t>  idx;
    std::vector<int32_t>  used_slots;
    uint32_t mask = 0;

    SmallBoardSet() { Resize(2048); }

    void Resize(uint32_t new_cap) {
        keys.assign(new_cap, 0ULL);
        idx.assign(new_cap, -1);
        used_slots.clear();
        used_slots.reserve(new_cap / 2);
        mask = new_cap - 1u;
    }

    void Reset() {
        for (int32_t s : used_slots) keys[size_t(s)] = 0ULL;
        used_slots.clear();
    }

    bool Insert(const Board& b, std::vector<Board>& out) {
        if ((used_slots.size() + 1) * 2 >= keys.size()) {
            const uint32_t ncap = uint32_t(keys.size()) * 2u;
            std::vector<uint64_t> nkeys(ncap, 0ULL);
            std::vector<int32_t>  nidx(ncap, -1);
            std::vector<int32_t>  nused;
            nused.reserve(used_slots.size() + 64);
            const uint32_t nmask = ncap - 1u;
            for (int32_t s : used_slots) {
                const uint64_t hk = keys[size_t(s)];
                uint32_t ns = uint32_t(hk) & nmask;
                while (nkeys[ns] != 0ULL) ns = (ns + 1u) & nmask;
                nkeys[ns] = hk;
                nidx[ns]  = idx[size_t(s)];
                nused.push_back(int32_t(ns));
            }
            keys.swap(nkeys);
            idx.swap(nidx);
            used_slots.swap(nused);
            mask = nmask;
        }
        const uint64_t h = HashBoard(b);
        uint32_t slot = uint32_t(h) & mask;
        while (keys[slot] != 0ULL) {
            if (keys[slot] == h && out[size_t(idx[slot])] == b) return false;
            slot = (slot + 1u) & mask;
        }
        keys[slot] = h;
        idx[slot] = static_cast<int32_t>(out.size());
        used_slots.push_back(int32_t(slot));
        out.push_back(b);
        return true;
    }
};

static inline void GenOneDie(const Board& b, int die, int min_from,
                             std::vector<std::pair<Board, int>>& out) {
    if (b[25] > 0) {
        const int to = 25 - die;
        if (b[to] >= -1) {
            Board nb = b;
            ApplySingleMove(nb, 25, to);
            out.push_back({nb, 25});
        }
        return;
    }
    const bool bear = CanBearOff(b);
    const int hi = bear ? HighestMyPoint(b) : 0;
    const int start_pt = std::min(24, min_from);
    for (int from = start_pt; from >= 1; --from) {
        if (b[from] <= 0) continue;
        const int to = from - die;
        if (to >= 1) {
            if (b[to] >= -1) {
                Board nb = b;
                ApplySingleMove(nb, from, to);
                out.push_back({nb, from});
            }
        } else if (bear) {
            if (to == 0 || from == hi) {
                Board nb = b;
                ApplySingleMove(nb, from, 0);
                out.push_back({nb, from});
            }
        }
    }
}

} // namespace detail

static inline void GenerateLegalMoves(const Board& board, int d1, int d2, std::vector<Board>& results) {
    results.clear();
    if (d1 < d2) std::swap(d1, d2); // d1 >= d2

    thread_local detail::SmallBoardSet seen;
    seen.Reset();

    if (d1 == d2) {
        // Doubles: play up to 4 copies of d1 in non-increasing source point order (symmetry pruning!)
        const int die = d1;
        thread_local std::vector<std::pair<Board, int>> cur, nxt;
        cur.clear();
        cur.push_back({board, 25});
        for (int step = 0; step < 4; ++step) {
            nxt.clear();
            for (const auto& [st, max_from] : cur) {
                detail::GenOneDie(st, die, max_from, nxt);
            }
            if (nxt.empty()) break;
            // Deduplicate intermediate states for step < 3 if large
            if (step < 3 && nxt.size() > 24) {
                seen.Reset();
                thread_local std::vector<Board> tmp_b;
                thread_local std::vector<std::pair<Board, int>> dedup;
                tmp_b.clear();
                dedup.clear();
                // Keep highest max_from per unique board!
                // Since we generate in descending from order, keep max_from via map check:
                // Actually non-increasing max_from means same board reached with larger max_from strictly dominates.
                // Sort by max_from descending first so first insertion has largest max_from.
                std::sort(nxt.begin(), nxt.end(), [](const auto& a, const auto& b) {
                    return a.second > b.second;
                });
                for (const auto& p : nxt) {
                    if (seen.Insert(p.first, tmp_b)) dedup.push_back(p);
                }
                cur.swap(dedup);
            } else {
                cur.swap(nxt);
            }
        }
        seen.Reset();
        for (const auto& [st, _] : cur) {
            seen.Insert(st, results);
        }
        if (results.empty()) results.push_back(board);
        return;
    }

    // Non-doubles: d1 > d2. Try d1 then d2, and d2 then d1.
    thread_local std::vector<std::pair<Board, int>> s1_a, s2_a, s1_b, s2_b;
    s1_a.clear(); s2_a.clear();
    s1_b.clear(); s2_b.clear();

    detail::GenOneDie(board, d1, 25, s1_a);
    for (const auto& [st, _] : s1_a) {
        detail::GenOneDie(st, d2, 25, s2_a);
    }

    detail::GenOneDie(board, d2, 25, s1_b);
    for (const auto& [st, _] : s1_b) {
        detail::GenOneDie(st, d1, 25, s2_b);
    }

    if (!s2_a.empty() || !s2_b.empty()) {
        for (const auto& [st, _] : s2_a) seen.Insert(st, results);
        for (const auto& [st, _] : s2_b) seen.Insert(st, results);
        return;
    }
    // Only 1 die playable: must play the HIGHER die (d1) if legal!
    if (!s1_a.empty()) {
        for (const auto& [st, _] : s1_a) seen.Insert(st, results);
        return;
    }
    if (!s1_b.empty()) {
        for (const auto& [st, _] : s1_b) seen.Insert(st, results);
        return;
    }
    // Forced pass (dancing)
    results.push_back(board);
}

// -----------------------------------------------------------------------------
// Cubeless / Cubeful Backgammon Evaluation Types & Rules
// -----------------------------------------------------------------------------
enum class CubeOwner : uint8_t { CENTERED = 0, PLAYER = 1, OPPONENT = 2 };

struct CubeState {
    int cube_value = 1;
    CubeOwner owner = CubeOwner::CENTERED;
    bool jacoby = true;
    bool beaver = false;
    int max_cube = 1024; // 1 = cubeless

    bool CanDouble() const {
        if (max_cube > 0 && cube_value >= max_cube) return false;
        return owner == CubeOwner::CENTERED || owner == CubeOwner::PLAYER;
    }
    bool JacobyActive() const {
        return jacoby && owner == CubeOwner::CENTERED && max_cube > 1;
    }
    CubeState Flip() const {
        CubeState o = *this;
        if (owner == CubeOwner::PLAYER) o.owner = CubeOwner::OPPONENT;
        else if (owner == CubeOwner::OPPONENT) o.owner = CubeOwner::PLAYER;
        return o;
    }
};

struct BgEval {
    // 5 standard probabilities from mover's POV (post-move: opp is about to roll):
    // [0]=P(win), [1]=P(gw), [2]=P(bw), [3]=P(gl), [4]=P(bl)
    float probs[5]{0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Direct cubeful money equities (normalized by current cube):
    // [0]=centered_no_jacoby, [1]=centered_jacoby, [2]=player_owns, [3]=opp_owns
    // From the POV of the player who JUST moved (opp is on roll next)!
    float cf[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float cl_equity = 0.0f;

    float CubelessEq(bool jacoby_active = false) const {
        const float w = 2.0f * probs[0] - 1.0f;
        if (jacoby_active) return w;
        return w + (probs[1] - probs[3]) + (probs[2] - probs[4]);
    }

    // Cubeful equity from POV of player who JUST moved (so opp_ci is the next roller's cube state)
    float CubefulForPostMove(const CubeState& mover_ci) const {
        if (mover_ci.max_cube == 1) return CubelessEq(false);
        if (mover_ci.owner == CubeOwner::CENTERED) {
            return mover_ci.jacoby ? cf[1] : cf[0];
        }
        if (mover_ci.owner == CubeOwner::PLAYER) return cf[2];
        return cf[3];
    }
};

// Exact terminal equity normalized by current cube (from POV of player whose board is checked)
static inline float TerminalAwardEq(int award, const CubeState& ci) {
    if (award == 0) return 0.0f;
    if (ci.JacobyActive()) return (award > 0) ? 1.0f : -1.0f;
    return float(award);
}

// Exact closed-form Janowski cubeful equity (roller POV given roller's 5 probs)
// Represents no-immediate-cube-action (ica=false) equity for `roller_ci`.
static inline float JanowskiCubefulRoller(const float rp[5], const CubeState& roller_ci, float x = 0.68f) {
    const float eq_cl = (2.0f * rp[0] - 1.0f) + (rp[1] - rp[3]) + (rp[2] - rp[4]);
    if (roller_ci.max_cube == 1) return eq_cl;
    const float pw = std::clamp(rp[0], 0.0f, 1.0f);
    const float pl = 1.0f - pw;
    const float W  = (pw > 1e-6f) ? (1.0f + (rp[1] + rp[2]) / pw) : 1.0f;
    const float L  = (pl > 1e-6f) ? (1.0f + (rp[3] + rp[4]) / pl) : 1.0f;
    const bool jac = roller_ci.JacobyActive();
    const float dead = jac ? (2.0f * pw - 1.0f) : eq_cl;

    // Exact Janowski live-cube take point (TP) and cash point (CP)
    const float a  = (L - 0.5f) / (L + 1.0f);
    const float b  = (W - 0.5f) / (W + 1.0f);
    const float CP = (1.0f - b) / std::max(1e-4f, 1.0f - a * b);
    const float TP = a * CP;

    float live = dead;
    if (roller_ci.owner == CubeOwner::CENTERED) {
        if (pw >= CP)      live = jac ? 1.0f : std::max(1.0f, dead);
        else if (pw <= TP) live = jac ? -1.0f : std::min(-1.0f, dead);
        else               live = -1.0f + 2.0f * (pw - TP) / std::max(1e-4f, CP - TP);
    } else if (roller_ci.owner == CubeOwner::PLAYER) {
        // Roller owns cube (can redouble/cash at +1, cannot be doubled)
        if (pw >= CP) live = std::max(1.0f, dead);
        else          live = -L + (pw / std::max(1e-4f, CP)) * (1.0f + L);
    } else {
        // Opponent owns cube (roller cannot double; opponent can cash at -1)
        if (pw <= TP) live = std::min(-1.0f, dead);
        else          live = W - ((1.0f - pw) / std::max(1e-4f, 1.0f - TP)) * (1.0f + W);
    }
    return (1.0f - x) * dead + x * live;
}

// Janowski cubeful post-move equity (mover POV; opponent is on roll next)
static inline float JanowskiCubefulPostMove(const float p[5], const CubeState& mover_ci, float x = 0.68f) {
    if (mover_ci.max_cube == 1) {
        return (2.0f * p[0] - 1.0f) + (p[1] - p[3]) + (p[2] - p[4]);
    }
    const float rp[5] = { 1.0f - p[0], p[3], p[4], p[1], p[2] };
    const CubeState opp_ci = mover_ci.Flip();
    const float nd = JanowskiCubefulRoller(rp, opp_ci, x);
    if (!opp_ci.CanDouble()) return -nd;
    CubeState tk_ci = opp_ci;
    tk_ci.cube_value *= 2;
    tk_ci.owner = CubeOwner::OPPONENT;
    const float tk = 2.0f * JanowskiCubefulRoller(rp, tk_ci, x);
    const float opt = std::max(nd, std::min(tk, 1.0f));
    return -opt;
}

static inline std::string FormatBoardAscii(const Board& b) {
    auto pips = PipCounts(b);
    std::ostringstream oss;
    oss << "  13 14 15 16 17 18   BAR   19 20 21 22 23 24  (MyOff=" << MyBorneOff(b)
        << " OppOff=" << OppBorneOff(b) << ")\n";
    oss << " +------------------+-----+------------------+\n";
    oss << " |";
    for (int i = 13; i <= 18; ++i) {
        char buf[8];
        if (b[i] > 0) std::snprintf(buf, sizeof(buf), " +%d", b[i]);
        else if (b[i] < 0) std::snprintf(buf, sizeof(buf), " %d", b[i]);
        else std::snprintf(buf, sizeof(buf), "  .");
        oss << buf;
    }
    oss << " | ";
    {
        char buf[8]; std::snprintf(buf, sizeof(buf), "B%-2d", b[25]); oss << buf;
    }
    oss << " |";
    for (int i = 19; i <= 24; ++i) {
        char buf[8];
        if (b[i] > 0) std::snprintf(buf, sizeof(buf), " +%d", b[i]);
        else if (b[i] < 0) std::snprintf(buf, sizeof(buf), " %d", b[i]);
        else std::snprintf(buf, sizeof(buf), "  .");
        oss << buf;
    }
    oss << " |\n |";
    for (int i = 12; i >= 7; --i) {
        char buf[8];
        if (b[i] > 0) std::snprintf(buf, sizeof(buf), " +%d", b[i]);
        else if (b[i] < 0) std::snprintf(buf, sizeof(buf), " %d", b[i]);
        else std::snprintf(buf, sizeof(buf), "  .");
        oss << buf;
    }
    oss << " | ";
    {
        char buf[8]; std::snprintf(buf, sizeof(buf), "O%-2d", b[0]); oss << buf;
    }
    oss << " |";
    for (int i = 6; i >= 1; --i) {
        char buf[8];
        if (b[i] > 0) std::snprintf(buf, sizeof(buf), " +%d", b[i]);
        else if (b[i] < 0) std::snprintf(buf, sizeof(buf), " %d", b[i]);
        else std::snprintf(buf, sizeof(buf), "  .");
        oss << buf;
    }
    oss << " |\n +------------------+-----+------------------+\n";
    oss << "  12 11 10  9  8  7   BAR    6  5  4  3  2  1  (Pips: My=" << pips.first
        << " Opp=" << pips.second << ")\n";
    return oss.str();
}

} // namespace cirno9bg
