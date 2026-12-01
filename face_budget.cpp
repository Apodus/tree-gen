// C4 P4+P5 — see face_budget.hpp for algorithm contract.
#include "face_budget.hpp"

#include "vec3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace treegen {

LodBudget lod_budget_for_species(LeafShape species) {
    LodBudget b;  // default = oak/pine diet (l0=10000) + shared l1/l2/l3
    switch (species) {
        // Broadleaf whose natural L0 sits below the estimator's cuttable floor:
        // keep effectively uncapped (≈ natural). Ceilings comfortably above the
        // observed natural (~17k / ~19k) so the allocator leaves them uncut.
        case LeafShape::BirchSerrated: b.l0_tris = 20000; break;
        case LeafShape::MapleStar:     b.l0_tris = 24000; break;
        // OakLobed (ref ~42k → dieted to ~9.5k) + PineNeedle (ref ~11k → ~8.8k)
        // both hit the 10k diet cleanly.
        default: break;
    }
    return b;
}

namespace {

// Default axial segment length pin — matches BarkMeshOptions::axial_segment_length_m.
// Kept as a constant here (not parameterized) because radial varies per LOD;
// axial stays fixed for the budget estimate.
constexpr float k_axial_segment_length_m = 0.5f;

int radial_for_depth(int depth, const PerOrderRadial& r) {
    if (depth == 0) return r.trunk;
    if (depth == 1) return r.order1;
    if (depth == 2) return r.order2;
    return r.order3plus;
}

// Compute branch length (parent → node) for `node_index`. Returns 0 for root.
float branch_length(const TreeSkeleton& skel, size_t node_index) {
    const auto& node = skel.nodes[node_index];
    if (node.parent_index < 0) return 0.0f;
    const auto& parent = skel.nodes[size_t(node.parent_index)];
    return length(node.position - parent.position);
}

// Estimate triangle count for `skel` rendered with the given radial counts +
// optional per-node cull mask. Mirrors:
//   1) branch_mesh.cpp's per-segment cylinder:
//        tube_tris = max(1, floor(seg_len / axial_seg_len)) * N * 2
//   2) fork_blend.cpp's per-fork collar mesh (P2-P4 replacement for the
//      old bipartite sector stitch). Per surviving child at a fork:
//        - N_collar intermediate rings connected by quad strips: each of
//          N_collar strips emits N_p * 2 tris (inter-collar + collar-to-child).
//        - Parent sector → first collar ring bipartite stitch: ≈ 2*N_p - 2 tris
//          (sector ≈ full ring approximation for budget convergence).
//      Per fork: crotch cap ≈ N_kids tris (1 triangle per adjacent pair).
//      N_collar is angle-adaptive (2-5); k_n_collar_est=3 covers the mean.
// `culled` (when non-empty) is length skel.nodes.size(); 1 means "merged —
// skip bark emission, retain for leaf placement". Mirroring both
// contributions matters: underestimate → merge_shortest_branches stops too
// early → actual mesh overshoots the budget by the un-counted stitches.
int estimate_tris(const TreeSkeleton&         skel,
                  const PerOrderRadial&       r,
                  const std::vector<uint8_t>& culled)
{
    long long tris = 0;

    // (1) Tube tris.
    for (size_t i = 1; i < skel.nodes.size(); ++i) {
        if (!culled.empty() && culled[i]) continue;
        const auto& node = skel.nodes[i];
        if (node.parent_index < 0) continue;
        const float seg_len = branch_length(skel, i);
        if (seg_len < 1e-5f) continue;

        int N = radial_for_depth(node.depth, r);
        if (N == 0) continue;  // legacy per-order cull
        if (N < 3) N = 3;       // build_bark_mesh floor

        const int axial_segs = std::max(1, int(std::floor(seg_len / k_axial_segment_length_m)));
        tris += static_cast<long long>(axial_segs) * static_cast<long long>(N) * 2LL;
    }

    // (2) Collar mesh tris (replaces old fork-stitch tris).
    // Per surviving child at a fork with sufficient sector allocation:
    //   - (n_collar-1) inter-collar quad strips, each N_p*2 tris
    //   - 1 last-collar → child s=0 connection: strip N_p*2 or bipartite N_p+N_c-2
    //   - sector stitch: parent sector → first collar ring (bipartite)
    // Per fork: crotch cap ≈ N_kids tris.
    // 4B-A: fork_blend.cpp now emits collars whenever !sector.empty() (including
    // 1-vertex sectors on low-radial L1/L2/shrub forks), so every surviving
    // child at a fork contributes collar triangles. k_n_collar_est = 2 (+ 10%
    // margin) lands every species inside [floor, budget] across L0/L1/L2.
    constexpr int k_n_collar_est = 2;
    std::vector<std::vector<int>> children(skel.nodes.size());
    for (size_t i = 1; i < skel.nodes.size(); ++i) {
        const int p = skel.nodes[i].parent_index;
        if (p >= 0) children[size_t(p)].push_back(int(i));
    }
    for (size_t F = 0; F < skel.nodes.size(); ++F) {
        if (children[F].size() < 2u) continue;                  // not a fork zone
        if (skel.nodes[F].parent_index < 0) continue;           // root fork has no parent rim — skipped in apply_skin_rim_blend
        if (!culled.empty() && culled[F]) continue;             // fork node itself culled → no parent rim

        int N_p = radial_for_depth(skel.nodes[F].depth, r);
        if (N_p == 0) continue;
        if (N_p < 3) N_p = 3;

        int collar_children = 0;
        for (int ci : children[F]) {
            if (!culled.empty() && culled[size_t(ci)]) continue;
            int N_c = radial_for_depth(skel.nodes[size_t(ci)].depth, r);
            if (N_c == 0) continue;
            if (N_c < 3) N_c = 3;

            ++collar_children;
            // Inter-collar quad strips: (n_collar-1) × N_p × 2
            tris += static_cast<long long>(k_n_collar_est - 1) * static_cast<long long>(N_p) * 2LL;
            // Last-collar → child: strip when N matches, bipartite otherwise.
            if (N_c == N_p)
                tris += static_cast<long long>(N_p) * 2LL;
            else
                tris += static_cast<long long>(N_p) + static_cast<long long>(N_c) - 2LL;
        }
        if (collar_children > 0) {
            // Sector stitch (parent rim → first collar ring): bipartite sum
            // Σ(sector_k + N_p - 2) = N_p + collar_children*(N_p - 2)
            tris += static_cast<long long>(N_p) + static_cast<long long>(collar_children) * (static_cast<long long>(N_p) - 2LL);
            // Crotch cap: ~collar_children tris
            tris += static_cast<long long>(collar_children);
        }
    }

    // (3) C12 P3 — tip end-cap tris: N triangles per leaf node (fan to centroid).
    for (size_t i = 1; i < skel.nodes.size(); ++i) {
        if (!culled.empty() && culled[i]) continue;
        if (skel.nodes[i].parent_index < 0) continue;
        // Count children that survive culling.
        int nc = 0;
        for (int ci : children[i]) {
            if (!culled.empty() && culled[size_t(ci)]) continue;
            ++nc;
        }
        if (nc > 0) continue; // not a leaf
        int N = radial_for_depth(skel.nodes[i].depth, r);
        if (N == 0) continue;
        if (N < 3) N = 3;
        tris += N;
    }

    // Conservative 10% safety margin — the collar mesh estimator systematically
    // underestimates actual tri counts (angle-adaptive collar ring counts,
    // bipartite stitch geometry, etc.). Overestimating is safe (allocator picks
    // slightly lower radials → actual mesh guaranteed under budget).
    tris = tris + tris / 10;
    return tris > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max() : int(tris);
}

void scale_radial(PerOrderRadial& r, float k) {
    auto apply = [&](int& v) {
        if (v == 0) return;  // already culled (legacy)
        const int scaled = int(std::floor(float(v) * k + 0.5f));
        v = std::max(3, scaled);  // floor matches build_bark_mesh clamp
    };
    apply(r.trunk);
    apply(r.order1);
    apply(r.order2);
    apply(r.order3plus);
}

// 4B-A — topology-preserving bottom-up tip-inward peeling.
// Maintains surviving_children[u] for every node and peels ONLY current tips
// (surviving_children[u] == 0), protecting root 0 and the lower depth==0 trunk
// up to the first surviving fork. Guarantees skeleton ancestor closure:
//   forall i >= 1: !out_mask[i] => !out_mask[parent(i)]
// Deterministic priority order: (-depth, radius, seg_length, index) so outermost
// thin short twigs peel first without ever severing a live trunk or branch.
void merge_shortest_branches(const TreeSkeleton&    skel,
                             const PerOrderRadial&  r,
                             int                    budget_tris,
                             std::vector<uint8_t>&  out_mask)
{
    const size_t N = skel.nodes.size();
    out_mask.assign(N, 0u);
    if (N <= 1u) return;

    int last_est = estimate_tris(skel, r, out_mask);
    if (last_est <= budget_tris) return;

    std::vector<int> surviving_children(N, 0);
    std::vector<std::vector<size_t>> children(N);
    for (size_t i = 1; i < N; ++i) {
        const int p = skel.nodes[i].parent_index;
        if (p >= 0 && static_cast<size_t>(p) < N) {
            ++surviving_children[static_cast<size_t>(p)];
            children[static_cast<size_t>(p)].push_back(i);
        }
    }

    // Protect root 0 and the lower depth==0 trunk chain up to (and including)
    // the first fork so extreme budgets can never amputate the trunk base.
    std::vector<uint8_t> protected_trunk(N, 0u);
    protected_trunk[0] = 1u;
    {
        size_t cur = 0;
        while (true) {
            // Find depth==0 children of cur.
            size_t next_trunk = N;
            int total_kids = surviving_children[cur];
            for (size_t ci : children[cur]) {
                if (skel.nodes[ci].depth == 0) {
                    next_trunk = ci;
                    break;
                }
            }
            if (total_kids >= 2 || next_trunk >= N) break;
            protected_trunk[next_trunk] = 1u;
            cur = next_trunk;
        }
    }

    struct Entry {
        int    depth;
        float  radius;
        float  seg_length;
        size_t index;
    };
    // Min-heap ordered by (-depth, radius, seg_length, index):
    // return true when `a` has LOWER peel priority than `b` (i.e. `b` peels first).
    struct PeelLater {
        bool operator()(const Entry& a, const Entry& b) const noexcept {
            if (a.depth != b.depth)           return a.depth < b.depth;            // deeper peels first
            if (a.radius != b.radius)         return a.radius > b.radius;          // thinner peels first
            if (a.seg_length != b.seg_length) return a.seg_length > b.seg_length;  // shorter peels first
            return a.index > b.index;                                              // deterministic tiebreak
        }
    };

    std::priority_queue<Entry, std::vector<Entry>, PeelLater> pq;
    auto make_entry = [&](size_t idx) -> Entry {
        return Entry{
            skel.nodes[idx].depth,
            skel.nodes[idx].radius,
            branch_length(skel, idx),
            idx
        };
    };

    for (size_t i = 1; i < N; ++i) {
        if (skel.nodes[i].parent_index < 0) continue;
        if (protected_trunk[i]) continue;
        if (surviving_children[i] == 0) {
            pq.push(make_entry(i));
        }
    }

    constexpr int k_recheck_interval = 16;
    int merged_since_check = 0;

    while (!pq.empty()) {
        const size_t u = pq.top().index;
        pq.pop();
        if (out_mask[u] || protected_trunk[u] || surviving_children[u] != 0) continue;

        out_mask[u] = 1u;  // peeled tip: no bark, retained for leaf placement
        const int p = skel.nodes[u].parent_index;
        if (p >= 0 && static_cast<size_t>(p) < N) {
            const size_t pu = static_cast<size_t>(p);
            if (surviving_children[pu] > 0) --surviving_children[pu];
            if (pu > 0 && surviving_children[pu] == 0 && !out_mask[pu] && !protected_trunk[pu]) {
                pq.push(make_entry(pu));
            }
        }

        ++merged_since_check;
        if (merged_since_check >= k_recheck_interval) {
            merged_since_check = 0;
            last_est = estimate_tris(skel, r, out_mask);
            if (last_est <= budget_tris) return;
        }
    }
    last_est = estimate_tris(skel, r, out_mask);
    (void)last_est;
}

} // anonymous namespace

PerOrderRadial allocate_radial_for_lod(const TreeSkeleton&    skel,
                                       int                    budget_tris,
                                       const PerOrderRadial&  target,
                                       std::vector<uint8_t>*  out_culled_node_mask,
                                       int*                   out_culled_lowest_order)
{
    PerOrderRadial r = target;
    if (out_culled_lowest_order) *out_culled_lowest_order = -1;
    if (out_culled_node_mask) out_culled_node_mask->clear();

    std::vector<uint8_t> empty_mask;

    // Pass 1+2+3: proportional cut — scale every order by sqrt(budget/estimate).
    // Iterating 3 passes lets the N≥3 floor's nonlinearity converge.
    for (int pass = 0; pass < 3; ++pass) {
        const int est = estimate_tris(skel, r, empty_mask);
        if (est <= budget_tris) return r;
        const float ratio = float(budget_tris) / float(est);
        if (ratio >= 1.0f) return r;
        const float k = std::sqrt(ratio);
        scale_radial(r, k);
    }

    // Still over budget. Preferred path: merge-by-length — caller passed
    // a mask buffer; fill it with shortest-first merges. Merged branches
    // suppress bark but retain skeleton nodes for leaf placement.
    if (out_culled_node_mask) {
        merge_shortest_branches(skel, r, budget_tris, *out_culled_node_mask);
        return r;
    }

    // Fallback path (legacy P4): no mask buffer → cull-by-order. Drop
    // order3+ first; if still over, order2; then order1. Trunk never culled.
    int culled = -1;
    int* depth_targets[3] = { &r.order3plus, &r.order2, &r.order1 };
    int  depth_markers[3] = { 3, 2, 1 };
    for (int i = 0; i < 3; ++i) {
        if (estimate_tris(skel, r, empty_mask) <= budget_tris) break;
        if (*depth_targets[i] != 0) {
            *depth_targets[i] = 0;
            culled = depth_markers[i];
        }
    }
    if (out_culled_lowest_order) *out_culled_lowest_order = culled;
    return r;
}

}  // namespace treegen
