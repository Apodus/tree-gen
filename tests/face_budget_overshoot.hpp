// Known bark-budget overshoot (tree-budget T1, gate G1g, ruling R-T1-budget 2026-11-18).
//
// Defect: face_budget's estimator under-counts some skeletons, so the emitted
// bark exceeds LodBudget. With the grower stall removed (T1) the regrown oaks show
// it; oak_7 L0, oak_999 L0 and maple_7 L0 (25,033 > 24,000; 22,015 after T1, so
// no row) already overshot on main, unseen because the budget cases built seed 42
// only. Owner: epic 01M7QJGBAQ3CXEJTSCNR31KHCP. Deleted by
// tree-budget T2 (exact budget): its gate is "this table is gone and every tree
// is within budget".
//
// The one rule, applied by BarkBudgetCheck: a listed (tree, options, level) must
// EQUAL its measured value and be over budget (growth, shrinkage, or a row that is
// within budget are all red); an unlisted one must be within budget.
#pragma once

#include "../external/catch2/catch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace treegen::face_budget_overshoot {

// Options sets: "tool" = as rynx-treegen and the stage build (seam offset, root
// flare, shoulder); "test" = the budget cases' BarkMeshOptions (seam 0, defaults).
// Fork-blend stitch counts follow vertex angles, so the two differ by a few triangles.
struct Row {
    const char* species;
    uint64_t    seed;
    const char* options;
    int         level;
    int         bark_triangles;
};

// Phase 4B-A (topology-preserving tip-inward peeling + accurate low-radial collar
// accounting in face_budget.cpp) eliminated every bark-budget overshoot across all
// 16 shipped trees x 3 LODs (both tool and test options) and all 8 shrubs.
inline constexpr std::span<const Row> k_face_budget_overshoot{};

class BarkBudgetCheck {
public:
    explicit BarkBudgetCheck(const char* options) : m_options(options) {}

    void check(const std::string& species, uint64_t seed, int level, int measured, int budget) {
        INFO(species << "_" << seed << " options=" << m_options << " L" << level << " bark_triangles=" << measured
                     << " budget=" << budget);
        for (size_t i = 0; i < k_face_budget_overshoot.size(); ++i) {
            const Row& r = k_face_budget_overshoot[i];
            if (species != r.species || seed != r.seed || level != r.level || std::strcmp(r.options, m_options) != 0)
                continue;
            m_visited.push_back(i);
            std::printf("G1g overshoot %s_%llu %s L%d measured %d listed %d budget %d\n", r.species,
                        (unsigned long long)seed, m_options, level, measured, r.bark_triangles, budget);
            CHECK(measured == r.bark_triangles);  // the listed value is exact
            CHECK(r.bark_triangles > budget);     // a listed row within budget is a stale exemption
            return;
        }
        if (measured > budget)
            std::printf("G1g UNLISTED OVER BUDGET %s_%llu %s L%d measured %d budget %d\n", species.c_str(),
                        (unsigned long long)seed, m_options, level, measured, budget);
        CHECK(measured <= budget);
    }

    // For a case that builds every tree of its options set: every row of that set was seen.
    void require_every_row_visited() const {
        for (size_t i = 0; i < k_face_budget_overshoot.size(); ++i) {
            if (std::strcmp(k_face_budget_overshoot[i].options, m_options) != 0) continue;
            INFO("row " << i << " " << k_face_budget_overshoot[i].species << "_" << k_face_budget_overshoot[i].seed
                        << " L" << k_face_budget_overshoot[i].level << " was never built");
            CHECK(std::find(m_visited.begin(), m_visited.end(), i) != m_visited.end());
        }
    }

private:
    const char*         m_options;
    std::vector<size_t> m_visited;
};

}  // namespace treegen::face_budget_overshoot
