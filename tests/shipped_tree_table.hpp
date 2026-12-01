// Shipped-tree seed table and upper-bound budget ceilings for [ledger] / [skeleton]
// property checks (non-stall, no stacked geometry, growth progress, vertex ceilings).
#pragma once

#include <array>
#include <cstdint>

namespace treegen::shipped_table {

struct Row {
    const char* species;
    uint64_t    seed;  // CLI seed; seed_effective = seed ^ scenario_fnv
};

// Species oak, maple, birch, pine x seeds 7, 42, 123, 999, as the stage builds them.
inline constexpr std::array<Row, 16> k_rows = {{
    {"oak",   7},
    {"oak",   42},
    {"oak",   123},
    {"oak",   999},
    {"maple", 7},
    {"maple", 42},
    {"maple", 123},
    {"maple", 999},
    {"birch", 7},
    {"birch", 42},
    {"birch", 123},
    {"birch", 999},
    {"pine",  7},
    {"pine",  42},
    {"pine",  123},
    {"pine",  999},
}};

// Upper-bound vertex ceilings summed over the 16 shipped trees, per level 0..2
// (updated in lockstep for Phase 4B-A bark peeling + Phase 4B-B L1/L2 canopy area
// conservation: L1 subsample 0.30->0.48, L2 subsample 0.14->0.28).
inline constexpr std::array<long long, 3> k_t0_vertex_sum      = {303508, 98706, 44988};
inline constexpr std::array<long long, 3> k_t0_bark_vertex_sum = {165052, 39114, 10260};
inline constexpr std::array<long long, 3> k_t0_leaf_vertex_sum = {138456, 59592, 34728};

// Largest leaf_max_vertices_on_one_host at any level on a clean shipped tree:
// [0] card species (birch, maple, oak, pine), [1] strip species.
inline constexpr std::array<int, 2> k_t0_clean_max_host_vertices = {12, 12};

// Per-species bounds over the 36-seed set (0..32, 42, 123, 999).
struct SpeciesRow {
    const char* species;
    int         k_t0_stalled_seeds;  // historical stalled count; >0 selects side-branch > retired check
    int         k_t0_max_children;   // base child-count bound before stall side branches
    long long   k_t0_consumed_sum;   // minimum attractors_consumed summed over the 36-seed set
};

inline constexpr std::array<SpeciesRow, 4> k_species = {{
    {"oak",   36, 3, 21348},
    {"maple", 29, 3, 24863},
    {"birch", 5,  3, 17994},
    {"pine",  11, 3, 7703},
}};

inline constexpr std::array<uint64_t, 36> k_seed_set = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 42, 123, 999,
};

}  // namespace treegen::shipped_table
