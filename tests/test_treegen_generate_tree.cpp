// treegen::generate_tree invariants: every tracked tree scenario produces a valid,
// deterministic GLB, and the 16 shipped trees (4 registry species x 4 seeds) stay
// under the 96 MB total GLB disk-size budget.
#include "../external/catch2/catch.hpp"
#include "generated_trees.hpp"
#include "test_support_paths.hpp"

#include "../det_rng.hpp"
#include "../generate_tree.hpp"
#include "../scenario.hpp"
#include "../species_registry.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

TEST_CASE("[treegen_generate_tree] every tracked tree scenario produces a valid deterministic GLB",
          "[treegen][treegen_generate_tree]") {
    namespace tsp = rynx::test_support;

    std::vector<std::string> scenarios;
    for (const auto& e : std::filesystem::directory_iterator(tsp::treegen_root() / "scenarios")) {
        if (e.path().extension() != ".json") continue;
        if (treegen::load_scenario(e.path().string()).kind != "tree") continue;
        const std::string stem = e.path().stem().string();  // c3_<species>
        INFO("tracked scenario " << stem);
        REQUIRE(stem.rfind("c3_", 0) == 0);
        scenarios.push_back(stem.substr(3));
    }
    REQUIRE(scenarios.size() >= 4u);

    // Every registry species must be covered by a tracked tree scenario.
    const std::set<std::string> tracked_set(scenarios.begin(), scenarios.end());
    for (const auto& name : treegen::get_species_names()) {
        INFO("registry species " << name);
        CHECK(tracked_set.count(name) == 1u);
    }

    for (const auto& sp : scenarios) {
        const treegen::GeneratedTree& g = tsp::generated_tree(sp, 42);
        INFO("species=" << sp << " bytes=" << g.glb.size());
        REQUIRE(g.glb.size() > 1000u);
        REQUIRE(std::memcmp(g.glb.data(), "glTF", 4) == 0);
        CHECK(!g.lods.empty());
    }

    // Determinism: a fresh generation reproduces the cached GLB byte-for-byte.
    const treegen::GeneratedTree fresh = treegen::generate_tree(tsp::load_species_scenario("oak"), 42);
    CHECK(fresh.glb == tsp::generated_tree("oak", 42).glb);
}

TEST_CASE("[treegen_generate_tree] 16-entry shipped species x seed GLB library stays under 192 MB",
          "[treegen][treegen_generate_tree]") {
    namespace tsp = rynx::test_support;
    const auto species = treegen::get_species_names();
    REQUIRE(species.size() == 4u);

    constexpr uint64_t k_seeds[] = { 42, 123, 7, 999 };
    size_t total_glb_bytes = 0;
    for (const auto& sp : species) {
        for (const uint64_t seed : k_seeds) {
            const treegen::GeneratedTree& g = tsp::generated_tree(sp, seed);
            INFO("species=" << sp << " seed=" << seed << " bytes=" << g.glb.size());
            REQUIRE(g.glb.size() > 1000u);
            REQUIRE(std::memcmp(g.glb.data(), "glTF", 4) == 0);
            total_glb_bytes += g.glb.size();
        }
    }
    // Vision gate D1 (updated Phase 4B): disk size < 192 MB across the 16 shipped trees
    // (includes _RYNX_LOD, _RYNX_CROWN_VOLUME bricks, and _RYNX_OCTA 3x 1024^2 lossless PNGs).
    INFO("total_glb_bytes=" << total_glb_bytes);
    REQUIRE(total_glb_bytes < 192u * 1024u * 1024u);
}

// --species <name> resolves to c3_<name>.json: the registry path and the
// scenario path are one generation, not two rows that could drift.
TEST_CASE("[treegen_generate_tree] species registry path equals the scenario path",
          "[treegen][treegen_generate_tree]") {
    namespace tsp = rynx::test_support;
    for (const auto& name : treegen::get_species_names()) {
        const std::string via_registry = treegen::get_scenario_path(tsp::treegen_root(), name);
        INFO("species " << name);
        REQUIRE_FALSE(via_registry.empty());
        CHECK(std::filesystem::equivalent(via_registry, tsp::treegen_file("scenarios/c3_" + name + ".json")));
    }
}

TEST_CASE("[treegen_generate_tree] cross-seed bark/leaf image dedup and bark sampler REPEAT U+V",
          "[treegen][treegen_generate_tree][treegen_bark_b1]") {
    namespace tsp = rynx::test_support;
    const treegen::GeneratedTree& g42  = tsp::generated_tree("oak", 42);
    const treegen::GeneratedTree& g123 = tsp::generated_tree("oak", 123);

    // Same species across seeds produces byte-identical bark (0..3) and leaf (4..7) PNGs.
    REQUIRE(g42.images.size()  == 8u);
    REQUIRE(g123.images.size() == 8u);
    for (size_t i = 0; i < 8u; ++i) {
        INFO("image index " << i);
        REQUIRE(g42.images[i].png_bytes == g123.images[i].png_bytes);
    }

    // Per-tree geometry & seam_offset_rad UVs still differ across seeds.
    REQUIRE(!g42.lods.empty());
    REQUIRE(!g123.lods.empty());
    REQUIRE(g42.lods[0].mesh.uvs != g123.lods[0].mesh.uvs);

    // GLB JSON chunk pins Bark Sampler 0 to REPEAT U+V (wrapS=10497, wrapT=10497)
    // for the periodic 2D torus bark maps + cumulative root-to-tip v_axial.
    REQUIRE(g42.glb.size() > 20u);
    uint32_t json_len = 0;
    std::memcpy(&json_len, g42.glb.data() + 12, 4);
    REQUIRE(20u + json_len <= g42.glb.size());
    const std::string_view json_sv(reinterpret_cast<const char*>(g42.glb.data() + 20), json_len);
    REQUIRE(json_sv.find(R"("samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497})")
            != std::string_view::npos);
}

TEST_CASE("[treegen_botanical] WallSheet, HangingCurtain, and 4 botanical leaf shapes",
          "[treegen][treegen_generate_tree][treegen_botanical]") {
    using namespace treegen;

    auto make_scenario = [](const char* name, EnvelopeShape env_shape, LeafShape leaf_shape,
                            float height_m, float width_m, float depth_m, float grav,
                            int attractors, float growth_d, float kill_d) {
        Scenario s;
        s.kind = "tree";
        s.name = name;
        s.scenario_fnv = fnv1a64(std::string_view{name});
        s.tree.species = name;
        s.tree.height_m = height_m;
        s.tree.trunk_base_radius_m = 0.012f;
        s.tree.envelope.shape = env_shape;
        s.tree.envelope.width_m = width_m;
        s.tree.envelope.depth_m = depth_m;
        s.tree.branching.attractor_count = attractors;
        s.tree.branching.growth_distance = growth_d;
        s.tree.branching.kill_distance = kill_d;
        s.tree.branching.crown_base_fraction = 0.04f;
        s.tree.branching.min_branch_radius_m = 0.0025f;
        s.tree.tropisms.gravitropism = grav;
        s.tree.leaves.geometry_type = LeafGeometryType::ClusterCard;
        s.tree.leaves.shape = leaf_shape;
        s.tree.leaves.leaf_size_m = 0.16f;
        s.tree.leaves.cluster_count_per_tip = 3;
        s.tree.leaves.leaf_min_branch_depth = 0;
        s.tree.leaves.leaf_density_per_meter = 14.0f;
        s.tree.leaves.shell_fraction = 0.0f;
        s.tree.leaves.lod_leaf_triangle_budget = {600, 300, 140, 0};
        return s;
    };

    // 1. WallSheet + IvyBroadleaf: strictly y > 0 across all bark & leaf vertices in every LOD.
    const Scenario wall_s = make_scenario(
        "wall_ivy_test", EnvelopeShape::WallSheet, LeafShape::IvyBroadleaf,
        3.15f, 1.70f, 0.22f, 0.08f, 120, 0.14f, 0.20f);
    const GeneratedTree wall_g = generate_tree(wall_s, 42);
    REQUIRE(wall_g.glb.size() > 1000u);
    REQUIRE(wall_g.lods.size() == 3u);
    REQUIRE(wall_g.lods[0].has_leaves);
    REQUIRE(wall_g.crown_volume.has_value());
    REQUIRE(wall_g.crown_volume->cell_m <= 0.125f);
    for (const auto& lod : wall_g.lods) {
        for (size_t i = 0; i < lod.mesh.positions.size() / 3; ++i) {
            REQUIRE(lod.mesh.positions[i * 3 + 1] > 0.0f);
            REQUIRE(lod.wind_weights_packed[i * 4 + 2] >= 242u); // [P0-3] >= 0.95
        }
        for (size_t i = 0; i < lod.leaf_positions.size() / 3; ++i) {
            REQUIRE(lod.leaf_positions[i * 3 + 1] > 0.0f);
        }
    }

    // 2. HangingCurtain + HangingVineLeaf: strictly y > 0 AND z <= 0 across all LODs; top anchor rooted.
    const Scenario hang_s = make_scenario(
        "hanging_vine_test", EnvelopeShape::HangingCurtain, LeafShape::HangingVineLeaf,
        1.65f, 1.35f, 0.20f, -0.25f, 90, 0.12f, 0.18f);
    const GeneratedTree hang_g = generate_tree(hang_s, 42);
    REQUIRE(hang_g.glb.size() > 1000u);
    REQUIRE(hang_g.lods[0].has_leaves);
    bool has_deep_hang = false;
    bool has_pinned_anchor = false;
    for (const auto& lod : hang_g.lods) {
        for (size_t i = 0; i < lod.mesh.positions.size() / 3; ++i) {
            const float y = lod.mesh.positions[i * 3 + 1];
            const float z = lod.mesh.positions[i * 3 + 2];
            REQUIRE(y > 0.0f);
            REQUIRE(z <= 1e-5f);
            if (z < -0.5f) has_deep_hang = true;
            if (std::abs(z) < 0.01f && lod.wind_weights_packed[i * 4 + 0] == 0u)
                has_pinned_anchor = true;
            REQUIRE(lod.wind_weights_packed[i * 4 + 2] >= 242u);
        }
        for (size_t i = 0; i < lod.leaf_positions.size() / 3; ++i) {
            REQUIRE(lod.leaf_positions[i * 3 + 1] > 0.0f);
            REQUIRE(lod.leaf_positions[i * 3 + 2] <= 1e-5f);
        }
    }
    REQUIRE(has_deep_hang);
    REQUIRE(has_pinned_anchor);

    // 3. Hydroponic FernFrond + HydroBroadleaf: adaptive fine CrownVolume cells + shared 2nd botanical atlas.
    const Scenario fern_s = make_scenario(
        "hydro_fern_test", EnvelopeShape::Fan, LeafShape::FernFrond,
        0.46f, 0.58f, 0.22f, 0.05f, 36, 0.05f, 0.08f);
    const Scenario broad_s = make_scenario(
        "hydro_broad_test", EnvelopeShape::OblateSpheroid, LeafShape::HydroBroadleaf,
        0.42f, 0.52f, 0.22f, 0.05f, 34, 0.05f, 0.08f);
    const GeneratedTree fern_g  = generate_tree(fern_s, 42);
    const GeneratedTree broad_g = generate_tree(broad_s, 42);
    REQUIRE(fern_g.lods[0].has_leaves);
    REQUIRE(broad_g.lods[0].has_leaves);
    REQUIRE(fern_g.crown_volume.has_value());
    REQUIRE(fern_g.crown_volume->cell_m <= 0.08f);

    // All 4 botanical species deduplicate to ONE shared 2nd 4x4 Botanical Atlas PNG set,
    // strictly distinct from the 4x4 Boreal Atlas.
    REQUIRE(wall_g.images.size()  == 8u);
    REQUIRE(hang_g.images.size()  == 8u);
    REQUIRE(fern_g.images.size()  == 8u);
    REQUIRE(broad_g.images.size() == 8u);
    for (size_t idx = 4; idx < 8; ++idx) {
        REQUIRE(wall_g.images[idx].png_bytes == hang_g.images[idx].png_bytes);
        REQUIRE(wall_g.images[idx].png_bytes == fern_g.images[idx].png_bytes);
        REQUIRE(wall_g.images[idx].png_bytes == broad_g.images[idx].png_bytes);
    }
    const auto& oak_g = rynx::test_support::generated_tree("oak", 42);
    REQUIRE(fern_g.images[4].png_bytes != oak_g.images[4].png_bytes);
}
