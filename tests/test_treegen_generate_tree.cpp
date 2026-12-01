// treegen::generate_tree invariants: every tracked tree scenario produces a valid,
// deterministic GLB, and the 16 shipped trees (4 registry species x 4 seeds) stay
// under the 96 MB total GLB disk-size budget.
#include "../external/catch2/catch.hpp"
#include "generated_trees.hpp"
#include "test_support_paths.hpp"

#include "../generate_tree.hpp"
#include "../scenario.hpp"
#include "../species_registry.hpp"

#include <array>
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
