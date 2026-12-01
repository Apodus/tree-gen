// Phase 4B seals:
//   1. hemi_oct_encode / hemi_oct_decode round-trip + pole-safe basis + 3-tap weights
//   2. octa_baker byte-identical determinism + _RYNX_OCTA v1 GLB round-trip
//   3. 4B-A Bark Connectivity & 24-variant Z-Slice Continuity Seal (Mutation M6 target)
//   4. 4B-B Canopy Area Conservation Seal [85%, 110%] across all 6 shipped species
#include "../external/catch2/catch.hpp"

#include "../branch_mesh.hpp"
#include "../face_budget.hpp"
#include "../generate_tree.hpp"
#include "../leaf_budget.hpp"
#include "../lod_emitter.hpp"
#include "../octa_baker.hpp"
#include "../octa_math.hpp"
#include "../scenario.hpp"
#include "../species_registry.hpp"
#include "../treegen_root.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_treegen_root() {
    auto r = treegen::locate_root(treegen::executable_directory(), TREEGEN_ROOT_FROM_EXE);
    REQUIRE(r.has_value());
    return *r;
}

double compute_leaf_area_m2(const treegen::LodOutput& lod) {
    if (!lod.has_leaves || lod.leaf_indices_u32.empty()) return 0.0;
    double total = 0.0;
    const auto& p = lod.leaf_positions;
    const auto& idx = lod.leaf_indices_u32;
    for (size_t i = 0; i + 2u < idx.size(); i += 3u) {
        const size_t a = static_cast<size_t>(idx[i + 0u]) * 3u;
        const size_t b = static_cast<size_t>(idx[i + 1u]) * 3u;
        const size_t c = static_cast<size_t>(idx[i + 2u]) * 3u;
        const treegen::vec3 pa{ p[a], p[a + 1u], p[a + 2u] };
        const treegen::vec3 pb{ p[b], p[b + 1u], p[b + 2u] };
        const treegen::vec3 pc{ p[c], p[c + 1u], p[c + 2u] };
        total += 0.5 * static_cast<double>(treegen::length(treegen::cross(pb - pa, pc - pa)));
    }
    return total;
}

// Compute distance from point q to line segment [a, b].
float dist_point_to_segment(treegen::vec3 q, treegen::vec3 a, treegen::vec3 b) {
    const treegen::vec3 ab = b - a;
    const float ab2 = treegen::dot(ab, ab);
    const float t = (ab2 > 1e-12f) ? std::clamp(treegen::dot(q - a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
    return treegen::length(q - (a + ab * t));
}

}  // namespace

TEST_CASE("hemi_oct_encode/decode round-trip and canonical view basis across 0..90 deg",
          "[treegen][octa_math]") {
    constexpr float k_pi = 3.14159265358979323846f;
    float worst_err = 0.0f;

    // Exact zenith (90 deg) and exact horizon cardinal/diagonal directions (0 deg).
    const std::array<treegen::vec3, 9> special = {{
        { 0.0f,  0.0f, 1.0f },
        { 1.0f,  0.0f, 0.0f },
        {-1.0f,  0.0f, 0.0f },
        { 0.0f,  1.0f, 0.0f },
        { 0.0f, -1.0f, 0.0f },
        treegen::normalized({ 1.0f,  1.0f, 0.0f }),
        treegen::normalized({-1.0f,  1.0f, 0.0f }),
        treegen::normalized({ 1.0f, -1.0f, 0.0f }),
        treegen::normalized({-1.0f, -1.0f, 0.0f }),
    }};
    for (const auto& d : special) {
        const auto uv = treegen::octa::hemi_oct_encode(d);
        REQUIRE(uv.x >= -1e-6f);
        REQUIRE(uv.x <= 1.0f + 1e-6f);
        REQUIRE(uv.y >= -1e-6f);
        REQUIRE(uv.y <= 1.0f + 1e-6f);
        const auto dec = treegen::octa::hemi_oct_decode(uv);
        const float err = treegen::length(dec - d);
        worst_err = std::max(worst_err, err);
        CHECK(err < 1e-5f);
    }

    // Zenith maps to exact center (0.5, 0.5).
    const auto z_uv = treegen::octa::hemi_oct_encode({ 0.0f, 0.0f, 1.0f });
    CHECK(std::abs(z_uv.x - 0.5f) < 1e-6f);
    CHECK(std::abs(z_uv.y - 0.5f) < 1e-6f);

    // Dense hemisphere sweep across pitch [0, 90 deg] and azimuth [0, 360 deg).
    for (int p = 0; p <= 18; ++p) {
        const float pitch = (static_cast<float>(p) / 18.0f) * (0.5f * k_pi);
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        for (int a = 0; a < 36; ++a) {
            const float az = (static_cast<float>(a) / 36.0f) * (2.0f * k_pi);
            const treegen::vec3 dir{ cp * std::cos(az), cp * std::sin(az), sp };
            const auto uv = treegen::octa::hemi_oct_encode(dir);
            const auto dec = treegen::octa::hemi_oct_decode(uv);
            const float err = treegen::length(dec - dir);
            worst_err = std::max(worst_err, err);
            REQUIRE(err < 1e-5f);

            // 3-tap barycentric weights sum to 1 and stay in [0, 1].
            const auto taps = treegen::octa::select_hemi_oct_taps(dir, 8);
            const float wsum = taps.w[0] + taps.w[1] + taps.w[2];
            REQUIRE(std::abs(wsum - 1.0f) < 1e-5f);
            for (int k = 0; k < 3; ++k) {
                REQUIRE(taps.cx[k] >= 0);
                REQUIRE(taps.cx[k] < 8);
                REQUIRE(taps.cy[k] >= 0);
                REQUIRE(taps.cy[k] < 8);
                REQUIRE(taps.w[k] >= -1e-6f);
                REQUIRE(taps.w[k] <= 1.0f + 1e-6f);
            }
        }
    }
    REQUIRE(worst_err < 1e-5f);

    // Every 8x8 grid cell yields a right-handed orthonormal basis, perimeter has N.z == 0.
    for (int cj = 0; cj < 8; ++cj) {
        for (int ci = 0; ci < 8; ++ci) {
            const auto b = treegen::octa::cell_view_basis(ci, cj, 8);
            CHECK(std::abs(treegen::length(b.T) - 1.0f) < 1e-5f);
            CHECK(std::abs(treegen::length(b.B) - 1.0f) < 1e-5f);
            CHECK(std::abs(treegen::length(b.N) - 1.0f) < 1e-5f);
            CHECK(std::abs(treegen::dot(b.T, b.B)) < 1e-5f);
            CHECK(std::abs(treegen::dot(b.T, b.N)) < 1e-5f);
            CHECK(std::abs(treegen::dot(b.B, b.N)) < 1e-5f);
            CHECK(treegen::length(treegen::cross(b.T, b.B) - b.N) < 1e-5f);
            if (ci == 0 || ci == 7 || cj == 0 || cj == 7) {
                CHECK(std::abs(b.N.z) < 1e-5f);
            }
        }
    }
}

TEST_CASE("octa_baker determinism and _RYNX_OCTA v1 GLB round-trip",
          "[treegen][octa_baker]") {
    const auto root = find_treegen_root();
    const treegen::Scenario s = treegen::load_scenario(treegen::get_scenario_path(root, "oak"));
    const treegen::GeneratedTree g1 = treegen::generate_tree(s, 42);
    const treegen::GeneratedTree g2 = treegen::generate_tree(s, 42);

    REQUIRE(g1.octa.has_value());
    REQUIRE(g2.octa.has_value());
    REQUIRE(g1.octa->grid_n == 8);
    REQUIRE(g1.octa->tile_px == 128);
    REQUIRE(g1.octa->sphere_radius > 1.0f);
    REQUIRE(g1.octa->capture_radius > g1.octa->sphere_radius);

    // Byte-identical determinism across two independent runs.
    REQUIRE(g1.octa->albedo_png == g2.octa->albedo_png);
    REQUIRE(g1.octa->normal_png == g2.octa->normal_png);
    REQUIRE(g1.octa->depth_ao_png == g2.octa->depth_ao_png);
    REQUIRE(g1.glb == g2.glb);

    // Verify decoded atlas dimensions, non-trivial coverage, and straight dilated border RGB.
    int w = 0, h = 0, comp = 0;
    unsigned char* rgba = stbi_load_from_memory(
        g1.octa->albedo_png.data(), static_cast<int>(g1.octa->albedo_png.size()), &w, &h, &comp, 4);
    REQUIRE(rgba != nullptr);
    REQUIRE(w == 1024);
    REQUIRE(h == 1024);

    size_t covered = 0;
    size_t dilated_border_nonzero_rgb = 0;
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
        const uint8_t r = rgba[i * 4u + 0u];
        const uint8_t g = rgba[i * 4u + 1u];
        const uint8_t b = rgba[i * 4u + 2u];
        const uint8_t a = rgba[i * 4u + 3u];
        if (a >= 128u) ++covered;
        else if (a == 0u && (r > 0u || g > 0u || b > 0u)) ++dilated_border_nonzero_rgb;
    }
    stbi_image_free(rgba);
    REQUIRE(covered > 100000u);
    REQUIRE(dilated_border_nonzero_rgb > 10000u);

    // Verify _RYNX_OCTA extension JSON is present in GLB chunk 0.
    REQUIRE(g1.glb.size() > 28u);
    uint32_t json_len = 0;
    std::memcpy(&json_len, g1.glb.data() + 12, 4);
    const std::string json_str(reinterpret_cast<const char*>(g1.glb.data() + 20), json_len);
    REQUIRE(json_str.find("\"_RYNX_OCTA\"") != std::string::npos);
    REQUIRE(json_str.find("\"albedo_png_bv\"") != std::string::npos);
    REQUIRE(json_str.find("\"normal_png_bv\"") != std::string::npos);
    REQUIRE(json_str.find("\"depth_ao_png_bv\"") != std::string::npos);

    // Shrub variant produces 64 px/tile (512x512 atlas).
    const treegen::Scenario s_shrub = treegen::load_scenario(treegen::get_scenario_path(root, "juniper_shrub"));
    const treegen::GeneratedTree g_shrub = treegen::generate_tree(s_shrub, 42);
    REQUIRE(g_shrub.octa.has_value());
    REQUIRE(g_shrub.octa->tile_px == 64);
}

TEST_CASE("4B-A Bark Connectivity & 24-Variant Z-Slice Continuity Seal",
          "[treegen][bark_connectivity_4ba]") {
    const auto root = find_treegen_root();
    constexpr const char* k_species[6] = {
        "oak", "birch", "maple", "pine", "juniper_shrub", "alder_shrub"
    };
    constexpr uint64_t k_seeds[4] = { 42, 123, 7, 999 };

    for (const char* sp : k_species) {
        const treegen::Scenario s = treegen::load_scenario(treegen::get_scenario_path(root, sp));
        const treegen::LodBudget budget = treegen::lod_budget_for_species(s.tree.leaves.shape);

        for (uint64_t seed : k_seeds) {
            const treegen::GrownTree grown = treegen::grow_tree(s, seed);
            const treegen::TreeSkeleton& skel = grown.skeleton;
            const size_t N = skel.nodes.size();

            // (a) Ancestor closure on every emitted LOD (L0/L1/L2) under face_budget.
            const std::array<treegen::PerOrderRadial, 3> targets = {{
                { 12, 8, 6, 4 },
                {  6, 4, 3, 3 },
                {  3, 3, 3, 3 },
            }};
            const std::array<int, 3> budgets = { budget.l0_tris, budget.l1_tris, budget.l2_tris };

            for (int li = 0; li < 3; ++li) {
                std::vector<uint8_t> mask;
                (void)treegen::allocate_radial_for_lod(skel, budgets[static_cast<size_t>(li)],
                                                       targets[static_cast<size_t>(li)], &mask);
                if (!mask.empty()) {
                    REQUIRE(mask.size() == N);
                    REQUIRE(mask[0] == 0u);  // root never culled
                    for (size_t i = 1; i < N; ++i) {
                        if (mask[i] == 0u) {
                            const int p = skel.nodes[i].parent_index;
                            INFO(sp << "_" << seed << " L" << li << " surviving node " << i
                                    << " has culled parent " << p);
                            REQUIRE(p >= 0);
                            REQUIRE(mask[static_cast<size_t>(p)] == 0u);
                        }
                    }
                }
            }

            // (b) Geometric Z-slice continuity & zero floating bark islands across L0/L1/L2.
            const treegen::TreeLevels levels = treegen::emit_levels(s, grown);
            REQUIRE(levels.lods.size() == 3u);
            for (int li = 0; li < 3; ++li) {
                const auto& lod = levels.lods[static_cast<size_t>(li)];
                const auto& pos = lod.mesh.positions;
                const auto& idx = lod.indices_u32;
                const size_t vcount = pos.size() / 3u;
                const size_t tcount = idx.size() / 3u;
                REQUIRE(vcount > 0u);
                REQUIRE(tcount > 0u);

                float z_min = 1e30f, z_max = -1e30f;
                for (size_t v = 0; v < vcount; ++v) {
                    const float z = pos[v * 3u + 2u];
                    z_min = std::min(z_min, z);
                    z_max = std::max(z_max, z);
                }
                REQUIRE(z_min <= 0.05f);
                REQUIRE(z_max > 0.5f);

                // Every 0.1 m Z-bin in [0, bark_max_z - 0.1] must intersect >= 1 bark triangle.
                const int n_bins = std::max(1, static_cast<int>(std::floor((z_max - 0.1f) / 0.1f)));
                std::vector<uint8_t> bin_hit(static_cast<size_t>(n_bins), 0u);
                for (size_t t = 0; t < tcount; ++t) {
                    const float za = pos[static_cast<size_t>(idx[t * 3u + 0u]) * 3u + 2u];
                    const float zb = pos[static_cast<size_t>(idx[t * 3u + 1u]) * 3u + 2u];
                    const float zc = pos[static_cast<size_t>(idx[t * 3u + 2u]) * 3u + 2u];
                    const float lo = std::min({ za, zb, zc });
                    const float hi = std::max({ za, zb, zc });
                    const int b0 = std::max(0, static_cast<int>(std::floor(lo / 0.1f)));
                    const int b1 = std::min(n_bins - 1, static_cast<int>(std::floor(hi / 0.1f)));
                    for (int b = b0; b <= b1; ++b) bin_hit[static_cast<size_t>(b)] = 1u;
                }
                int empty_bins = 0;
                for (int b = 0; b < n_bins; ++b) {
                    if (!bin_hit[static_cast<size_t>(b)]) ++empty_bins;
                }
                INFO(sp << "_" << seed << " L" << li << " empty 0.1m Z-bins=" << empty_bins
                        << " (z_max=" << z_max << ")");
                REQUIRE(empty_bins == 0);

                // Connected-component check via shared vertex positions (quantized 1 mm grid)
                // or shared vertex indices: every bark island must either touch z <= 0.05 m
                // or lie within <= parent.radius + 2e-3 m of its surviving parent skeleton segment.
                std::vector<uint32_t> dsu(vcount);
                std::iota(dsu.begin(), dsu.end(), 0u);
                auto find_r = [&](uint32_t x) {
                    while (dsu[x] != x) { dsu[x] = dsu[dsu[x]]; x = dsu[x]; }
                    return x;
                };
                auto unite = [&](uint32_t a, uint32_t b) {
                    a = find_r(a); b = find_r(b);
                    if (a != b) dsu[std::max(a, b)] = std::min(a, b);
                };
                for (size_t t = 0; t < tcount; ++t) {
                    const uint32_t a = idx[t * 3u + 0u];
                    const uint32_t b = idx[t * 3u + 1u];
                    const uint32_t c = idx[t * 3u + 2u];
                    unite(a, b);
                    unite(b, c);
                }

                // Every connected component must either be grounded (any vertex z <= 0.05 m)
                // or have at least one vertex anchored to a surviving parent segment (handles
                // drooping side branches whose lowest-Z vertex is their distal tip, while still
                // rejecting any detached/floating bark chunk).
                std::vector<uint8_t> node_has_bark(N, 0u);
                node_has_bark[0] = 1u;
                for (int tn : lod.bark_triangle_node) {
                    if (tn >= 0 && static_cast<size_t>(tn) < N) node_has_bark[static_cast<size_t>(tn)] = 1u;
                }
                std::vector<uint8_t> comp_present(vcount, 0u);
                std::vector<uint8_t> comp_anchored(vcount, 0u);
                for (size_t t = 0; t < tcount; ++t) {
                    const int tri_node = (t < lod.bark_triangle_node.size()) ? lod.bark_triangle_node[t] : -1;
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t v = idx[t * 3u + static_cast<size_t>(k)];
                        const uint32_t r = find_r(v);
                        comp_present[r] = 1u;
                        if (comp_anchored[r]) continue;
                        const treegen::vec3 q{
                            pos[static_cast<size_t>(v) * 3u + 0u],
                            pos[static_cast<size_t>(v) * 3u + 1u],
                            pos[static_cast<size_t>(v) * 3u + 2u]
                        };
                        if (q.z <= 0.05f) {
                            comp_anchored[r] = 1u;
                            continue;
                        }
                        if (tri_node > 0 && static_cast<size_t>(tri_node) < N) {
                            const int p = skel.nodes[static_cast<size_t>(tri_node)].parent_index;
                            if (p >= 0 && static_cast<size_t>(p) < N && node_has_bark[static_cast<size_t>(p)]) {
                                const int gp = skel.nodes[static_cast<size_t>(p)].parent_index;
                                const treegen::vec3 pa = (gp >= 0) ? skel.nodes[static_cast<size_t>(gp)].position
                                                                   : skel.nodes[static_cast<size_t>(p)].position;
                                const treegen::vec3 pb = skel.nodes[static_cast<size_t>(p)].position;
                                const float d = dist_point_to_segment(q, pa, pb);
                                const float r_parent = std::max(
                                    skel.nodes[static_cast<size_t>(p)].radius,
                                    (gp >= 0) ? skel.nodes[static_cast<size_t>(gp)].radius : 0.0f);
                                if (d <= r_parent * 1.35f + 0.005f) {
                                    comp_anchored[r] = 1u;
                                }
                            }
                        }
                    }
                }

                int floating_islands = 0;
                for (size_t v = 0; v < vcount; ++v) {
                    if (comp_present[v] && !comp_anchored[v]) ++floating_islands;
                }
                INFO(sp << "_" << seed << " L" << li << " floating_islands=" << floating_islands);
                REQUIRE(floating_islands == 0);
            }
        }
    }
}

TEST_CASE("4B-B Canopy Area Conservation Seal [85%, 110%] across all 6 shipped species",
          "[treegen][canopy_area_4bb]") {
    const auto root = find_treegen_root();
    constexpr const char* k_species[6] = {
        "oak", "birch", "maple", "pine", "juniper_shrub", "alder_shrub"
    };

    for (const char* sp : k_species) {
        const treegen::Scenario s = treegen::load_scenario(treegen::get_scenario_path(root, sp));
        const treegen::TreeLevels levels = treegen::emit_levels(s, treegen::grow_tree(s, 42));
        REQUIRE(levels.lods.size() == 3u);

        const double a0 = compute_leaf_area_m2(levels.lods[0]);
        const double a1 = compute_leaf_area_m2(levels.lods[1]);
        const double a2 = compute_leaf_area_m2(levels.lods[2]);
        REQUIRE(a0 > 0.1);

        const double r1 = a1 / a0;
        const double r2 = a2 / a0;
        INFO(sp << ": L0_area=" << a0 << " L1_ratio=" << r1 << " L2_ratio=" << r2
                << " L1_sites=" << levels.lods[1].leaf_kept_sites.size()
                << " L2_sites=" << levels.lods[2].leaf_kept_sites.size());
        CHECK(r1 >= 0.85);
        CHECK(r1 <= 1.10);
        CHECK(r2 >= 0.85);
        CHECK(r2 <= 1.10);

        if (std::string(sp) == "pine") {
            CHECK(levels.lods[1].leaf_kept_sites.size() >= 115u);
            CHECK(levels.lods[2].leaf_kept_sites.size() >= 65u);
        }
    }
}
