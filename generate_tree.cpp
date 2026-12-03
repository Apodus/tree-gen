// NOTE: /fp:precise like the rest of TreegenCore — byte-hash determinism
// depends on it (rynx/generate/treegen.sharpmake.cs).
#include "generate_tree.hpp"

#include "bark_texture.hpp"
#include "branch_mesh.hpp"
#include "crown_oracle.hpp"
#include "crown_probe.hpp"
#include "crown_volume.hpp"
#include "det_rng.hpp"
#include "face_budget.hpp"
#include "leaf_atlas.hpp"
#include "leaf_budget.hpp"
#include "leaf_geometry.hpp"
#include "leaf_placement.hpp"
#include "octa_baker.hpp"
#include "space_colonization.hpp"

#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace treegen {

namespace {
bool scenario_has_leaves(const Scenario& s, const TreeSkeleton& skel) {
    return s.tree.leaves.geometry_type == LeafGeometryType::BranchStrip
           || (!skel.leaf_sites.empty() && s.tree.leaves.leaf_density_per_meter > 0.0f);
}

// Crown-lighting L-P2 (§5.3, §6 Leaf-normal model, K14, K16):
// Blends every leaf card's vertex normal toward a smooth crown-scale direction
// evaluated ONCE per leaf site via 0.6 m low-passed 64-direction Fibonacci march
// through `vol` (`march_crown_normal`). Preserves:
//   - K14: zero reordering of primitives, vertices, or indices.
//   - Card rigidity: all vertices of a card receive bit-identical normals.
//   - Orthonormal TBN: vertex tangents are re-orthogonalized against the blended
//     normal while preserving tangent.w handedness.
void apply_crown_normals_to_lod(LodOutput& lod,
                                const crown::CrownVolume& vol,
                                const crown::ExtinctionModel& model,
                                float blend) {
    if (!lod.has_leaves || !(blend > 0.0f)) return;
    const size_t vcount = lod.leaf_positions.size() / 3;
    const size_t tcount = lod.leaf_indices_u32.size() / 3;
    if (vcount == 0 || tcount == 0 || lod.leaf_normals.size() != vcount * 3) return;

    // 1. Connected components (cards) over leaf triangles by shared vertex index
    //    (identical rule to crown::derive_sites, K17).
    std::vector<uint32_t> parent(tcount);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find_root = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find_root(a); b = find_root(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    };

    std::vector<int64_t> first_tri(vcount, -1);
    for (size_t t = 0; t < tcount; ++t) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = lod.leaf_indices_u32[t * 3 + size_t(k)];
            if (first_tri[v] < 0) first_tri[v] = int64_t(t);
            else unite(uint32_t(first_tri[v]), uint32_t(t));
        }
    }

    std::vector<int32_t> card_of_root(tcount, -1);
    std::vector<std::vector<uint32_t>> card_verts;
    std::vector<int32_t> vert_card(vcount, -1);
    for (size_t t = 0; t < tcount; ++t) {
        const uint32_t r = find_root(uint32_t(t));
        if (card_of_root[r] < 0) {
            card_of_root[r] = int32_t(card_verts.size());
            card_verts.emplace_back();
        }
        const int32_t cid = card_of_root[r];
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = lod.leaf_indices_u32[t * 3 + size_t(k)];
            if (vert_card[v] != cid) {
                vert_card[v] = cid;
                card_verts[size_t(cid)].push_back(v);
            }
        }
    }
    const size_t n_cards = card_verts.size();
    if (n_cards == 0) return;

    // 2. Per-card vertex centroids + leaf AABB for ellipsoid fallback.
    std::vector<vec3> card_centroid(n_cards);
    vec3 llo{1e30f, 1e30f, 1e30f}, lhi{-1e30f, -1e30f, -1e30f};
    for (size_t c = 0; c < n_cards; ++c) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (uint32_t v : card_verts[c]) {
            const vec3 p{lod.leaf_positions[size_t(v) * 3 + 0],
                         lod.leaf_positions[size_t(v) * 3 + 1],
                         lod.leaf_positions[size_t(v) * 3 + 2]};
            sx += p.x; sy += p.y; sz += p.z;
            llo = {std::min(llo.x, p.x), std::min(llo.y, p.y), std::min(llo.z, p.z)};
            lhi = {std::max(lhi.x, p.x), std::max(lhi.y, p.y), std::max(lhi.z, p.z)};
        }
        const double inv = 1.0 / double(card_verts[c].size());
        card_centroid[c] = vec3{float(sx * inv), float(sy * inv), float(sz * inv)};
    }
    const vec3 centre = (llo + lhi) * 0.5f;
    const vec3 semi{
        std::max(0.5f * (lhi.x - llo.x), 1e-4f),
        std::max(0.5f * (lhi.y - llo.y), 1e-4f),
        std::max(0.5f * (lhi.z - llo.z), 1e-4f),
    };

    // 3. K17 site grouping: consecutive cards within 1 mm form one site.
    constexpr float k_site_merge_m = 0.001f;
    std::vector<std::pair<size_t, size_t>> site_ranges;  // [first_card, end_card)
    for (size_t c = 0; c < n_cards; ++c) {
        const bool join = !site_ranges.empty() &&
            length(card_centroid[c] - card_centroid[site_ranges.back().first]) <= k_site_merge_m;
        if (!join) site_ranges.emplace_back(c, c + 1);
        else site_ranges.back().second = c + 1;
    }

    const size_t n_sites = site_ranges.size();
    std::vector<vec3> site_centroid(n_sites);
    std::vector<vec3> site_fallback(n_sites);
    for (size_t s = 0; s < n_sites; ++s) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        const size_t c0 = site_ranges[s].first, c1 = site_ranges[s].second;
        for (size_t c = c0; c < c1; ++c) {
            sx += card_centroid[c].x; sy += card_centroid[c].y; sz += card_centroid[c].z;
        }
        const double inv = 1.0 / double(c1 - c0);
        const vec3 sc{float(sx * inv), float(sy * inv), float(sz * inv)};
        site_centroid[s] = sc;
        const vec3 q{(sc.x - centre.x) / semi.x, (sc.y - centre.y) / semi.y, (sc.z - centre.z) / semi.z};
        const vec3 g{q.x / semi.x, q.y / semi.y, q.z / semi.z};
        site_fallback[s] = length(g) > 1e-8f ? normalized(g) : vec3{0.0f, 0.0f, 1.0f};
    }

    // Warm the 0.6 m low-pass cache once on the main thread, then evaluate each
    // site's smooth crown_normal in parallel (deterministic: disjoint slots).
    (void)vol.optical_depth(site_centroid[0], vec3{0.0f, 0.0f, 1.0f}, crown::k_normals_lowpass_sigma_m, model);
    std::vector<vec3> site_crown_n(n_sites);
    crown::parallel_for(n_sites, [&](size_t s) {
        site_crown_n[s] = crown::march_crown_normal(vol, model, site_centroid[s], site_fallback[s]);
    });

    // 4. Blend each card's normal toward its site's crown_normal, write bit-identically
    //    to all vertices of the card, and re-orthogonalize vertex tangents.
    const bool has_tangents = (lod.leaf_tangents.size() == vcount * 4);
    const float w_card = 1.0f - blend;
    for (size_t s = 0; s < n_sites; ++s) {
        const vec3 cn = site_crown_n[s];
        for (size_t c = site_ranges[s].first; c < site_ranges[s].second; ++c) {
            const uint32_t v0 = card_verts[c][0];
            const vec3 card_n{lod.leaf_normals[size_t(v0) * 3 + 0],
                              lod.leaf_normals[size_t(v0) * 3 + 1],
                              lod.leaf_normals[size_t(v0) * 3 + 2]};
            const vec3 raw_mix = card_n * w_card + cn * blend;
            const vec3 blended = length(raw_mix) > 1e-6f ? normalized(raw_mix) : cn;

            for (uint32_t v : card_verts[c]) {
                lod.leaf_normals[size_t(v) * 3 + 0] = blended.x;
                lod.leaf_normals[size_t(v) * 3 + 1] = blended.y;
                lod.leaf_normals[size_t(v) * 3 + 2] = blended.z;

                if (has_tangents) {
                    const size_t tb = size_t(v) * 4;
                    const vec3 t_in{lod.leaf_tangents[tb + 0], lod.leaf_tangents[tb + 1], lod.leaf_tangents[tb + 2]};
                    vec3 t_orth = t_in - blended * dot(t_in, blended);
                    if (length(t_orth) > 1e-6f) {
                        t_orth = normalized(t_orth);
                    } else {
                        const vec3 ref = std::abs(blended.z) < 0.9f ? vec3{0.0f, 0.0f, 1.0f} : vec3{1.0f, 0.0f, 0.0f};
                        t_orth = normalized(cross(ref, blended));
                    }
                    lod.leaf_tangents[tb + 0] = t_orth.x;
                    lod.leaf_tangents[tb + 1] = t_orth.y;
                    lod.leaf_tangents[tb + 2] = t_orth.z;
                    // tangent.w (handedness sign) preserved unchanged.
                }
            }
        }
    }
}
}  // namespace

GrownTree grow_tree(const Scenario& s, uint64_t cli_seed) {
    if (s.kind != "tree")
        throw std::runtime_error("generate_tree: scenario '" + s.name + "' is kind '" + s.kind + "', not tree");

    GrownTree g;
    g.scenario_fnv = s.scenario_fnv;
    g.seed_effective = cli_seed ^ s.scenario_fnv;
    const uint64_t seed_effective = g.seed_effective;

    // C3 P2 — grow the skeleton.
    g.skeleton = grow_skeleton(s.tree, seed_effective);
    TreeSkeleton& skel = g.skeleton;
    g.capsule = compute_trunk_capsule(skel, s.tree);

    // C5 P1 — leaf-site generation (BranchWalk).
    {
        auto opts = leaf_placement::options_from_descriptor(s.tree.leaves);
        skel.leaf_sites = leaf_placement::generate_leaf_sites(skel, opts, seed_effective);
        const bool is_wall    = (s.tree.envelope.shape == EnvelopeShape::WallSheet);
        const bool is_hanging = (s.tree.envelope.shape == EnvelopeShape::HangingCurtain);
        if (is_wall || is_hanging) {
            const float y_min = std::min(0.045f, s.tree.envelope.depth_m * 0.45f);
            const float y_max = std::max(y_min + 0.01f, s.tree.envelope.depth_m);
            for (auto& ls : skel.leaf_sites) {
                ls.position.y = std::clamp(ls.position.y, y_min, y_max);
                if (is_hanging) {
                    ls.position.z = std::min(ls.position.z, -0.02f);
                } else {
                    ls.position.z = std::max(ls.position.z, 0.02f);
                }
                // Face wall-hugging & hanging vine sprigs predominantly outward (+Y) into sunlight.
                vec3 out_n{ ls.normal.x * 0.35f, std::abs(ls.normal.y) * 0.35f + 0.85f, ls.normal.z * 0.35f };
                ls.normal = normalized(out_n);
            }
        }
    }
    return g;
}

TreeLevels emit_levels(const Scenario& s, GrownTree grown) {
    if (grown.scenario_fnv != s.scenario_fnv)
        throw std::logic_error("emit_levels: GrownTree was grown from a different scenario (scenario_fnv mismatch)");
    TreeLevels g{std::move(grown)};
    const uint64_t seed_effective = g.seed_effective;
    const TreeSkeleton& skel = g.skeleton;

    // C4 P4 + C10 — emit 3 LODs (L0, L1, L2) into a single multi-mesh GLB.
    // Per-LOD radial counts allocated by face_budget; per-LOD wind weights
    // baked by lod_emitter. C5 P3 — when the scenario has leaves (density > 0 +
    // non-empty leaf_sites), also allocate per-LOD leaf budget and emit them as
    // primitive[1] in each LOD's MeshData. Bark-only fallback for scenarios
    // with no leaves keeps the 5-arg overload.
    const bool is_wall    = (s.tree.envelope.shape == EnvelopeShape::WallSheet);
    const bool is_hanging = (s.tree.envelope.shape == EnvelopeShape::HangingCurtain);
    const bool is_planar  = is_wall || is_hanging;

    BarkMeshOptions bopts;
    bopts.tree_height_m            = s.tree.height_m;
    bopts.root_flare_factor        = s.tree.root_flare_factor;         // C12 P4
    bopts.junction_shoulder_factor = s.tree.junction_shoulder_factor;  // C1 P1
    bopts.juvenile_stems           = is_botanical_shape(s.tree.leaves.shape);
    bopts.clamp_y_positive         = is_planar;
    bopts.clamp_z_nonpositive      = is_hanging;
    // Per-tree seam rotation: deterministic from seed_effective.
    pcg32 rng;
    rng.seed(seed_effective, 0x5EA00FF5E7u /* "seam offset" stream */);
    bopts.seam_offset_rad = rng.next_float_01() * 6.28318530717958647692f;

    // C3 P2 bark diet — per-species L0 (oak/pine 10k; broadleaf ≈natural).
    const LodBudget budget = lod_budget_for_species(s.tree.leaves.shape);

    if (scenario_has_leaves(s, skel)) {
        const LeafBudget leaf_budget = leaf_budget_from(s.tree.leaves.lod_leaf_triangle_budget);
        LeafMeshOptions leaf_geom_opts;
        leaf_geom_opts.geometry_type         = s.tree.leaves.geometry_type;
        leaf_geom_opts.shape                 = s.tree.leaves.shape;
        leaf_geom_opts.leaf_size_m           = s.tree.leaves.leaf_size_m;
        leaf_geom_opts.cluster_count_per_tip = s.tree.leaves.cluster_count_per_tip;
        leaf_geom_opts.bend_half_angle       = s.tree.leaves.leaf_bend_half_angle;

        g.lods = emit_all_lods(skel, skel.leaf_sites, bopts, budget, leaf_budget, leaf_geom_opts,
                               s.tree.height_m, seed_effective);

        // Enforce strict zero wall back-face penetration (y > 0) for WallSheet/HangingCurtain
        // and strict below-eave bounds (z <= 0) for HangingCurtain by shifting each 4-vert
        // leaf card rigidly (preserving card planarity, area, and tangent-frame orientation).
        if (is_planar) {
            for (auto& lod : g.lods) {
                if (!lod.has_leaves) continue;
                const size_t vcount = lod.leaf_positions.size() / 3;
                const size_t step = (vcount % 4 == 0) ? 4 : 1;
                for (size_t base = 0; base < vcount; base += step) {
                    float min_y = 1e30f;
                    float max_z = -1e30f;
                    for (size_t k = 0; k < step; ++k) {
                        min_y = std::min(min_y, lod.leaf_positions[(base + k) * 3 + 1]);
                        max_z = std::max(max_z, lod.leaf_positions[(base + k) * 3 + 2]);
                    }
                    const float dy = (min_y < 0.015f) ? (0.015f - min_y) : 0.0f;
                    const float dz = (is_hanging && max_z > 0.0f) ? (-max_z) : 0.0f;
                    if (dy != 0.0f || dz != 0.0f) {
                        for (size_t k = 0; k < step; ++k) {
                            lod.leaf_positions[(base + k) * 3 + 1] += dy;
                            lod.leaf_positions[(base + k) * 3 + 2] += dz;
                        }
                    }
                }
            }
        }
    } else {
        g.lods = emit_all_lods(skel, bopts, budget, s.tree.height_m, seed_effective);
    }
    return g;
}

GeneratedTree generate_tree(const Scenario& s, uint64_t cli_seed) {
    GeneratedTree g{emit_levels(s, grow_tree(s, cli_seed))};
    const uint64_t seed_effective = g.seed_effective;
    const bool has_leaves = scenario_has_leaves(s, g.skeleton);

    // Bark B-1 — per-species canonical bark texture bundle (single-pass bake,
    // keyed deterministically on bark_species for VRAM dedup across seeds; per-tree
    // rotational variety comes from bopts.seam_offset_rad).
    const LeafShape bark_species = s.tree.leaves.shape;
    {
        BarkPngBundle bark = encode_bark_bundle_pngs(bark_species, 0ULL);
        ImageData d, n, ao, mr;
        d.png_bytes  = std::move(bark.diffuse_png);
        n.png_bytes  = std::move(bark.normal_png);
        ao.png_bytes = std::move(bark.ao_png);
        mr.png_bytes = std::move(bark.roughness_png);
        g.images.push_back(std::move(d));   // index 0
        g.images.push_back(std::move(n));   // index 1
        g.images.push_back(std::move(ao));  // index 2
        g.images.push_back(std::move(mr));  // index 3
    }

    // C6 P4 + L-P3 (J7) — leaf textures (when has_leaves). Single-pass bundle bake (4x faster).
    if (has_leaves) {
        const auto& grid = s.tree.leaves.cluster_cell_grid;
        LeafAtlasPngBundle leaf = encode_leaf_bundle_pngs(
            seed_effective, grid, s.tree.leaves.shape, s.tree.leaves.leaf_translucency_scale);
        ImageData ld, ln, lt, lr;
        ld.png_bytes = std::move(leaf.albedo_png);
        ln.png_bytes = std::move(leaf.normal_png);
        lt.png_bytes = std::move(leaf.translucency_png);
        lr.png_bytes = std::move(leaf.roughness_png);
        g.images.push_back(std::move(ld));  // index 4
        g.images.push_back(std::move(ln));  // index 5
        g.images.push_back(std::move(lt));  // index 6
        g.images.push_back(std::move(lr));  // index 7
    }

    // S-P1 + L-P2: build and pack F2_tensor Option 2A crown density volume from L0
    // leaf triangles + mip-0 leaf atlas alpha coverage (geometric normals ONLY, K16),
    // padded outward with zero voxels to enclose union(L0..L2) leaf AABBs. Then, if
    // leaf_crown_normal_blend > 0, blend per-LOD leaf vertex normals toward the
    // volume's 0.6 m low-passed march crown_normal BEFORE packaging GLB MeshData.
    auto& lods = g.lods;
    if (has_leaves && !lods.empty() && lods[0].has_leaves && g.images.size() > 4u) {
        int w = 0, h = 0, comp = 0;
        const auto& png = g.images[4].png_bytes;
        unsigned char* rgba = stbi_load_from_memory(
            reinterpret_cast<const stbi_uc*>(png.data()), static_cast<int>(png.size()), &w, &h, &comp, 4);
        if (!rgba)
            throw std::runtime_error(std::string("generate_tree: failed to decode leaf atlas PNG for crown volume: ")
                                     + stbi_failure_reason());
        crown::CrownMesh cm;
        cm.atlas.width  = w;
        cm.atlas.height = h;
        cm.atlas.cutoff = 0.5f;  // matches leaf_prim.material.alpha_cutoff = 0.5f
        cm.atlas.alpha.resize(size_t(w) * size_t(h));
        for (size_t i = 0; i < cm.atlas.alpha.size(); ++i) cm.atlas.alpha[i] = rgba[i * 4u + 3u];
        stbi_image_free(rgba);

        cm.add_leaves(lods[0].leaf_positions, lods[0].leaf_uvs, lods[0].leaf_indices_u32);
        const crown::Probe l0_probe(std::move(cm));

        vec3 union_min{1e30f, 1e30f, 1e30f};
        vec3 union_max{-1e30f, -1e30f, -1e30f};
        for (const auto& lod : lods) {
            if (!lod.has_leaves) continue;
            for (size_t i = 0; i + 2 < lod.leaf_positions.size(); i += 3) {
                const float x = lod.leaf_positions[i + 0];
                const float y = lod.leaf_positions[i + 1];
                const float z = lod.leaf_positions[i + 2];
                union_min = {std::min(union_min.x, x), std::min(union_min.y, y), std::min(union_min.z, z)};
                union_max = {std::max(union_max.x, x), std::max(union_max.y, y), std::max(union_max.z, z)};
            }
        }

        const float longest_ext = std::max({
            union_max.x - union_min.x,
            union_max.y - union_min.y,
            union_max.z - union_min.z,
        });
        float target_cell_m = crown::k_default_target_cell_m;
        if (is_botanical_shape(s.tree.leaves.shape)) {
            if (longest_ext < 3.2f) {
                target_cell_m = std::clamp(longest_ext / 16.0f, 0.05f, 0.20f);
            }
            if (s.tree.envelope.shape == EnvelopeShape::WallSheet ||
                s.tree.envelope.shape == EnvelopeShape::HangingCurtain) {
                target_cell_m = std::min(target_cell_m, 0.12f);
            }
        }
        const crown::CrownVolume vol = crown::CrownVolume::build_shipped(
            l0_probe, union_min, union_max, target_cell_m);
        const float clumping = (s.tree.leaves.geometry_type == LeafGeometryType::BranchStrip)
                             ? crown::k_strip_crown_clumping
                             : crown::k_default_crown_clumping;
        g.crown_volume = vol.pack_option2a(clumping);

        // L-P2: blend leaf shading normals toward 0.6 m low-passed march crown_normal
        // using the tree's exact shipped tensor extinction model.
        if (s.tree.leaves.leaf_crown_normal_blend > 0.0f) {
            const crown::ExtinctionModel model{crown::ExtinctionKind::tensor, 0.5f, clumping};
            for (auto& lod : lods) {
                apply_crown_normals_to_lod(lod, vol, model, s.tree.leaves.leaf_crown_normal_blend);
            }
        }
    }

    // Phase 4B — bake deterministic 8x8 upper-hemisphere octahedral crown atlases from
    // final L0 geometry + CrownVolume F2_tensor AO (128 px canopy, 64 px mid-story shrubs).
    if (!lods.empty() && g.images.size() >= 4u) {
        struct OwnedRgba {
            unsigned char* data = nullptr;
            int w = 0, h = 0;
            OwnedRgba() = default;
            OwnedRgba(const OwnedRgba&) = delete;
            OwnedRgba& operator=(const OwnedRgba&) = delete;
            OwnedRgba(OwnedRgba&& o) noexcept : data(o.data), w(o.w), h(o.h) {
                o.data = nullptr; o.w = 0; o.h = 0;
            }
            OwnedRgba& operator=(OwnedRgba&& o) noexcept {
                if (this != &o) {
                    if (data) stbi_image_free(data);
                    data = o.data; w = o.w; h = o.h;
                    o.data = nullptr; o.w = 0; o.h = 0;
                }
                return *this;
            }
            ~OwnedRgba() { if (data) stbi_image_free(data); }
            OctaTextureView view() const { return { data, w, h }; }
        };
        auto decode_img = [&](size_t img_idx) -> OwnedRgba {
            OwnedRgba r;
            if (img_idx >= g.images.size() || g.images[img_idx].png_bytes.empty()) return r;
            int comp = 0;
            const auto& png = g.images[img_idx].png_bytes;
            r.data = stbi_load_from_memory(
                reinterpret_cast<const stbi_uc*>(png.data()), static_cast<int>(png.size()),
                &r.w, &r.h, &comp, 4);
            return r;
        };

        OwnedRgba bark_diff = decode_img(0);
        OwnedRgba bark_nrm  = decode_img(1);
        OwnedRgba bark_ao   = decode_img(2);
        OwnedRgba bark_mr   = decode_img(3);
        OwnedRgba leaf_diff = (has_leaves && g.images.size() > 4u) ? decode_img(4) : OwnedRgba{};
        OwnedRgba leaf_nrm  = (has_leaves && g.images.size() > 5u) ? decode_img(5) : OwnedRgba{};
        OwnedRgba leaf_tr   = (has_leaves && g.images.size() > 6u) ? decode_img(6) : OwnedRgba{};
        OwnedRgba leaf_mr   = (has_leaves && g.images.size() > 7u) ? decode_img(7) : OwnedRgba{};

        OctaBakeInput bin{};
        bin.l0                = &lods[0];
        bin.crown_volume      = g.crown_volume.has_value() ? &(*g.crown_volume) : nullptr;
        bin.bark_diffuse      = bark_diff.view();
        bin.bark_normal       = bark_nrm.view();
        bin.bark_ao           = bark_ao.view();
        bin.bark_mr           = bark_mr.view();
        bin.leaf_albedo       = leaf_diff.view();
        bin.leaf_normal       = leaf_nrm.view();
        bin.leaf_translucency = leaf_tr.view();
        bin.leaf_mr           = leaf_mr.view();
        bin.grid_n            = 8;
        bin.tile_px           = (s.tree.height_m < 5.0f) ? 64 : 128;

        OctaBakeOutput baked = bake_octa_crown(bin);
        if (!baked.albedo_png.empty() && !baked.normal_png.empty() && !baked.depth_ao_png.empty()) {
            g.octa = std::move(baked);
        }
    }

    // Flat per-LOD PrimitiveData arrays + MeshData wrappers. Storage lives in
    // vectors so the spans inside MeshData stay valid through the GLB build.
    std::vector<std::vector<PrimitiveData>> per_lod_prims(lods.size());
    std::vector<MeshData>                   meshes;
    meshes.reserve(lods.size());

    for (size_t li = 0; li < lods.size(); ++li) {
        const auto& lod = lods[li];
        PrimitiveData bark_prim{};
        bark_prim.positions   = std::span<const float>(lod.mesh.positions.data(), lod.mesh.positions.size());
        bark_prim.normals     = std::span<const float>(lod.mesh.normals.data(),   lod.mesh.normals.size());
        bark_prim.uvs         = std::span<const float>(lod.mesh.uvs.data(),       lod.mesh.uvs.size());
        bark_prim.tangents    = std::span<const float>(lod.bark_tangents.data(),   lod.bark_tangents.size());
        bark_prim.indices_u32 = std::span<const uint32_t>(lod.indices_u32.data(), lod.indices_u32.size());
        bark_prim.wind_weights_packed = std::span<const uint8_t>(
            lod.wind_weights_packed.data(), lod.wind_weights_packed.size());
        // C8-wind P1 — bark _RYNX_BONE per-vertex binding.
        bark_prim.bone_index = std::span<const uint16_t>(lod.bark_bone_index.data(), lod.bark_bone_index.size());
        bark_prim.bone_blend = std::span<const uint8_t>(lod.bark_bone_blend.data(), lod.bark_bone_blend.size());
        bark_prim.material.base_color_tex_index         = 0;
        bark_prim.material.normal_tex_index             = 1;
        bark_prim.material.occlusion_tex_index          = 2;
        bark_prim.material.metallic_roughness_tex_index = 3;
        bark_prim.material.sampler_index                = 0;
        per_lod_prims[li].push_back(bark_prim);

        if (lod.has_leaves) {
            PrimitiveData leaf_prim{};
            leaf_prim.positions   = std::span<const float>(lod.leaf_positions.data(), lod.leaf_positions.size());
            leaf_prim.normals     = std::span<const float>(lod.leaf_normals.data(), lod.leaf_normals.size());
            leaf_prim.uvs         = std::span<const float>(lod.leaf_uvs.data(), lod.leaf_uvs.size());
            leaf_prim.tangents    = std::span<const float>(lod.leaf_tangents.data(), lod.leaf_tangents.size());
            leaf_prim.indices_u32 = std::span<const uint32_t>(lod.leaf_indices_u32.data(), lod.leaf_indices_u32.size());
            leaf_prim.wind_weights_packed = std::span<const uint8_t>(
                lod.leaf_wind_weights_packed.data(), lod.leaf_wind_weights_packed.size());
            // Leaf _RYNX_BONE binding: decimated-rig bone + run blend + per-vertex
            // rest attachment pivot (tumble).
            leaf_prim.bone_index = std::span<const uint16_t>(lod.leaf_bone_index.data(), lod.leaf_bone_index.size());
            leaf_prim.bone_blend = std::span<const uint8_t>(lod.leaf_bone_blend.data(), lod.leaf_bone_blend.size());
            leaf_prim.bone_pivot = std::span<const float>(lod.leaf_pivots.data(), lod.leaf_pivots.size());
            leaf_prim.material.alpha_mode   = "MASK";
            leaf_prim.material.alpha_cutoff = 0.5f;
            leaf_prim.material.base_color_tex_index         = 4;
            leaf_prim.material.normal_tex_index             = 5;
            leaf_prim.material.translucency_tex_index       = 6;
            leaf_prim.material.metallic_roughness_tex_index = 7;
            leaf_prim.material.sampler_index                = 1;
            per_lod_prims[li].push_back(leaf_prim);
        }

        MeshData md{};
        md.primitives           = std::span<const PrimitiveData>(per_lod_prims[li].data(), per_lod_prims[li].size());
        md.lod_index            = lod.lod_index;
        md.lod_max_distance_m   = lod.lod_max_distance_m;
        md.lod_screen_height_px = lod.lod_screen_height_px;
        // Decimated bone table for this LOD (identical per LOD).
        md.bone_table = std::span<const float>(lod.bone_table_records.data(), lod.bone_table_records.size());
        md.bone_count = lod.bone_count;
        if (li == 0) {
            md.collision_half_length = g.capsule.half_length;
            md.collision_radius      = g.capsule.radius;
        }
        meshes.push_back(md);
    }

    if (g.crown_volume.has_value() && !meshes.empty()) {
        CrownVolumeSpec spec{};
        for (int a = 0; a < 3; ++a) {
            spec.dims[a]    = g.crown_volume->dims[a];
        }
        spec.box_min[0] = g.crown_volume->box_min.x;
        spec.box_min[1] = g.crown_volume->box_min.y;
        spec.box_min[2] = g.crown_volume->box_min.z;
        spec.box_max[0] = g.crown_volume->box_max.x;
        spec.box_max[1] = g.crown_volume->box_max.y;
        spec.box_max[2] = g.crown_volume->box_max.z;
        spec.cell_m     = g.crown_volume->cell_m;
        spec.rho_cap    = g.crown_volume->rho_cap;
        spec.clumping   = g.crown_volume->clumping;
        spec.tex0       = std::span<const uint8_t>(g.crown_volume->tex0.data(), g.crown_volume->tex0.size());
        spec.tex1       = std::span<const int8_t>(g.crown_volume->tex1.data(), g.crown_volume->tex1.size());
        meshes[0].crown_volume = spec;
    }

    if (g.octa.has_value() && !meshes.empty()) {
        OctaSpec ospec{};
        ospec.grid_n           = g.octa->grid_n;
        ospec.tile_px          = g.octa->tile_px;
        ospec.sphere_center[0] = g.octa->sphere_center[0];
        ospec.sphere_center[1] = g.octa->sphere_center[1];
        ospec.sphere_center[2] = g.octa->sphere_center[2];
        ospec.sphere_radius    = g.octa->sphere_radius;
        ospec.capture_radius   = g.octa->capture_radius;
        ospec.albedo_png       = std::span<const uint8_t>(g.octa->albedo_png.data(), g.octa->albedo_png.size());
        ospec.normal_png       = std::span<const uint8_t>(g.octa->normal_png.data(), g.octa->normal_png.size());
        ospec.depth_ao_png     = std::span<const uint8_t>(g.octa->depth_ao_png.data(), g.octa->depth_ao_png.size());
        meshes[0].octa = ospec;
    }

    std::string err;
    if (!build_glb_multi_mesh(std::span<const MeshData>(meshes.data(), meshes.size()),
                              std::span<const ImageData>(g.images.data(), g.images.size()), g.glb, &err))
        throw std::runtime_error("write_glb_multi_mesh failed: " + err);
    return g;
}

}  // namespace treegen
