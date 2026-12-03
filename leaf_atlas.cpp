// Botanical Leaf Sprigs & 3D Cluster Uplift — 16-cell 1024x1024 leaf atlas bake.
//   Row 0 (cols 0..3): upgraded single-leaf cells (Oak, Pine, Birch, Maple).
//   Rows 1..3 x Cols 0, 2, 3: 3 distinct botanical sprig variants per broadleaf
//     species (Var A forked terminal fan, Var B curved lateral shoot, Var C open
//     dappled twiglet) with per-leaf 3D tangent normals, per-leaf albedo/roughness,
//     and backlit-safe translucency (>= 0.05 floor) + 6-px edge dilation.
//   Rows 1..3 x Col 1: V-tileable angled pine fascicle shoot (1,1) + two pine
//     whorl tuft variants (2,1) & (3,1).
//
// Strictly seed-independent: all 4 encoders ignore `seed` so all staged GLBs
// emit byte-identical PNGs and deduplicate to a single GPU atlas set.
// /fp:precise (treegen.sharpmake.cs) — every sample contributes to atlas hash.
#include "leaf_atlas.hpp"

#include "det_rng.hpp"         // pcg32
#include "leaf_geometry.hpp"   // shape_mesh_for(LeafShape)
#include "leaf_rasterizer.hpp"
#include "leaf_veins.hpp"
#include "png_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

namespace treegen {

    namespace {

        constexpr float k_pi     = 3.14159265358979323846f;
        constexpr float k_two_pi = 6.28318530717958647692f;
        constexpr float k_deg    = k_pi / 180.0f;

        // Linear RGB greens per species (index pinned to LeafShape enum order).
        // NH-2b Nordic boreal leaf-atlas warm-harmonization: physically grounded
        // chlorophyll blue absorption (linear B ~0.028..0.072 so blue sky SH9 ambient
        // does not shift shadowed foliage into cyan-teal) across all 4 boreal species.
        struct LinearRgb { float r, g, b; };
        constexpr LinearRgb k_leaf_color[8] = {
            /* OakLobed        */ { 0.205f, 0.275f, 0.038f },
            /* PineNeedle      */ { 0.145f, 0.215f, 0.028f },
            /* BirchSerrated   */ { 0.320f, 0.415f, 0.072f },
            /* MapleStar       */ { 0.290f, 0.335f, 0.060f },
            /* FernFrond       */ { 0.140f, 0.340f, 0.048f },
            /* HydroBroadleaf  */ { 0.180f, 0.380f, 0.055f },
            /* IvyBroadleaf    */ { 0.085f, 0.210f, 0.036f },
            /* HangingVineLeaf */ { 0.110f, 0.260f, 0.042f },
        };
        static_assert(int(LeafShape::OakLobed)        == 0, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::PineNeedle)      == 1, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::BirchSerrated)   == 2, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::MapleStar)       == 3, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::FernFrond)       == 4, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::HydroBroadleaf)  == 5, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::IvyBroadleaf)    == 6, "k_leaf_color index pinned to LeafShape enum order");
        static_assert(int(LeafShape::HangingVineLeaf) == 7, "k_leaf_color index pinned to LeafShape enum order");

        // Row-0 single-leaf gradient parameters.
        struct GradientParams {
            float tip_to_base_strength;
            bool  apply_edge_tint;
        };
        constexpr GradientParams k_gradient[8] = {
            /* OakLobed        */ { 0.25f, true  },
            /* PineNeedle      */ { 0.15f, false },
            /* BirchSerrated   */ { 0.20f, true  },
            /* MapleStar       */ { 0.30f, true  },
            /* FernFrond       */ { 0.18f, false },
            /* HydroBroadleaf  */ { 0.18f, false },
            /* IvyBroadleaf    */ { 0.22f, false },
            /* HangingVineLeaf */ { 0.20f, false },
        };

        constexpr std::array<LeafShape, 4> k_species_in_atlas = {
            LeafShape::OakLobed,
            LeafShape::PineNeedle,
            LeafShape::BirchSerrated,
            LeafShape::MapleStar,
        };

        constexpr std::array<LeafShape, 4> k_botanical_species_in_atlas = {
            LeafShape::FernFrond,
            LeafShape::HydroBroadleaf,
            LeafShape::IvyBroadleaf,
            LeafShape::HangingVineLeaf,
        };

        inline float clampf(float x, float lo, float hi) {
            return x < lo ? lo : (x > hi ? hi : x);
        }

        inline uint8_t u8_from_01(float v) {
            float s = clampf(v, 0.0f, 1.0f) * 255.0f + 0.5f;
            if (s < 0.0f) s = 0.0f;
            if (s > 255.0f) s = 255.0f;
            return static_cast<uint8_t>(s);
        }

        inline uint8_t srgb_byte(float linear) {
            linear = clampf(linear, 0.0f, 1.0f);
            const float s = (linear <= 0.0031308f)
                ? 12.92f * linear
                : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
            return u8_from_01(s);
        }

        inline float smoothstep(float edge0, float edge1, float x) {
            const float denom = edge1 - edge0;
            if (std::abs(denom) < 1e-8f) return x >= edge1 ? 1.0f : 0.0f;
            const float t = clampf((x - edge0) / denom, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }

        inline float edge_fn(vec2 a, vec2 b, vec2 p) {
            return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        }

        // Distance from point p to line segment (a, b).
        inline float seg_dist(vec2 p, vec2 a, vec2 b, float* out_t = nullptr) {
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float l2 = dx * dx + dy * dy;
            float t = 0.0f;
            if (l2 > 1e-8f) {
                t = clampf(((p.x - a.x) * dx + (p.y - a.y) * dy) / l2, 0.0f, 1.0f);
            }
            if (out_t) *out_t = t;
            const float qx = a.x + t * dx;
            const float qy = a.y + t * dy;
            return std::sqrt((p.x - qx) * (p.x - qx) + (p.y - qy) * (p.y - qy));
        }

        // Unified 256x256 cell buffer holding all 4 PBR maps simultaneously.
        struct CellChannels {
            static constexpr int W = K_LEAF_CELL_PX;
            static constexpr int H = K_LEAF_CELL_PX;
            static constexpr size_t N = static_cast<size_t>(W) * H;

            std::vector<uint8_t> alpha;        // 0 or 255
            std::vector<uint8_t> albedo_r;     // sRGB
            std::vector<uint8_t> albedo_g;     // sRGB
            std::vector<uint8_t> albedo_b;     // sRGB
            std::vector<uint8_t> norm_x;       // tangent normal * 0.5 + 0.5
            std::vector<uint8_t> norm_y;
            std::vector<uint8_t> norm_z;
            std::vector<uint8_t> rough;        // linear roughness (glTF G)
            std::vector<uint8_t> trans;        // linear translucency (R)

            CellChannels()
                : alpha(N, 0)
                , albedo_r(N, 0)
                , albedo_g(N, 0)
                , albedo_b(N, 0)
                , norm_x(N, 128)
                , norm_y(N, 128)
                , norm_z(N, 255)
                , rough(N, 179)   // ~0.70 matte default
                , trans(N, 0) {}
        };

        // 6-px 8-neighbor edge dilation of albedo RGB, normal, roughness, and
        // translucency into alpha==0 pixels strictly inside [pad, W-pad).
        // Leaves alpha unchanged and never touches the 4-px cell padding band.
        void dilate_cell_channels(CellChannels& c, int radius_px, int pad_px) {
            constexpr int W = CellChannels::W;
            constexpr int H = CellChannels::H;
            std::vector<uint8_t> filled(CellChannels::N, 0);
            for (size_t i = 0; i < CellChannels::N; ++i) {
                filled[i] = (c.alpha[i] > 0) ? 1u : 0u;
            }

            std::vector<uint8_t> next_filled = filled;
            std::vector<uint8_t> next_ar = c.albedo_r, next_ag = c.albedo_g, next_ab = c.albedo_b;
            std::vector<uint8_t> next_nx = c.norm_x,   next_ny = c.norm_y,   next_nz = c.norm_z;
            std::vector<uint8_t> next_ro = c.rough,    next_tr = c.trans;

            const int lo = pad_px;
            const int hi = W - pad_px;

            for (int iter = 0; iter < radius_px; ++iter) {
                bool changed = false;
                for (int y = lo; y < hi; ++y) {
                    for (int x = lo; x < hi; ++x) {
                        const size_t ci = static_cast<size_t>(y) * W + x;
                        if (filled[ci]) continue;

                        int cnt = 0;
                        int sr = 0, sg = 0, sb = 0;
                        int snx = 0, sny = 0, snz = 0;
                        int sro = 0, str = 0;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int ny = y + dy;
                            if (ny < lo || ny >= hi) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const int nx = x + dx;
                                if (nx < lo || nx >= hi) continue;
                                const size_t ni = static_cast<size_t>(ny) * W + nx;
                                if (!filled[ni]) continue;
                                sr  += c.albedo_r[ni];
                                sg  += c.albedo_g[ni];
                                sb  += c.albedo_b[ni];
                                snx += c.norm_x[ni];
                                sny += c.norm_y[ni];
                                snz += c.norm_z[ni];
                                sro += c.rough[ni];
                                str += c.trans[ni];
                                ++cnt;
                            }
                        }
                        if (cnt > 0) {
                            next_filled[ci] = 1u;
                            next_ar[ci] = static_cast<uint8_t>((sr  + cnt / 2) / cnt);
                            next_ag[ci] = static_cast<uint8_t>((sg  + cnt / 2) / cnt);
                            next_ab[ci] = static_cast<uint8_t>((sb  + cnt / 2) / cnt);
                            next_nx[ci] = static_cast<uint8_t>((snx + cnt / 2) / cnt);
                            next_ny[ci] = static_cast<uint8_t>((sny + cnt / 2) / cnt);
                            next_nz[ci] = static_cast<uint8_t>((snz + cnt / 2) / cnt);
                            next_ro[ci] = static_cast<uint8_t>((sro + cnt / 2) / cnt);
                            next_tr[ci] = static_cast<uint8_t>((str + cnt / 2) / cnt);
                            changed = true;
                        }
                    }
                }
                filled.swap(next_filled);
                c.albedo_r.swap(next_ar); c.albedo_g.swap(next_ag); c.albedo_b.swap(next_ab);
                c.norm_x.swap(next_nx);   c.norm_y.swap(next_ny);   c.norm_z.swap(next_nz);
                c.rough.swap(next_ro);    c.trans.swap(next_tr);
                next_filled = filled;
                next_ar = c.albedo_r; next_ag = c.albedo_g; next_ab = c.albedo_b;
                next_nx = c.norm_x;   next_ny = c.norm_y;   next_nz = c.norm_z;
                next_ro = c.rough;    next_tr = c.trans;
                if (!changed) break;
            }
        }

        // Write a CellChannels tile into one of the four 1024x1024 RGBA8 atlases.
        enum class AtlasChannelKind { Albedo, Normal, Roughness, Translucency };

        void blit_cell_to_atlas(uint8_t* atlas_rgba, int cell_row, int cell_col,
                                const CellChannels& c, AtlasChannelKind kind) {
            const int x0 = cell_col * K_LEAF_CELL_PX;
            const int y0 = cell_row * K_LEAF_CELL_PX;
            for (int y = 0; y < K_LEAF_CELL_PX; ++y) {
                for (int x = 0; x < K_LEAF_CELL_PX; ++x) {
                    const size_t ci  = static_cast<size_t>(y) * K_LEAF_CELL_PX + x;
                    const size_t idx = (static_cast<size_t>(y0 + y) * K_LEAF_ATLAS_PX
                                       + static_cast<size_t>(x0 + x)) * 4;
                    switch (kind) {
                        case AtlasChannelKind::Albedo:
                            atlas_rgba[idx + 0] = c.albedo_r[ci];
                            atlas_rgba[idx + 1] = c.albedo_g[ci];
                            atlas_rgba[idx + 2] = c.albedo_b[ci];
                            atlas_rgba[idx + 3] = c.alpha[ci];
                            break;
                        case AtlasChannelKind::Normal:
                            atlas_rgba[idx + 0] = c.norm_x[ci];
                            atlas_rgba[idx + 1] = c.norm_y[ci];
                            atlas_rgba[idx + 2] = c.norm_z[ci];
                            atlas_rgba[idx + 3] = 255;
                            break;
                        case AtlasChannelKind::Roughness:
                            atlas_rgba[idx + 0] = 255;
                            atlas_rgba[idx + 1] = c.rough[ci];
                            atlas_rgba[idx + 2] = 0;
                            atlas_rgba[idx + 3] = 255;
                            break;
                        case AtlasChannelKind::Translucency:
                            atlas_rgba[idx + 0] = c.trans[ci];
                            atlas_rgba[idx + 1] = 0;
                            atlas_rgba[idx + 2] = 0;
                            atlas_rgba[idx + 3] = 255;
                            break;
                    }
                }
            }
        }

        // ---- Row-0 single-leaf helpers (back-compat for SingleCard/BentCard) ----

        void stamp_veins_into_cell(const std::vector<VeinSegment>& veins,
                                   uint8_t* height,
                                   int cell_px,
                                   int pad_px,
                                   int usable_px) {
            const float fp = static_cast<float>(pad_px);
            const float fu = static_cast<float>(usable_px);
            auto to_px = [fp, fu](vec2 v) -> vec2 {
                const float u  = 0.5f * (v.x + 1.0f);
                const float vf = 0.5f * (1.0f - v.y);  // V-flip
                return vec2{fp + u * fu, fp + vf * fu};
            };

            constexpr float k_half_width = 1.5f;
            for (const auto& seg : veins) {
                const vec2 a = to_px(seg.from);
                const vec2 b = to_px(seg.to);
                const float dx = b.x - a.x;
                const float dy = b.y - a.y;
                const float len = std::sqrt(dx * dx + dy * dy);
                if (len < 0.01f) continue;

                const float px = -dy / len * k_half_width;
                const float py =  dx / len * k_half_width;
                const vec2 fl{a.x + px, a.y + py};
                const vec2 fr{a.x - px, a.y - py};
                const vec2 tl{b.x + px, b.y + py};
                const vec2 tr{b.x - px, b.y - py};

                rasterize_tri_pixel_space(height, cell_px, cell_px, fl, fr, tr, 255);
                rasterize_tri_pixel_space(height, cell_px, cell_px, fl, tr, tl, 200);
            }
        }

        void box_blur_masked(const uint8_t* src, uint8_t* dst,
                             int w, int h, int r,
                             const uint8_t* alpha_mask) {
            std::vector<uint8_t> tmp(static_cast<size_t>(w) * h, 0);
            for (int y = 0; y < h; ++y) {
                int sum = 0, count = 0;
                for (int kx = 0; kx <= r; ++kx) {
                    if (kx < w && alpha_mask[y * w + kx] > 0) { sum += src[y * w + kx]; ++count; }
                }
                for (int x = 0; x < w; ++x) {
                    if (alpha_mask[y * w + x] > 0 && count > 0)
                        tmp[y * w + x] = static_cast<uint8_t>(sum / count);
                    const int add_x = x + r + 1;
                    const int rem_x = x - r;
                    if (add_x < w && alpha_mask[y * w + add_x] > 0) { sum += src[y * w + add_x]; ++count; }
                    if (rem_x >= 0 && alpha_mask[y * w + rem_x] > 0) { sum -= src[y * w + rem_x]; --count; }
                }
            }
            for (int x = 0; x < w; ++x) {
                int sum = 0, count = 0;
                for (int ky = 0; ky <= r; ++ky) {
                    if (ky < h && alpha_mask[ky * w + x] > 0) { sum += tmp[ky * w + x]; ++count; }
                }
                for (int y = 0; y < h; ++y) {
                    if (alpha_mask[y * w + x] > 0 && count > 0)
                        dst[y * w + x] = static_cast<uint8_t>(sum / count);
                    const int add_y = y + r + 1;
                    const int rem_y = y - r;
                    if (add_y < h && alpha_mask[add_y * w + x] > 0) { sum += tmp[add_y * w + x]; ++count; }
                    if (rem_y >= 0 && alpha_mask[rem_y * w + x] > 0) { sum -= tmp[rem_y * w + x]; --count; }
                }
            }
        }

        CellChannels bake_single_leaf_cell(LeafShape sp) {
            CellChannels c;
            const int si = static_cast<int>(sp);
            const LeafShapeMesh mesh = shape_mesh_for(sp);
            const auto veins = veins_for_species(sp, mesh);

            rasterize_leaf_alpha_into_cell(mesh, c.alpha.data(),
                                           K_LEAF_CELL_PX, K_LEAF_CELL_PX,
                                           K_LEAF_CELL_PAD_PX, K_LEAF_CELL_USABLE_PX);

            std::vector<uint8_t> vein_h(CellChannels::N, 0);
            stamp_veins_into_cell(veins, vein_h.data(),
                                  K_LEAF_CELL_PX, K_LEAF_CELL_PAD_PX, K_LEAF_CELL_USABLE_PX);

            std::vector<uint8_t> blurred(CellChannels::N, 0);
            box_blur_masked(c.alpha.data(), blurred.data(),
                            K_LEAF_CELL_PX, K_LEAF_CELL_PX, 3, c.alpha.data());

            int y_min = K_LEAF_CELL_PX, y_max = 0;
            for (int y = 0; y < K_LEAF_CELL_PX; ++y) {
                for (int x = 0; x < K_LEAF_CELL_PX; ++x) {
                    if (c.alpha[static_cast<size_t>(y) * K_LEAF_CELL_PX + x] > 0) {
                        y_min = std::min(y_min, y);
                        y_max = std::max(y_max, y);
                    }
                }
            }
            if (y_min > y_max) { y_min = 0; y_max = K_LEAF_CELL_PX - 1; }
            const float inv_y_range = (y_max > y_min) ? (1.0f / static_cast<float>(y_max - y_min)) : 0.0f;

            constexpr float k_normal_strength = 2.0f;
            const LinearRgb base_col = k_leaf_color[si];
            const GradientParams gp  = k_gradient[si];

            for (int y = 0; y < K_LEAF_CELL_PX; ++y) {
                for (int x = 0; x < K_LEAF_CELL_PX; ++x) {
                    const size_t ci = static_cast<size_t>(y) * K_LEAF_CELL_PX + x;
                    if (!c.alpha[ci]) continue;

                    // Albedo
                    float lr = base_col.r;
                    float lg = base_col.g;
                    float lb = base_col.b;

                    const float v_norm = static_cast<float>(y - y_min) * inv_y_range;
                    const float dark_factor = 1.0f - gp.tip_to_base_strength * v_norm;
                    lr *= dark_factor; lg *= dark_factor; lb *= dark_factor;

                    const float vein_f = static_cast<float>(vein_h[ci]) / 255.0f;
                    const float vein_dark = 1.0f - 0.15f * vein_f;
                    lr *= vein_dark; lg *= vein_dark; lb *= vein_dark;

                    if (gp.apply_edge_tint) {
                        const float edge_dist = static_cast<float>(blurred[ci]) / 255.0f;
                        const float edge_factor = smoothstep(0.0f, 0.3f, edge_dist);
                        constexpr float brown_r = 0.45f, brown_g = 0.35f, brown_b = 0.20f;
                        lr = lr * edge_factor + brown_r * (1.0f - edge_factor) * lr;
                        lg = lg * edge_factor + brown_g * (1.0f - edge_factor) * lg;
                        lb = lb * edge_factor + brown_b * (1.0f - edge_factor) * lb;
                    }
                    c.albedo_r[ci] = srgb_byte(lr);
                    c.albedo_g[ci] = srgb_byte(lg);
                    c.albedo_b[ci] = srgb_byte(lb);

                    // Normal (central difference on vein heightfield)
                    const int xl = (x > 0) ? x - 1 : x;
                    const int xr = (x < K_LEAF_CELL_PX - 1) ? x + 1 : x;
                    const int yu = (y > 0) ? y - 1 : y;
                    const int yd = (y < K_LEAF_CELL_PX - 1) ? y + 1 : y;
                    const float hL = static_cast<float>(vein_h[static_cast<size_t>(y)  * K_LEAF_CELL_PX + xl]);
                    const float hR = static_cast<float>(vein_h[static_cast<size_t>(y)  * K_LEAF_CELL_PX + xr]);
                    const float hU = static_cast<float>(vein_h[static_cast<size_t>(yu) * K_LEAF_CELL_PX + x]);
                    const float hD = static_cast<float>(vein_h[static_cast<size_t>(yd) * K_LEAF_CELL_PX + x]);
                    const float nx = -(hR - hL) * k_normal_strength / 255.0f;
                    // OpenGL +Y_up (+B = -dP/dV): hU is at y-1 (+B), so -dh/dB = -(hU - hD) = +(hD - hU).
                    const float ny = +(hD - hU) * k_normal_strength / 255.0f;
                    const float nz = 1.0f;
                    const float inv_l = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                    c.norm_x[ci] = u8_from_01(nx * inv_l * 0.5f + 0.5f);
                    c.norm_y[ci] = u8_from_01(ny * inv_l * 0.5f + 0.5f);
                    c.norm_z[ci] = u8_from_01(nz * inv_l * 0.5f + 0.5f);

                    // Roughness
                    const float rough = 0.70f + 0.15f * vein_f;
                    c.rough[ci] = u8_from_01(rough);

                    // Translucency (keep strictly >= 0.08 on veins and > 0.90 on blades)
                    const float edge_dist = static_cast<float>(blurred[ci]) / 255.0f;
                    const float edge_boost = 1.0f + 0.25f * (1.0f - edge_dist);
                    float trans = (0.92f - 0.72f * vein_f) * edge_boost;
                    trans = clampf(trans, 0.08f, 0.96f);
                    c.trans[ci] = u8_from_01(trans);
                }
            }

            dilate_cell_channels(c, 6, K_LEAF_CELL_PAD_PX);
            return c;
        }

        // ---- Broadleaf Botanical Sprig Baker (Rows 1..3 x Cols 0, 2, 3) ----

        // Map cluster_cell_grid override to deterministic blade radius scale.
        // Default [4, 3] -> 1.0; [6, 2] -> (1/6) / (1/4) = 0.6667 (lowers coverage).
        float sprig_grid_scale(const std::array<int, 2>& grid) {
            if (grid == k_default_cluster_cell_grid) return 1.0f;
            const float gx = static_cast<float>(std::max(1, grid[0]));
            const float gy = static_cast<float>(std::max(1, grid[1]));
            const float s = std::min(1.0f / gx, 1.0f / gy) / 0.25f;
            return clampf(s, 0.25f, 1.15f);
        }

        // Hard non-squareness envelope test for broadleaf sprig pixels:
        // recessed >= 16 px from all 4 borders AND strictly outside all four 32x32 corner squares.
        inline bool in_sprig_safe_mask(int x, int y) {
            constexpr int W = K_LEAF_CELL_PX;
            constexpr int R = K_LEAF_SPRIG_RECESS_PX;
            constexpr int C = K_LEAF_SPRIG_CORNER_PX;
            if (x < R || x >= W - R || y < R || y >= W - R) return false;
            if ((x < C && y < C) ||
                (x >= W - C && y < C) ||
                (x < C && y >= W - C) ||
                (x >= W - C && y >= W - C)) return false;
            return true;
        }

        struct SprigLeafSpec {
            float cx = 128.0f;
            float cy = 128.0f;
            float radius = 32.0f;
            float angle = 0.0f;       // radians: 0 = apex points up (-y)
            float tilt_x = 0.0f;      // tangent-space X tilt (radians)
            float tilt_y = 0.0f;      // tangent-space Y tilt (radians)
            float luma_mul = 1.0f;    // per-leaf linear luma jitter
            float warmth = 0.0f;      // [0, 1] young apical leaf yellow-green shift
            float rough_base = 0.70f; // [0.64, 0.78]
            float trans_base = 0.65f; // [0.54, 0.78]
            vec2  anchor_px{128.0f, 128.0f}; // sub-cluster woody petiole base
            int   subcluster_id = 0;  // 0..3
        };

        // Analytic per-leaf vein height (midrib + species lateral veins) in shape space [-1, 1]^2.
        struct AnalyticVein {
            float height = 0.0f;      // [0, 1]
            float midrib = 0.0f;      // [0, 1] strong woody midrib/petiole weight
            float dnx = 0.0f;         // normal slope X in leaf-local space
            float dny = 0.0f;         // normal slope Y in leaf-local space
        };

        AnalyticVein eval_leaf_veins(LeafShape sp, float lx, float ly) {
            AnalyticVein v{};
            // Central midrib: tapers from base (-0.96) to near apex (+0.85).
            if (ly >= -1.0f && ly <= 0.90f) {
                const float t_len = clampf((ly + 1.0f) * 0.5f, 0.0f, 1.0f);
                const float half_w = 0.105f - 0.065f * t_len;
                const float ax = std::abs(lx);
                if (ax < half_w) {
                    const float u = ax / half_w;
                    const float profile = (1.0f - u * u) * smoothstep(0.90f, 0.72f, ly);
                    v.midrib = profile;
                    v.height = profile;
                    // Ridge normal slopes away from centerline.
                    const float sgn = (lx >= 0.0f) ? 1.0f : -1.0f;
                    v.dnx += sgn * u * (1.0f - u) * 0.55f;
                }
            }

            // Species-specific secondary veins.
            auto add_vein_seg = [&](vec2 a, vec2 b, float hw, float strength) {
                float t = 0.0f;
                const float d = seg_dist(vec2{lx, ly}, a, b, &t);
                const float w_loc = hw * (1.0f - 0.45f * t);
                if (d < w_loc) {
                    const float u = d / w_loc;
                    const float h = (1.0f - u * u) * strength;
                    if (h > v.height) v.height = h;
                    const float dx = b.x - a.x;
                    const float dy = b.y - a.y;
                    const float l = std::sqrt(dx * dx + dy * dy);
                    if (l > 1e-4f) {
                        const float px = -dy / l;
                        const float py =  dx / l;
                        const float side = ((lx - a.x) * px + (ly - a.y) * py) >= 0.0f ? 1.0f : -1.0f;
                        v.dnx += px * side * u * (1.0f - u) * 0.35f * strength;
                        v.dny += py * side * u * (1.0f - u) * 0.35f * strength;
                    }
                }
            };

            if (sp == LeafShape::OakLobed) {
                const float roots[3] = { -0.40f, -0.05f, +0.30f };
                const float tx[3]    = {  0.34f,  0.52f,  0.42f };
                const float ty[3]    = { -0.22f, +0.18f, +0.54f };
                for (int k = 0; k < 3; ++k) {
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{+tx[k], ty[k]}, 0.055f, 0.65f);
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{-tx[k], ty[k]}, 0.055f, 0.65f);
                }
            } else if (sp == LeafShape::BirchSerrated) {
                const float roots[4] = { -0.52f, -0.24f, +0.05f, +0.34f };
                const float tx[4]    = {  0.48f,  0.50f,  0.38f,  0.24f };
                const float ty[4]    = { -0.28f, +0.02f, +0.32f, +0.58f };
                for (int k = 0; k < 4; ++k) {
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{+tx[k], ty[k]}, 0.048f, 0.60f);
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{-tx[k], ty[k]}, 0.048f, 0.60f);
                }
            } else if (sp == LeafShape::MapleStar) {
                const vec2 base{0.0f, -0.18f};
                add_vein_seg(base, vec2{+0.70f, +0.42f}, 0.068f, 0.80f);
                add_vein_seg(base, vec2{-0.70f, +0.42f}, 0.068f, 0.80f);
                add_vein_seg(base, vec2{+0.46f, -0.22f}, 0.058f, 0.70f);
                add_vein_seg(base, vec2{-0.46f, -0.22f}, 0.058f, 0.70f);
            } else if (sp == LeafShape::FernFrond) {
                const float roots[5] = { -0.56f, -0.26f, +0.04f, +0.34f, +0.62f };
                const float tx[5]    = {  0.32f,  0.46f,  0.48f,  0.38f,  0.22f };
                for (int k = 0; k < 5; ++k) {
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{+tx[k], roots[k] + 0.14f}, 0.045f, 0.55f);
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{-tx[k], roots[k] + 0.14f}, 0.045f, 0.55f);
                }
            } else if (sp == LeafShape::HydroBroadleaf) {
                const float roots[4] = { -0.46f, -0.16f, +0.14f, +0.44f };
                const float tx[4]    = {  0.50f,  0.62f,  0.50f,  0.32f };
                const float ty[4]    = { -0.20f, +0.12f, +0.42f, +0.66f };
                for (int k = 0; k < 4; ++k) {
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{+tx[k], ty[k]}, 0.052f, 0.62f);
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{-tx[k], ty[k]}, 0.052f, 0.62f);
                }
            } else if (sp == LeafShape::IvyBroadleaf) {
                // Iconic pale palmate English ivy venation radiating into all 5 lobes.
                const vec2 base{0.0f, -0.20f};
                add_vein_seg(base, vec2{+0.66f, +0.26f}, 0.072f, 0.88f);
                add_vein_seg(base, vec2{-0.66f, +0.26f}, 0.072f, 0.88f);
                add_vein_seg(base, vec2{+0.44f, -0.32f}, 0.060f, 0.78f);
                add_vein_seg(base, vec2{-0.44f, -0.32f}, 0.060f, 0.78f);
                add_vein_seg(vec2{0.0f, +0.24f}, vec2{+0.24f, +0.52f}, 0.048f, 0.65f);
                add_vein_seg(vec2{0.0f, +0.24f}, vec2{-0.24f, +0.52f}, 0.048f, 0.65f);
            } else if (sp == LeafShape::HangingVineLeaf) {
                const float roots[4] = { -0.44f, -0.14f, +0.16f, +0.44f };
                const float tx[4]    = {  0.52f,  0.56f,  0.40f,  0.22f };
                const float ty[4]    = { -0.18f, +0.12f, +0.40f, +0.66f };
                for (int k = 0; k < 4; ++k) {
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{+tx[k], ty[k]}, 0.052f, 0.68f);
                    add_vein_seg(vec2{0.0f, roots[k]}, vec2{-tx[k], ty[k]}, 0.052f, 0.68f);
                }
            }
            return v;
        }

        // Check if pixel (x, y) is within `gap` pixels of a DIFFERENT subcluster.
        // Enforces crisp organic breathing gaps between sub-clusters so thick
        // botanical rosettes never accidentally fuse into a single cell-wide blob.
        bool near_other_subcluster(const std::vector<uint8_t>& owner, int x, int y, uint8_t my_tag, int gap) {
            constexpr int W = K_LEAF_CELL_PX;
            const int y0 = std::max(0, y - gap);
            const int y1 = std::min(W - 1, y + gap);
            const int x0 = std::max(0, x - gap);
            const int x1 = std::min(W - 1, x + gap);
            for (int ny = y0; ny <= y1; ++ny) {
                for (int nx = x0; nx <= x1; ++nx) {
                    const uint8_t o = owner[static_cast<size_t>(ny) * W + nx];
                    if (o != 0u && o != my_tag) return true;
                }
            }
            return false;
        }

        // Stamp a thick mip-safe woody petiole stub (>= 4.5 px wide) inside one sub-cluster.
        void stamp_petiole_stub(CellChannels& c, std::vector<uint8_t>& owner,
                                vec2 a, vec2 b, float half_w, int subcluster_id) {
            constexpr int W = K_LEAF_CELL_PX;
            const uint8_t my_tag = static_cast<uint8_t>(subcluster_id + 1);
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len < 1.0f) return;

            const float ux = dx / len;
            const float uy = dy / len;
            const float px = -uy;
            const float py =  ux;

            const int min_x = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(a.x, b.x) - half_w - 1.0f)));
            const int max_x = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(a.x, b.x) + half_w + 1.0f)));
            const int min_y = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(a.y, b.y) - half_w - 1.0f)));
            const int max_y = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(a.y, b.y) + half_w + 1.0f)));

            for (int y = min_y; y <= max_y; ++y) {
                for (int x = min_x; x <= max_x; ++x) {
                    if (!in_sprig_safe_mask(x, y)) continue;
                    const vec2 pt{static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f};
                    float t = 0.0f;
                    const float d = seg_dist(pt, a, b, &t);
                    const float hw_t = half_w * (1.0f - 0.25f * t);
                    if (d > hw_t) continue;
                    if (near_other_subcluster(owner, x, y, my_tag, 1)) continue;

                    const size_t ci = static_cast<size_t>(y) * W + x;
                    // Signed cross-section offset [-1, 1] for cylindrical petiole normal.
                    // OpenGL +Y_up (+B = -dP/dV = -y_px): negate py when mapping to tangent +Y.
                    const float cross_s = clampf(((pt.x - a.x) * px + (pt.y - a.y) * py) / std::max(0.5f, hw_t), -1.0f, 1.0f);
                    const float nx =  px * cross_s * 0.72f;
                    const float ny = -py * cross_s * 0.72f;
                    const float nz = std::sqrt(std::max(0.20f, 1.0f - nx * nx - ny * ny));

                    // Warm woody olive-brown petiole tint (harmonized with NH-2b blue floor).
                    const float shade = 0.72f + 0.28f * (1.0f - std::abs(cross_s));
                    c.alpha[ci]    = 255;
                    c.albedo_r[ci] = srgb_byte(0.18f * shade);
                    c.albedo_g[ci] = srgb_byte(0.17f * shade);
                    c.albedo_b[ci] = srgb_byte(0.045f * shade);
                    c.norm_x[ci]   = u8_from_01(nx * 0.5f + 0.5f);
                    c.norm_y[ci]   = u8_from_01(ny * 0.5f + 0.5f);
                    c.norm_z[ci]   = u8_from_01(nz * 0.5f + 0.5f);
                    c.rough[ci]    = u8_from_01(0.84f);
                    // TRAP 2: woody petiole translucency strictly clamped [0.07, 0.11] (>= 0.05 floor!).
                    c.trans[ci]    = u8_from_01(0.085f + 0.02f * std::abs(cross_s));
                    owner[ci]      = my_tag;
                }
            }
        }

        // Stamp one fully shaded botanical leaf into a sprig CellChannels buffer.
        void stamp_sprig_leaf(CellChannels& c, std::vector<uint8_t>& owner,
                              LeafShape sp, const LeafShapeMesh& mesh,
                              const SprigLeafSpec& lf) {
            constexpr int W = K_LEAF_CELL_PX;
            const uint8_t my_tag = static_cast<uint8_t>(lf.subcluster_id + 1);
            const int si = static_cast<int>(sp);
            const float ca = std::cos(lf.angle);
            const float sa = std::sin(lf.angle);
            const float inv_r = 1.0f / std::max(1.0f, lf.radius);

            auto xf = [&](vec2 v) -> vec2 {
                const float rx = v.x * ca - v.y * sa;
                const float ry = v.x * sa + v.y * ca;
                // V-flip (shape +Y -> smaller pixel y).
                return vec2{ lf.cx + rx * lf.radius, lf.cy - ry * lf.radius };
            };

            // Compute screen-space triangle vertices & leaf bounding box.
            const size_t n_tris = mesh.tris.size() / 3;
            std::vector<vec2> px_verts(mesh.verts.size());
            float bmin_x = 1e9f, bmin_y = 1e9f, bmax_x = -1e9f, bmax_y = -1e9f;
            for (size_t i = 0; i < mesh.verts.size(); ++i) {
                px_verts[i] = xf(mesh.verts[i]);
                bmin_x = std::min(bmin_x, px_verts[i].x);
                bmin_y = std::min(bmin_y, px_verts[i].y);
                bmax_x = std::max(bmax_x, px_verts[i].x);
                bmax_y = std::max(bmax_y, px_verts[i].y);
            }

            // Rasterize local binary leaf coverage mask inside the leaf's pixel bbox
            // so we get clean edge distance for rim lighting & thin-edge translucency.
            const int x0 = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(bmin_x)));
            const int y0 = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(bmin_y)));
            const int x1 = std::min(W - K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::ceil(bmax_x)));
            const int y1 = std::min(W - K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::ceil(bmax_y)));
            if (x0 >= x1 || y0 >= y1) return;

            const int bw = x1 - x0;
            const int bh = y1 - y0;
            std::vector<uint8_t> local_mask(static_cast<size_t>(bw) * bh, 0);

            for (size_t t = 0; t < n_tris; ++t) {
                const vec2 a = px_verts[mesh.tris[t * 3 + 0]];
                const vec2 b = px_verts[mesh.tris[t * 3 + 1]];
                const vec2 d = px_verts[mesh.tris[t * 3 + 2]];

                const int tx0 = std::max(x0, static_cast<int>(std::floor(std::min({a.x, b.x, d.x}))));
                const int ty0 = std::max(y0, static_cast<int>(std::floor(std::min({a.y, b.y, d.y}))));
                const int tx1 = std::min(x1, static_cast<int>(std::ceil (std::max({a.x, b.x, d.x}))));
                const int ty1 = std::min(y1, static_cast<int>(std::ceil (std::max({a.y, b.y, d.y}))));

                for (int y = ty0; y < ty1; ++y) {
                    for (int x = tx0; x < tx1; ++x) {
                        const vec2 p{static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f};
                        const float w0 = edge_fn(b, d, p);
                        const float w1 = edge_fn(d, a, p);
                        const float w2 = edge_fn(a, b, p);
                        if ((w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) ||
                            (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f)) {
                            local_mask[static_cast<size_t>(y - y0) * bw + (x - x0)] = 255;
                        }
                    }
                }
            }

            // Compute subtle contact AO darken onto already-stamped leaves of the
            // same sub-cluster right outside this upper leaf's silhouette (1-2 px).
            for (int ly_i = 0; ly_i < bh; ++ly_i) {
                const int y = y0 + ly_i;
                for (int lx_i = 0; lx_i < bw; ++lx_i) {
                    if (local_mask[static_cast<size_t>(ly_i) * bw + lx_i]) continue;
                    const int x = x0 + lx_i;
                    const size_t ci = static_cast<size_t>(y) * W + x;
                    if (owner[ci] != my_tag) continue;
                    bool adj = false;
                    for (int dy = -2; dy <= 2 && !adj; ++dy) {
                        const int ny = ly_i + dy;
                        if (ny < 0 || ny >= bh) continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int nx = lx_i + dx;
                            if (nx < 0 || nx >= bw) continue;
                            if (local_mask[static_cast<size_t>(ny) * bw + nx]) { adj = true; break; }
                        }
                    }
                    if (adj) {
                        c.albedo_r[ci] = static_cast<uint8_t>((int(c.albedo_r[ci]) * 86) / 100);
                        c.albedo_g[ci] = static_cast<uint8_t>((int(c.albedo_g[ci]) * 86) / 100);
                        c.albedo_b[ci] = static_cast<uint8_t>((int(c.albedo_b[ci]) * 86) / 100);
                    }
                }
            }

            // Species linear base color (matching C3 P3 AO-tint level).
            constexpr float k_sprig_ao_tint = 0.86f;
            const float tilt_nx = std::sin(lf.tilt_x);
            const float tilt_ny = std::sin(lf.tilt_y);

            for (int ly_i = 0; ly_i < bh; ++ly_i) {
                const int y = y0 + ly_i;
                for (int lx_i = 0; lx_i < bw; ++lx_i) {
                    if (!local_mask[static_cast<size_t>(ly_i) * bw + lx_i]) continue;
                    const int x = x0 + lx_i;
                    if (!in_sprig_safe_mask(x, y)) continue;
                    if (near_other_subcluster(owner, x, y, my_tag, 1)) continue;

                    // Local edge-proximity check (how many of 8 neighbors at r=2 are inside).
                    int inside_nb = 0;
                    for (int dy = -2; dy <= 2; dy += 2) {
                        const int ny = ly_i + dy;
                        if (ny < 0 || ny >= bh) continue;
                        for (int dx = -2; dx <= 2; dx += 2) {
                            const int nx = lx_i + dx;
                            if (nx < 0 || nx >= bw) continue;
                            if (local_mask[static_cast<size_t>(ny) * bw + nx]) ++inside_nb;
                        }
                    }
                    const float edge_interior = static_cast<float>(inside_nb) / 9.0f;

                    // Invert leaf transform to recover exact shape-space (lx, ly) in [-1, 1]^2.
                    const float dx_px = (static_cast<float>(x) + 0.5f - lf.cx) * inv_r;
                    const float dy_px = -(static_cast<float>(y) + 0.5f - lf.cy) * inv_r; // undo V-flip
                    const float lx =  dx_px * ca + dy_px * sa;
                    const float ly = -dx_px * sa + dy_px * ca;

                    const AnalyticVein vn = eval_leaf_veins(sp, lx, ly);

                    // --- 1. Per-leaf Albedo ---
                    float lr = k_leaf_color[si].r * k_sprig_ao_tint * lf.luma_mul;
                    float lg = k_leaf_color[si].g * k_sprig_ao_tint * lf.luma_mul;
                    float lb = k_leaf_color[si].b * k_sprig_ao_tint * lf.luma_mul;

                    // Apical warmth (young outer leaves slightly warmer yellow-green).
                    lr *= (1.0f + 0.14f * lf.warmth);
                    lg *= (1.0f + 0.08f * lf.warmth);
                    lb *= (1.0f - 0.10f * lf.warmth);

                    // Per-leaf base-to-tip gradient (brighter at leaf tip, darker at petiole).
                    const float t_tip = clampf((ly + 1.0f) * 0.5f, 0.0f, 1.0f);
                    const float tip_grad = 0.80f + 0.24f * t_tip;
                    lr *= tip_grad; lg *= tip_grad; lb *= tip_grad;

                    // Subtle central-shoot AO where leaf bases meet the sub-cluster anchor.
                    const float da = std::sqrt((static_cast<float>(x) + 0.5f - lf.anchor_px.x) *
                                               (static_cast<float>(x) + 0.5f - lf.anchor_px.x) +
                                               (static_cast<float>(y) + 0.5f - lf.anchor_px.y) *
                                               (static_cast<float>(y) + 0.5f - lf.anchor_px.y));
                    const float shoot_ao = 0.84f + 0.16f * smoothstep(4.0f, 34.0f, da);
                    lr *= shoot_ao; lg *= shoot_ao; lb *= shoot_ao;

                    // Woody midrib & secondary vein tint (harmonized with NH-2b blue floor).
                    if (sp == LeafShape::IvyBroadleaf) {
                        // Characteristic pale silver-sage veins on English ivy (Hedera helix).
                        const float pv = std::max(vn.midrib, vn.height * 0.85f);
                        if (pv > 0.05f) {
                            const float m = 0.48f * pv;
                            lr = lr * (1.0f - m) + (0.24f * lf.luma_mul) * m;
                            lg = lg * (1.0f - m) + (0.36f * lf.luma_mul) * m;
                            lb = lb * (1.0f - m) + (0.11f * lf.luma_mul) * m;
                        }
                    } else if (sp == LeafShape::FernFrond || sp == LeafShape::HydroBroadleaf) {
                        // Fresh herbaceous green midrib/veins (brighter pale-green vascular spine).
                        if (vn.midrib > 0.01f) {
                            const float m = 0.34f * vn.midrib;
                            lr = lr * (1.0f - m) + (0.22f * lf.luma_mul) * m;
                            lg = lg * (1.0f - m) + (0.44f * lf.luma_mul) * m;
                            lb = lb * (1.0f - m) + (0.075f * lf.luma_mul) * m;
                        }
                        const float vein_dark = 1.0f - 0.08f * vn.height;
                        lr *= vein_dark; lg *= vein_dark; lb *= vein_dark;
                    } else {
                        if (vn.midrib > 0.01f) {
                            const float m = 0.35f * vn.midrib;
                            lr = lr * (1.0f - m) + (0.28f * lf.luma_mul) * m;
                            lg = lg * (1.0f - m) + (0.27f * lf.luma_mul) * m;
                            lb = lb * (1.0f - m) + (0.052f * lf.luma_mul) * m;
                        }
                        const float vein_dark = 1.0f - 0.12f * vn.height;
                        lr *= vein_dark; lg *= vein_dark; lb *= vein_dark;
                    }

                    // Subtle organic margin warmth at blade rim.
                    const float rim = 1.0f - smoothstep(0.35f, 0.90f, edge_interior);
                    lr = lr * (1.0f - 0.14f * rim) + (lr * 0.72f + 0.02f) * (0.14f * rim);
                    lg = lg * (1.0f - 0.14f * rim) + (lg * 0.68f)         * (0.14f * rim);
                    lb = lb * (1.0f - 0.14f * rim) + (lb * 0.55f)         * (0.14f * rim);

                    // --- 2. Per-leaf 3D Tangent-Space Normal ---
                    // Cross-blade V-cupping (~10 deg) + convex longitudinal arch + vein ridge.
                    const float cup_x = -std::tanh(lx * 3.8f) * 0.18f;
                    const float cup_y = +ly * 0.10f;
                    const float loc_nx = cup_x + vn.dnx;
                    const float loc_ny = cup_y + vn.dny;

                    // Rotate leaf-local normal into OpenGL cell tangent space (+x right = +T, +y up = +B = -dP/dV).
                    const float rot_nx =  loc_nx * ca - loc_ny * sa;
                    const float rot_ny = +(loc_nx * sa + loc_ny * ca);

                    // Add per-leaf 3D pitch/roll tilt (±18..28 deg) and normalize.
                    float nx = rot_nx + tilt_nx;
                    float ny = rot_ny + tilt_ny;
                    const float xy2 = nx * nx + ny * ny;
                    if (xy2 > 0.72f) {
                        const float sc = std::sqrt(0.72f / xy2);
                        nx *= sc; ny *= sc;
                    }
                    const float nz = std::sqrt(std::max(0.28f, 1.0f - nx * nx - ny * ny));

                    // --- 3. Per-leaf Roughness (glTF G in [0.48, 0.86]) ---
                    const float ro_lo = (sp == LeafShape::IvyBroadleaf) ? 0.48f
                                      : (sp == LeafShape::HydroBroadleaf || sp == LeafShape::HangingVineLeaf) ? 0.54f
                                      : 0.64f;
                    const float rough = clampf(lf.rough_base + 0.12f * vn.height + 0.04f * vn.midrib, ro_lo, 0.86f);

                    // --- 4. Per-leaf Translucency (strictly >= 0.065 on ALL alpha>0!) ---
                    float trans = lf.trans_base + 0.10f * (1.0f - edge_interior) + 0.06f * t_tip;
                    // Secondary veins block ~40%, woody midrib drops cleanly into [0.07, 0.12].
                    trans *= (1.0f - 0.42f * vn.height);
                    if (vn.midrib > 0.25f) {
                        const float w_mid = smoothstep(0.25f, 0.75f, vn.midrib);
                        trans = trans * (1.0f - w_mid) + 0.085f * w_mid;
                    }
                    trans = clampf(trans, 0.065f, 0.88f);

                    const size_t ci = static_cast<size_t>(y) * W + x;
                    c.alpha[ci]    = 255;
                    c.albedo_r[ci] = srgb_byte(lr);
                    c.albedo_g[ci] = srgb_byte(lg);
                    c.albedo_b[ci] = srgb_byte(lb);
                    c.norm_x[ci]   = u8_from_01(nx * 0.5f + 0.5f);
                    c.norm_y[ci]   = u8_from_01(ny * 0.5f + 0.5f);
                    c.norm_z[ci]   = u8_from_01(nz * 0.5f + 0.5f);
                    c.rough[ci]    = u8_from_01(rough);
                    c.trans[ci]    = u8_from_01(trans);
                    owner[ci]      = my_tag;
                }
            }
        }

        // Build one broadleaf botanical sprig cell (variant_row in {1, 2, 3}).
        // Strictly seed-independent: RNG keyed solely on (species, variant_row).
        CellChannels bake_broadleaf_sprig_cell(LeafShape sp, int variant_row,
                                               const std::array<int, 2>& cluster_cell_grid) {
            CellChannels c;
            std::vector<uint8_t> owner(CellChannels::N, 0);

            const LeafShapeMesh mesh = shape_mesh_for(sp);
            const float gscale = sprig_grid_scale(cluster_cell_grid);

            // Species-tuned scale & petiole length:
            // - Oak: broad overlapping rosettes along forked/alternating shoots (~0.30-0.36 fill)
            // - Birch: numerous slender smaller leaves along arching shoots (~0.26-0.32 fill)
            // - Maple: shorter petiole offset so cordate bases fill the shoot core (~0.30-0.36 fill)
            float sp_scale = 1.0f;
            float petiole_frac = 0.54f;
            if (sp == LeafShape::BirchSerrated) { sp_scale = 1.09f; petiole_frac = 0.46f; }
            else if (sp == LeafShape::MapleStar) { sp_scale = 0.84f; petiole_frac = 0.48f; }

            pcg32 rng;
            constexpr uint64_t k_stream_sprig = 0xB0'7A'01'5E'EDULL;
            rng.seed(static_cast<uint64_t>(sp) * 17ULL + static_cast<uint64_t>(variant_row) * 131ULL,
                     k_stream_sprig);

            auto rand_sym = [&]() -> float { return rng.next_float_01() * 2.0f - 1.0f; };

            std::vector<SprigLeafSpec> leaves;
            std::vector<std::tuple<vec2, vec2, int>> petioles;

            auto add_subcluster = [&](int sc_id, vec2 anchor, float base_dir_deg,
                                      int count, float spread_deg, float r_min, float r_max,
                                      float warmth_base, float out_tilt_deg) {
                for (int k = 0; k < count; ++k) {
                    const float frac = (count == 1) ? 0.0f
                        : (static_cast<float>(k) / static_cast<float>(count - 1) - 0.5f);
                    const float dir_deg = base_dir_deg + frac * spread_deg + rand_sym() * 9.0f;
                    const float dir_rad = dir_deg * k_deg;
                    const float r = (r_min + (r_max - r_min) * (0.5f + 0.5f * rand_sym())) * sp_scale * gscale;

                    // In pixel coords: angle=0 points apex to -Y, so forward = (-sin(a), -cos(a)).
                    const float fx = -std::sin(dir_rad);
                    const float fy = -std::cos(dir_rad);
                    const float petiole_len = petiole_frac * r;
                    float cx = anchor.x + fx * petiole_len;
                    float cy = anchor.y + fy * petiole_len;

                    // Keep every leaf naturally recessed >= 18 px from borders and away from corners.
                    const float margin = r + static_cast<float>(K_LEAF_SPRIG_RECESS_PX) + 2.0f;
                    cx = clampf(cx, margin, static_cast<float>(K_LEAF_CELL_PX) - margin);
                    cy = clampf(cy, margin, static_cast<float>(K_LEAF_CELL_PX) - margin);

                    // Per-leaf 3D tangent-space tilt (±18..28 deg outward + organic jitter).
                    // OpenGL +Y_up (+B = -y_px): outward along +B is -fy = +cos(dir_rad).
                    const float tilt_mag = (out_tilt_deg + rand_sym() * 6.0f) * k_deg;
                    const float tilt_x = clampf( fx * tilt_mag + rand_sym() * 11.0f * k_deg, -0.50f, 0.50f);
                    const float tilt_y = clampf(-fy * tilt_mag + rand_sym() * 11.0f * k_deg, -0.50f, 0.50f);

                    SprigLeafSpec lf;
                    lf.cx            = cx;
                    lf.cy            = cy;
                    lf.radius        = r;
                    lf.angle         = dir_rad;
                    lf.tilt_x        = tilt_x;
                    lf.tilt_y        = tilt_y;
                    lf.luma_mul      = 1.0f + rand_sym() * 0.13f;
                    lf.warmth        = clampf(warmth_base + rand_sym() * 0.18f, 0.0f, 1.0f);
                    lf.rough_base    = clampf(0.70f + rand_sym() * 0.06f, 0.64f, 0.78f);
                    lf.trans_base    = clampf(0.64f + rand_sym() * 0.09f, 0.52f, 0.76f);
                    lf.anchor_px     = anchor;
                    lf.subcluster_id = sc_id;

                    // Extend thick petiole stub cleanly into the leaf palm/midrib so it never detaches.
                    const vec2 leaf_join{ cx - fx * (0.08f * r), cy - fy * (0.08f * r) };
                    petioles.emplace_back(anchor, leaf_join, sc_id);
                    leaves.push_back(lf);
                }
            };

            if (sp == LeafShape::BirchSerrated) {
                // Lush asymmetric silver-birch shoots: natural 5-10 px sky pockets, zero
                // sticker trenches, zero central donut hole, distinct silhouettes per row.
                if (variant_row == 1) {
                    // Var A: Forked Y-branch terminal shoot (core crosses center-left, forked apex)
                    add_subcluster(3, vec2{ 82.0f, 184.0f},  136.0f, 3,  86.0f, 39.0f, 46.0f, 0.14f, 23.0f);
                    add_subcluster(2, vec2{168.0f, 174.0f}, -126.0f, 3,  90.0f, 41.0f, 49.0f, 0.26f, 26.0f);
                    add_subcluster(0, vec2{108.0f, 112.0f},   34.0f, 3,  96.0f, 43.0f, 51.0f, 0.44f, 24.0f);
                    add_subcluster(1, vec2{172.0f,  86.0f},  -42.0f, 3,  90.0f, 39.0f, 47.0f, 0.80f, 22.0f);
                } else if (variant_row == 2) {
                    // Var B: Curved S-arc lateral shoot (sweeps lower-right -> core -> upper-left)
                    add_subcluster(3, vec2{148.0f, 197.0f}, -162.0f, 3,  84.0f, 38.0f, 45.0f, 0.16f, 24.0f);
                    add_subcluster(2, vec2{ 68.0f, 146.0f},  104.0f, 3,  88.0f, 41.0f, 49.0f, 0.30f, 26.0f);
                    add_subcluster(0, vec2{146.0f, 126.0f},  -62.0f, 3,  94.0f, 43.0f, 51.0f, 0.48f, 25.0f);
                    add_subcluster(1, vec2{ 98.0f,  72.0f},   16.0f, 3,  88.0f, 38.0f, 46.0f, 0.82f, 22.0f);
                } else {
                    // Var C: Open dappled 3-cluster arching twiglet
                    add_subcluster(2, vec2{112.0f, 172.0f},  162.0f, 3, 108.0f, 42.0f, 50.0f, 0.18f, 24.0f);
                    add_subcluster(1, vec2{168.0f, 124.0f},  -70.0f, 3, 112.0f, 44.0f, 52.0f, 0.40f, 26.0f);
                    add_subcluster(0, vec2{ 94.0f,  84.0f},   32.0f, 3, 108.0f, 41.0f, 49.0f, 0.78f, 22.0f);
                }
            } else if (variant_row == 1) {
                // Var A: Asymmetric forked Y-shoot (core leaf group fills center-left; zero donut ring).
                if (sp == LeafShape::MapleStar) {
                    add_subcluster(3, vec2{ 82.0f, 184.0f},  138.0f, 2,  82.0f, 44.0f, 52.0f, 0.12f, 23.0f);
                    add_subcluster(2, vec2{172.0f, 170.0f}, -124.0f, 3,  88.0f, 45.0f, 53.0f, 0.28f, 26.0f);
                    add_subcluster(0, vec2{112.0f, 116.0f},   32.0f, 3,  96.0f, 47.0f, 55.0f, 0.42f, 24.0f);
                    add_subcluster(1, vec2{172.0f,  84.0f},  -40.0f, 3,  88.0f, 42.0f, 50.0f, 0.78f, 21.0f);
                } else {
                    // Oak Var A: Forked terminal shoot sweeping lower-left -> center -> upper-right/left
                    add_subcluster(3, vec2{ 84.0f, 184.0f},  136.0f, 2,  84.0f, 44.0f, 52.0f, 0.12f, 23.0f);
                    add_subcluster(2, vec2{170.0f, 170.0f}, -122.0f, 3,  90.0f, 45.0f, 53.0f, 0.28f, 26.0f);
                    add_subcluster(0, vec2{108.0f, 114.0f},   36.0f, 3,  98.0f, 47.0f, 55.0f, 0.40f, 24.0f);
                    add_subcluster(1, vec2{172.0f,  84.0f},  -38.0f, 3,  90.0f, 42.0f, 50.0f, 0.78f, 21.0f);
                }
            } else if (variant_row == 2) {
                // Var B (default cluster row): Elongated curved S-arc lateral shoot (distinct from Var A).
                if (sp == LeafShape::MapleStar) {
                    add_subcluster(3, vec2{148.0f, 192.0f}, -164.0f, 2,  82.0f, 44.0f, 52.0f, 0.14f, 24.0f);
                    add_subcluster(2, vec2{ 68.0f, 144.0f},  102.0f, 3,  88.0f, 46.0f, 54.0f, 0.30f, 26.0f);
                    add_subcluster(0, vec2{144.0f, 124.0f},  -64.0f, 3,  94.0f, 47.0f, 55.0f, 0.46f, 25.0f);
                    add_subcluster(1, vec2{ 98.0f,  72.0f},   18.0f, 3,  88.0f, 42.0f, 50.0f, 0.78f, 22.0f);
                } else {
                    add_subcluster(3, vec2{144.0f, 192.0f}, -160.0f, 2,  84.0f, 44.0f, 52.0f, 0.15f, 23.0f);
                    add_subcluster(2, vec2{ 70.0f, 146.0f},  104.0f, 3,  90.0f, 46.0f, 54.0f, 0.28f, 26.0f);
                    add_subcluster(0, vec2{144.0f, 124.0f},  -66.0f, 3,  96.0f, 47.0f, 55.0f, 0.44f, 25.0f);
                    add_subcluster(1, vec2{ 98.0f,  74.0f},   14.0f, 3,  88.0f, 42.0f, 50.0f, 0.80f, 21.0f);
                }
            } else {
                // Var C (Row 3): Open dappled 3-cluster twiglet with natural interior sky pockets.
                add_subcluster(2, vec2{112.0f, 170.0f},  164.0f, 2,  96.0f, 46.0f, 54.0f, 0.18f, 24.0f);
                add_subcluster(1, vec2{166.0f, 124.0f},  -72.0f, 3, 112.0f, 46.0f, 54.0f, 0.38f, 26.0f);
                add_subcluster(0, vec2{ 96.0f,  86.0f},   34.0f, 3, 110.0f, 43.0f, 51.0f, 0.76f, 22.0f);
            }

            // Stamp thick petiole stubs first (underneath leaf bases), then leaves back-to-front.
            for (const auto& [pa, pb, sc_id] : petioles) {
                stamp_petiole_stub(c, owner, pa, pb, 2.4f, sc_id);
            }
            for (const auto& lf : leaves) {
                stamp_sprig_leaf(c, owner, sp, mesh, lf);
            }

            dilate_cell_channels(c, 6, K_LEAF_CELL_PAD_PX);
            return c;
        }

        // ---- Pine Conifer Cells (Rows 1..3 x Col 1) ----

        // Stamp one tapered angled pine needle into a CellChannels buffer.
        // If `wrap_v` is true, y wraps periodically inside [pad, W-pad) for seamless V-tiling.
        void stamp_pine_needle(CellChannels& c, std::vector<uint8_t>* owner,
                               vec2 base, float angle_rad, float len_px, float base_hw,
                               LinearRgb col, float tilt_z_bias, float rough_v, float trans_v,
                               bool wrap_v, bool respect_sprig_mask, int subcluster_id) {
            constexpr int W = K_LEAF_CELL_PX;
            constexpr int pad = K_LEAF_CELL_PAD_PX;
            constexpr int usable = K_LEAF_CELL_USABLE_PX;
            const uint8_t my_tag = static_cast<uint8_t>(subcluster_id + 1);

            const float ux = std::cos(angle_rad);
            const float uy = std::sin(angle_rad);
            const float px = -uy;
            const float py =  ux;

            const vec2 tip{ base.x + ux * len_px, base.y + uy * len_px };
            const float max_hw = base_hw + 1.0f;
            const int x0 = std::max(pad, static_cast<int>(std::floor(std::min(base.x, tip.x) - max_hw)));
            const int x1 = std::min(W - pad - 1, static_cast<int>(std::ceil(std::max(base.x, tip.x) + max_hw)));
            const int y0 = static_cast<int>(std::floor(std::min(base.y, tip.y) - max_hw));
            const int y1 = static_cast<int>(std::ceil(std::max(base.y, tip.y) + max_hw));

            for (int raw_y = y0; raw_y <= y1; ++raw_y) {
                int y = raw_y;
                if (wrap_v) {
                    int rel = (raw_y - pad) % usable;
                    if (rel < 0) rel += usable;
                    y = pad + rel;
                } else {
                    if (y < pad || y >= W - pad) continue;
                }
                for (int x = x0; x <= x1; ++x) {
                    if (respect_sprig_mask && !in_sprig_safe_mask(x, y)) continue;
                    const float dx = static_cast<float>(x) + 0.5f - base.x;
                    const float dy = static_cast<float>(raw_y) + 0.5f - base.y;
                    const float along = dx * ux + dy * uy;
                    if (along < 0.0f || along > len_px) continue;

                    const float t = along / len_px;
                    // Taper cleanly toward pointed tip (keep >= 1.1 px near base so mip-safe).
                    const float hw_t = base_hw * (1.0f - 0.65f * t * t);
                    const float perp = dx * px + dy * py;
                    if (std::abs(perp) > hw_t) continue;
                    if (owner && near_other_subcluster(*owner, x, y, my_tag, 2)) continue;

                    const float s = clampf(perp / std::max(0.5f, hw_t), -1.0f, 1.0f);
                    // Cylindrical cross-section normal rotated along the needle + slight 3D pitch.
                    // Pine BranchStrip (wrap_v=true) keeps its V-tileable cross-section normal;
                    // Pine whorls (wrap_v=false) add a convex OpenGL +Y_up (+B = -dP/dV = -y_px)
                    // bough-dome macro normal so sunlit upper needles face +B and lower needles -B.
                    float nx = 0.0f;
                    float ny = 0.0f;
                    if (wrap_v) {
                        nx = px * s * 0.78f + ux * tilt_z_bias;
                        ny = py * s * 0.78f + uy * tilt_z_bias;
                    } else {
                        const float dome_x = clampf((static_cast<float>(x) + 0.5f - 128.0f) / 96.0f, -1.0f, 1.0f);
                        const float dome_y = clampf(-(static_cast<float>(y) + 0.5f - 128.0f) / 96.0f, -1.0f, 1.0f);
                        nx = px * s * 0.44f + ux * (0.18f + tilt_z_bias * 0.45f) + dome_x * 0.46f;
                        ny = -py * s * 0.44f - uy * (0.18f + tilt_z_bias * 0.45f) + dome_y * 0.46f;
                    }
                    const float xy2 = nx * nx + ny * ny;
                    if (xy2 > 0.82f) {
                        const float sc = std::sqrt(0.82f / xy2);
                        nx *= sc; ny *= sc;
                    }
                    const float nz = std::sqrt(std::max(0.18f, 1.0f - nx * nx - ny * ny));

                    // Base-to-tip needle shading: darker sheath base, brighter young needle tip.
                    const float tip_luma = 0.78f + 0.30f * t;
                    const float cyl_ao   = 0.85f + 0.15f * std::sqrt(std::max(0.0f, 1.0f - s * s));
                    const float lr = col.r * tip_luma * cyl_ao;
                    const float lg = col.g * tip_luma * cyl_ao;
                    const float lb = col.b * tip_luma * cyl_ao;

                    // Woody fascicle sheath at very base (t < 0.12): darker & lower trans (>= 0.08).
                    // J7: PineNeedle cells carry CLM5 Table 2.3.1 NET-over-BDT ratio (0.71 / 0.50 = 1.42x)
                    // directly in the shared atlas so all 24 runtime GLBs deduplicate to one PNG.
                    float tr = trans_v * (0.85f + 0.20f * t) * K_CLM5_NEEDLE_TRANSLUCENCY_SCALE;
                    float ro = rough_v;
                    if (t < 0.12f) {
                        const float sheath = 1.0f - t / 0.12f;
                        tr = tr * (1.0f - sheath) + (0.09f * K_CLM5_NEEDLE_TRANSLUCENCY_SCALE) * sheath;
                        ro = ro + 0.08f * sheath;
                    }
                    tr = clampf(tr, 0.075f, 0.96f);
                    ro = clampf(ro, 0.64f, 0.86f);

                    const size_t ci = static_cast<size_t>(y) * W + x;
                    c.alpha[ci]    = 255;
                    c.albedo_r[ci] = srgb_byte(lr);
                    c.albedo_g[ci] = srgb_byte(lg);
                    c.albedo_b[ci] = srgb_byte(lb);
                    c.norm_x[ci]   = u8_from_01(nx * 0.5f + 0.5f);
                    c.norm_y[ci]   = u8_from_01(ny * 0.5f + 0.5f);
                    c.norm_z[ci]   = u8_from_01(nz * 0.5f + 0.5f);
                    c.rough[ci]    = u8_from_01(ro);
                    c.trans[ci]    = u8_from_01(tr);
                    if (owner) (*owner)[ci] = my_tag;
                }
            }
        }

        // Cell (1, 1): V-tileable angled V-fanned pine needle fascicle shoot for BranchStrip.
        CellChannels bake_pine_fascicle_strip_cell() {
            CellChannels c;
            pcg32 rng;
            rng.seed(0x91'4E'57'1BULL, 0xC3'01'01ULL);
            auto rand_sym = [&]() -> float { return rng.next_float_01() * 2.0f - 1.0f; };

            constexpr LinearRgb pine_base = k_leaf_color[int(LeafShape::PineNeedle)];
            constexpr int k_whorls = 8;
            const float pad = static_cast<float>(K_LEAF_CELL_PAD_PX);
            const float usable = static_cast<float>(K_LEAF_CELL_USABLE_PX);
            const float pitch_y = usable / static_cast<float>(k_whorls);

            for (int w = 0; w < k_whorls; ++w) {
                const float y_w = pad + (static_cast<float>(w) + 0.5f) * pitch_y;
                // Fascicle bundles fanning forward-left and forward-right in V-chevrons.
                for (int side = -1; side <= 1; side += 2) {
                    const float bx = 128.0f + static_cast<float>(side) * (2.0f + rand_sym() * 1.5f);
                    const float by = y_w + rand_sym() * 2.5f;
                    const float fasc_luma = 1.0f + rand_sym() * 0.14f;
                    const float fasc_warm = rng.next_float_01();
                    const LinearRgb col{
                        pine_base.r * fasc_luma * (1.0f + 0.14f * fasc_warm),
                        pine_base.g * fasc_luma * (1.0f + 0.08f * fasc_warm),
                        pine_base.b * fasc_luma * (1.0f - 0.08f * fasc_warm),
                    };
                    // 4 needles per side fascicle at forward V-angles (28..56 deg off +Y/-Y).
                    for (int n = 0; n < 4; ++n) {
                        const float fan = (static_cast<float>(n) / 3.0f) * 28.0f + 26.0f + rand_sym() * 4.0f;
                        // side=+1 fans right & forward (-Y); side=-1 fans left & forward (-Y).
                        const float ang = (side > 0) ? (-fan * k_deg) : (-(180.0f - fan) * k_deg);
                        const float len = 84.0f + rand_sym() * 22.0f;
                        const float hw  = 2.6f + rand_sym() * 0.5f;
                        const float tilt = rand_sym() * 0.25f;
                        const float ro = 0.72f + rand_sym() * 0.07f;
                        const float tr = 0.60f + rand_sym() * 0.08f;
                        stamp_pine_needle(c, nullptr, vec2{bx, by}, ang, len, hw, col, tilt, ro, tr,
                                          /*wrap_v=*/true, /*respect_sprig_mask=*/false, 0);
                    }
                }
            }

            dilate_cell_channels(c, 6, K_LEAF_CELL_PAD_PX);
            return c;
        }

        // Stamp a warm golden-ochre apical pine candle bud inside a sub-cluster.
        void stamp_pine_candle(CellChannels& c, std::vector<uint8_t>& owner,
                               vec2 base, float angle_rad, float len_px, float base_hw,
                               int subcluster_id) {
            constexpr int W = K_LEAF_CELL_PX;
            const uint8_t my_tag = static_cast<uint8_t>(subcluster_id + 1);
            const float ux = std::cos(angle_rad);
            const float uy = std::sin(angle_rad);
            const float px = -uy;
            const float py =  ux;
            const vec2 tip{ base.x + ux * len_px, base.y + uy * len_px };
            const float max_hw = base_hw + 2.0f;
            const int x0 = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(base.x, tip.x) - max_hw)));
            const int x1 = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(base.x, tip.x) + max_hw)));
            const int y0 = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(base.y, tip.y) - max_hw)));
            const int y1 = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(base.y, tip.y) + max_hw)));

            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    if (!in_sprig_safe_mask(x, y)) continue;
                    const float dx = static_cast<float>(x) + 0.5f - base.x;
                    const float dy = static_cast<float>(y) + 0.5f - base.y;
                    const float along = dx * ux + dy * uy;
                    if (along < 0.0f || along > len_px) continue;
                    const float t = along / len_px;
                    // Rounded tapered pine candle profile.
                    const float hw_t = base_hw * std::sin(clampf(t, 0.05f, 0.98f) * k_pi * 0.85f + 0.15f);
                    const float perp = dx * px + dy * py;
                    if (std::abs(perp) > hw_t) continue;
                    if (near_other_subcluster(owner, x, y, my_tag, 2)) continue;

                    const float s = clampf(perp / std::max(0.5f, hw_t), -1.0f, 1.0f);
                    const float dome_x = clampf((static_cast<float>(x) + 0.5f - 128.0f) / 96.0f, -1.0f, 1.0f);
                    const float dome_y = clampf(-(static_cast<float>(y) + 0.5f - 128.0f) / 96.0f, -1.0f, 1.0f);
                    float nx = px * s * 0.50f + dome_x * 0.42f;
                    float ny = -py * s * 0.50f + dome_y * 0.42f;
                    const float xy2 = nx * nx + ny * ny;
                    if (xy2 > 0.78f) {
                        const float sc = std::sqrt(0.78f / xy2);
                        nx *= sc; ny *= sc;
                    }
                    const float nz = std::sqrt(std::max(0.22f, 1.0f - nx * nx - ny * ny));

                    const float cyl = 0.78f + 0.22f * std::sqrt(std::max(0.0f, 1.0f - s * s));
                    // Warm golden-olive young pine shoot candle (harmonized with NH-2b blue floor).
                    const float lr = (0.24f + 0.10f * t) * cyl;
                    const float lg = (0.29f + 0.09f * t) * cyl;
                    const float lb = (0.045f + 0.015f * t) * cyl;
                    const size_t ci = static_cast<size_t>(y) * W + x;
                    c.alpha[ci]    = 255;
                    c.albedo_r[ci] = srgb_byte(lr);
                    c.albedo_g[ci] = srgb_byte(lg);
                    c.albedo_b[ci] = srgb_byte(lb);
                    c.norm_x[ci]   = u8_from_01(nx * 0.5f + 0.5f);
                    c.norm_y[ci]   = u8_from_01(ny * 0.5f + 0.5f);
                    c.norm_z[ci]   = u8_from_01(nz * 0.5f + 0.5f);
                    c.rough[ci]    = u8_from_01(0.78f);
                    c.trans[ci]    = u8_from_01(0.24f + 0.14f * t);
                    owner[ci]      = my_tag;
                }
            }
        }

        // Cells (2, 1) and (3, 1): Enriched Asymmetric Pine Bough Fan (2,1) and
        // Multi-Shoot Conifer Spray with Apical Candles (3,1).
        CellChannels bake_pine_whorl_cell(int variant_row, const std::array<int, 2>& cluster_cell_grid) {
            CellChannels c;
            std::vector<uint8_t> owner(CellChannels::N, 0);
            const float gscale = sprig_grid_scale(cluster_cell_grid);

            pcg32 rng;
            rng.seed(static_cast<uint64_t>(variant_row) * 137ULL + 0x91'4E'C0'41ULL, 0xB0'7A'02'5E'EDULL);
            auto rand_sym = [&]() -> float { return rng.next_float_01() * 2.0f - 1.0f; };
            constexpr LinearRgb pine_base = k_leaf_color[int(LeafShape::PineNeedle)];

            // Stamp a short woody conifer shoot spine + deep-shadow interior needles +
            // lush mid/sunlit outer needles inside one sub-cluster.
            auto add_pine_rosette = [&](int sc_id, vec2 twig_start, vec2 anchor,
                                        float base_deg, int needles, float spread_deg,
                                        float len_min, float len_max, float warmth, float luma_bias) {
                // Woody shoot stub underneath needle rosette.
                stamp_petiole_stub(c, owner, twig_start, anchor, 3.2f * std::max(0.70f, gscale), sc_id);

                // Two depth passes: darker inner shadow needles first, brighter sunlit outer needles on top.
                const int inner_count = needles / 2;
                for (int pass = 0; pass < 2; ++pass) {
                    const int k0 = (pass == 0) ? 0 : inner_count;
                    const int k1 = (pass == 0) ? inner_count : needles;
                    const float pass_luma = (pass == 0) ? 0.76f : 1.10f;
                    const float pass_warm = (pass == 0) ? (warmth * 0.45f) : warmth;
                    for (int k = k0; k < k1; ++k) {
                        const int local_n = std::max(1, k1 - k0);
                        const float frac = (local_n == 1) ? 0.0f
                            : (static_cast<float>(k - k0) / static_cast<float>(local_n - 1) - 0.5f);
                        const float ang = (base_deg + frac * spread_deg + rand_sym() * 11.0f) * k_deg;
                        const float len = (len_min + (len_max - len_min) * (0.5f + 0.5f * rand_sym())) * gscale;
                        const float hw  = (3.8f + rand_sym() * 0.75f) * std::max(0.68f, gscale);
                        const float luma = luma_bias * pass_luma * (1.0f + rand_sym() * 0.16f);
                        const LinearRgb col{
                            pine_base.r * luma * (1.0f + 0.24f * pass_warm),
                            pine_base.g * luma * (1.0f + 0.14f * pass_warm),
                            pine_base.b * luma * (1.0f - 0.12f * pass_warm),
                        };
                        const float along_twig = (pass == 0) ? 0.35f : 0.85f;
                        const vec2 stem_pt{
                            twig_start.x + (anchor.x - twig_start.x) * along_twig + rand_sym() * 6.0f,
                            twig_start.y + (anchor.y - twig_start.y) * along_twig + rand_sym() * 6.0f,
                        };
                        const float tilt = rand_sym() * 0.28f;
                        const float ro = (pass == 0 ? 0.78f : 0.70f) + rand_sym() * 0.06f;
                        const float tr = (pass == 0 ? 0.46f : 0.64f) + rand_sym() * 0.09f;
                        stamp_pine_needle(c, &owner, stem_pt, ang, len, hw, col, tilt, ro, tr,
                                          /*wrap_v=*/false, /*respect_sprig_mask=*/true, sc_id);
                    }
                }
            };

            if (variant_row == 2) {
                // Cell (2,1): Asymmetric Pine Bough Fan — central bough rosette crossing
                // the cell core flanked by 3 asymmetric outer sub-boughs (rich evergreen
                // depth, sunlit outer tips, zero hollow center, crisp 2-px organic gaps).
                add_pine_rosette(0, vec2{122.0f, 134.0f}, vec2{128.0f, 122.0f},  -62.0f, 20, 220.0f, 46.0f, 78.0f, 0.56f, 1.04f);
                add_pine_rosette(3, vec2{ 98.0f, 168.0f}, vec2{ 84.0f, 150.0f},  144.0f, 17, 158.0f, 44.0f, 74.0f, 0.22f, 0.88f);
                add_pine_rosette(2, vec2{148.0f, 162.0f}, vec2{164.0f, 146.0f},   18.0f, 17, 158.0f, 46.0f, 76.0f, 0.36f, 0.96f);
                add_pine_rosette(1, vec2{144.0f, 108.0f}, vec2{158.0f,  88.0f},  -42.0f, 17, 154.0f, 44.0f, 74.0f, 0.80f, 1.12f);
            } else {
                // Cell (3,1): Asymmetric Multi-Shoot Conifer Spray + Sunlit Apical Candles —
                // central core shoot + 3 uneven lateral shoots and warm young candle buds.
                add_pine_rosette(0, vec2{124.0f, 132.0f}, vec2{118.0f, 106.0f},  -98.0f, 20, 215.0f, 46.0f, 80.0f, 0.82f, 1.12f);
                add_pine_rosette(3, vec2{136.0f, 174.0f}, vec2{148.0f, 158.0f},   68.0f, 16, 156.0f, 42.0f, 72.0f, 0.26f, 0.88f);
                add_pine_rosette(2, vec2{ 96.0f, 142.0f}, vec2{ 80.0f, 124.0f},  196.0f, 17, 162.0f, 46.0f, 76.0f, 0.44f, 0.98f);
                add_pine_rosette(1, vec2{152.0f, 126.0f}, vec2{168.0f, 108.0f},  -20.0f, 16, 154.0f, 44.0f, 74.0f, 0.68f, 1.06f);

                // Warm golden-olive apical pine candles tipping the young outer shoots.
                stamp_pine_candle(c, owner, vec2{118.0f, 106.0f}, -94.0f * k_deg, 24.0f * gscale, 4.4f * std::max(0.7f, gscale), 0);
                stamp_pine_candle(c, owner, vec2{168.0f, 108.0f}, -24.0f * k_deg, 20.0f * gscale, 3.8f * std::max(0.7f, gscale), 1);
                stamp_pine_candle(c, owner, vec2{ 80.0f, 124.0f}, 202.0f * k_deg, 19.0f * gscale, 3.8f * std::max(0.7f, gscale), 2);
            }

            dilate_cell_channels(c, 6, K_LEAF_CELL_PAD_PX);
            return c;
        }

        // Stamp a herbaceous green petiole / rachis segment for FernFrond & HydroBroadleaf.
        void stamp_herbaceous_petiole(CellChannels& c, std::vector<uint8_t>& owner,
                                      vec2 a, vec2 b, float half_w, int subcluster_id) {
            constexpr int W = K_LEAF_CELL_PX;
            const uint8_t my_tag = static_cast<uint8_t>(subcluster_id + 1);
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len < 1.0f) return;

            const float ux = dx / len;
            const float uy = dy / len;
            const float px = -uy;
            const float py =  ux;

            const int min_x = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(a.x, b.x) - half_w - 1.0f)));
            const int max_x = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(a.x, b.x) + half_w + 1.0f)));
            const int min_y = std::max(K_LEAF_SPRIG_RECESS_PX, static_cast<int>(std::floor(std::min(a.y, b.y) - half_w - 1.0f)));
            const int max_y = std::min(W - K_LEAF_SPRIG_RECESS_PX - 1, static_cast<int>(std::ceil(std::max(a.y, b.y) + half_w + 1.0f)));

            for (int y = min_y; y <= max_y; ++y) {
                for (int x = min_x; x <= max_x; ++x) {
                    if (!in_sprig_safe_mask(x, y)) continue;
                    const vec2 pt{static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f};
                    float t = 0.0f;
                    const float d = seg_dist(pt, a, b, &t);
                    const float hw_t = half_w * (1.0f - 0.30f * t);
                    if (d > hw_t) continue;
                    if (near_other_subcluster(owner, x, y, my_tag, 1)) continue;

                    const size_t ci = static_cast<size_t>(y) * W + x;
                    const float cross_s = clampf(((pt.x - a.x) * px + (pt.y - a.y) * py) / std::max(0.5f, hw_t), -1.0f, 1.0f);
                    const float nx =  px * cross_s * 0.65f;
                    const float ny = -py * cross_s * 0.65f;
                    const float nz = std::sqrt(std::max(0.25f, 1.0f - nx * nx - ny * ny));

                    const float shade = 0.78f + 0.24f * (1.0f - std::abs(cross_s));
                    c.alpha[ci]    = 255;
                    c.albedo_r[ci] = srgb_byte(0.145f * shade);
                    c.albedo_g[ci] = srgb_byte(0.320f * shade);
                    c.albedo_b[ci] = srgb_byte(0.052f * shade);
                    c.norm_x[ci]   = u8_from_01(nx * 0.5f + 0.5f);
                    c.norm_y[ci]   = u8_from_01(ny * 0.5f + 0.5f);
                    c.norm_z[ci]   = u8_from_01(nz * 0.5f + 0.5f);
                    c.rough[ci]    = u8_from_01(0.62f);
                    c.trans[ci]    = u8_from_01(0.28f + 0.08f * (1.0f - std::abs(cross_s)));
                    owner[ci]      = my_tag;
                }
            }
        }

        // Bake one botanical sprig cell (Rows 1..3 of the 2nd 4x4 Botanical Atlas).
        CellChannels bake_botanical_sprig_cell(LeafShape sp, int variant_row,
                                               const std::array<int, 2>& cluster_cell_grid) {
            CellChannels c;
            std::vector<uint8_t> owner(CellChannels::N, 0);

            const LeafShapeMesh mesh = shape_mesh_for(sp);
            const float gscale = sprig_grid_scale(cluster_cell_grid);

            pcg32 rng;
            constexpr uint64_t k_stream_bot = 0xB0'7A'04'5E'EDULL;
            rng.seed(static_cast<uint64_t>(sp) * 31ULL + static_cast<uint64_t>(variant_row) * 149ULL,
                     k_stream_bot);
            auto rand_sym = [&]() -> float { return rng.next_float_01() * 2.0f - 1.0f; };

            std::vector<SprigLeafSpec> leaves;
            std::vector<std::tuple<vec2, vec2, int>> petioles;

            const bool herbaceous = (sp == LeafShape::FernFrond || sp == LeafShape::HydroBroadleaf);
            const float rough_center = (sp == LeafShape::IvyBroadleaf) ? 0.54f
                                     : (sp == LeafShape::HydroBroadleaf) ? 0.58f
                                     : (sp == LeafShape::HangingVineLeaf) ? 0.60f
                                     : 0.66f;
            const float trans_center = (sp == LeafShape::FernFrond) ? 0.72f
                                     : (sp == LeafShape::HydroBroadleaf) ? 0.68f
                                     : (sp == LeafShape::IvyBroadleaf) ? 0.52f
                                     : 0.62f;

            auto add_leaf_at = [&](int sc_id, vec2 anchor, vec2 center, float dir_deg, float radius,
                                   float warmth, float tilt_deg) {
                const float r = radius * gscale;
                const float margin = r + static_cast<float>(K_LEAF_SPRIG_RECESS_PX) + 2.0f;
                const float cx = clampf(center.x, margin, static_cast<float>(K_LEAF_CELL_PX) - margin);
                const float cy = clampf(center.y, margin, static_cast<float>(K_LEAF_CELL_PX) - margin);
                const float dir_rad = dir_deg * k_deg;
                const float fx = -std::sin(dir_rad);
                const float fy = -std::cos(dir_rad);
                const float tilt_mag = (tilt_deg + rand_sym() * 5.0f) * k_deg;

                SprigLeafSpec lf;
                lf.cx            = cx;
                lf.cy            = cy;
                lf.radius        = r;
                lf.angle         = dir_rad;
                lf.tilt_x        = clampf( fx * tilt_mag + rand_sym() * 9.0f * k_deg, -0.48f, 0.48f);
                lf.tilt_y        = clampf(-fy * tilt_mag + rand_sym() * 9.0f * k_deg, -0.48f, 0.48f);
                lf.luma_mul      = 1.0f + rand_sym() * 0.13f;
                lf.warmth        = clampf(warmth + rand_sym() * 0.16f, 0.0f, 1.0f);
                lf.rough_base    = clampf(rough_center + rand_sym() * 0.05f, 0.48f, 0.78f);
                lf.trans_base    = clampf(trans_center + rand_sym() * 0.08f, 0.44f, 0.80f);
                lf.anchor_px     = anchor;
                lf.subcluster_id = sc_id;

                const vec2 leaf_join{ cx - fx * (0.10f * r), cy - fy * (0.10f * r) };
                petioles.emplace_back(anchor, leaf_join, sc_id);
                leaves.push_back(lf);
            };

            if (sp == LeafShape::FernFrond) {
                // Pinnate arching fern frond sprays: 3 curving fronds radiating from a
                // lush basal rosette core with pairs of serrated pinna blades along each rachis.
                const float base_angles[3] = {
                    (variant_row == 1) ? -34.0f : (variant_row == 2 ? -42.0f : -28.0f),
                    (variant_row == 1) ?   4.0f : (variant_row == 2 ?  -6.0f :  10.0f),
                    (variant_row == 1) ?  38.0f : (variant_row == 2 ?  34.0f :  44.0f),
                };
                const vec2 root_anchor{ 128.0f + (variant_row - 2) * 10.0f, 206.0f };
                for (int f = 0; f < 3; ++f) {
                    const float ang0 = base_angles[f];
                    const float curve = (f == 0) ? -14.0f : (f == 2 ? +14.0f : (variant_row == 2 ? -8.0f : +6.0f));
                    const float len = (f == 1) ? 148.0f : 126.0f;
                    vec2 prev_pt = root_anchor;
                    for (int step = 1; step <= 4; ++step) {
                        const float t = static_cast<float>(step) / 4.0f;
                        const float a_deg = ang0 + curve * t;
                        const float a_rad = a_deg * k_deg;
                        const vec2 pt{
                            root_anchor.x - std::sin(a_rad) * (len * t),
                            root_anchor.y - std::cos(a_rad) * (len * t),
                        };
                        petioles.emplace_back(prev_pt, pt, f);
                        const float r_blade = (42.0f - 10.0f * t) + rand_sym() * 3.0f;
                        const float warm = 0.25f + 0.60f * t;
                        // Paired pinnae fanning left & right along the curved rachis.
                        if (step < 4) {
                            add_leaf_at(f, pt, vec2{pt.x - std::cos(a_rad) * 20.0f, pt.y + std::sin(a_rad) * 20.0f},
                                        a_deg - 48.0f, r_blade * 0.85f, warm, 22.0f);
                            add_leaf_at(f, pt, vec2{pt.x + std::cos(a_rad) * 20.0f, pt.y - std::sin(a_rad) * 20.0f},
                                        a_deg + 48.0f, r_blade * 0.85f, warm, 22.0f);
                        } else {
                            // Terminal arching frond apex.
                            add_leaf_at(f, pt, pt, a_deg, r_blade * 0.95f, 0.85f, 18.0f);
                        }
                        prev_pt = pt;
                    }
                }
            } else if (sp == LeafShape::HydroBroadleaf) {
                // Lush edible leafy-green rosette (basil/chard/butterhead clusters) with
                // overlapping cupped ovate leaves fanning out of succulent central petioles.
                const vec2 core{ 128.0f + (variant_row - 2) * 8.0f, 134.0f + (variant_row == 3 ? 8.0f : 0.0f) };
                const int outer_n = (variant_row == 3) ? 5 : 6;
                for (int k = 0; k < outer_n; ++k) {
                    const float deg = -165.0f + (330.0f * static_cast<float>(k)) / static_cast<float>(outer_n)
                                    + static_cast<float>(variant_row) * 19.0f + rand_sym() * 10.0f;
                    const float rad = deg * k_deg;
                    const float dist = 42.0f + rand_sym() * 6.0f;
                    const vec2 pt{ core.x - std::sin(rad) * dist, core.y - std::cos(rad) * dist };
                    add_leaf_at(k % 3, core, pt, deg, 44.0f + rand_sym() * 5.0f, 0.25f + 0.30f * rng.next_float_01(), 26.0f);
                }
                // Inner young sunlit heart leaves.
                for (int k = 0; k < 3; ++k) {
                    const float deg = -110.0f + 110.0f * static_cast<float>(k) + static_cast<float>(variant_row) * 25.0f;
                    const float rad = deg * k_deg;
                    const vec2 pt{ core.x - std::sin(rad) * 18.0f, core.y - std::cos(rad) * 18.0f };
                    add_leaf_at(3, core, pt, deg, 34.0f + rand_sym() * 4.0f, 0.78f, 16.0f);
                }
            } else if (sp == LeafShape::IvyBroadleaf) {
                // Climbing English ivy shoots: sinuous vine stem running bottom -> top with
                // alternating 5-lobed cordate ivy leaves facing outward into the light.
                const float x_shift = (variant_row == 1) ? -14.0f : (variant_row == 2 ? +12.0f : 0.0f);
                const vec2 nodes[5] = {
                    { 128.0f + x_shift,        204.0f },
                    { 112.0f - x_shift * 0.5f, 164.0f },
                    { 142.0f + x_shift * 0.4f, 126.0f },
                    { 116.0f - x_shift * 0.4f,  90.0f },
                    { 132.0f + x_shift * 0.3f,  58.0f },
                };
                for (int k = 0; k < 4; ++k) petioles.emplace_back(nodes[k], nodes[k + 1], k % 3);
                const float side_deg[5] = { -118.0f, +72.0f, -68.0f, +58.0f, -8.0f };
                const float side_rad[5] = { 44.0f, 48.0f, 46.0f, 42.0f, 36.0f };
                for (int k = 0; k < 5; ++k) {
                    const float deg = side_deg[k] + rand_sym() * 14.0f;
                    const float r   = side_rad[k] + rand_sym() * 4.0f;
                    const float rad = deg * k_deg;
                    const vec2 pt{ nodes[k].x - std::sin(rad) * (0.55f * r), nodes[k].y - std::cos(rad) * (0.55f * r) };
                    add_leaf_at(k % 3, nodes[k], pt, deg, r, 0.18f + 0.15f * static_cast<float>(k), 22.0f);
                    // Paired smaller companion leaf on opposite side of mid-nodes.
                    if (k >= 1 && k <= 3) {
                        const float opp = -side_deg[k] + rand_sym() * 16.0f;
                        const float orad = opp * k_deg;
                        const float rr = r * 0.78f;
                        const vec2 opt{ nodes[k].x - std::sin(orad) * (0.52f * rr), nodes[k].y - std::cos(orad) * (0.52f * rr) };
                        add_leaf_at((k + 1) % 3, nodes[k], opt, opp, rr, 0.25f + 0.14f * static_cast<float>(k), 24.0f);
                    }
                }
            } else {
                // HangingVineLeaf: cascading heart-shaped philodendron/vine trail draping
                // downward along two slender curving runners with drip-tips pointing down.
                const float spread = (variant_row == 3) ? 26.0f : 20.0f;
                for (int strand = 0; strand < 2; ++strand) {
                    const float sx = (strand == 0 ? -spread : +spread) + (variant_row - 2) * 6.0f;
                    const vec2 pts[4] = {
                        { 128.0f + sx * 0.5f,  52.0f },
                        { 128.0f + sx * 1.1f,  98.0f },
                        { 128.0f + sx * 0.8f, 148.0f },
                        { 128.0f + sx * 1.2f, 196.0f },
                    };
                    for (int k = 0; k < 3; ++k) petioles.emplace_back(pts[k], pts[k + 1], strand * 2 + (k & 1));
                    for (int k = 0; k < 4; ++k) {
                        const float base_down = 180.0f + (strand == 0 ? -28.0f : +28.0f) + (k % 2 == 0 ? -22.0f : +22.0f);
                        const float deg = base_down + rand_sym() * 16.0f;
                        const float r   = (42.0f - 3.0f * static_cast<float>(k)) + rand_sym() * 4.0f;
                        const float rad = deg * k_deg;
                        const vec2 pt{ pts[k].x - std::sin(rad) * (0.48f * r), pts[k].y - std::cos(rad) * (0.48f * r) };
                        add_leaf_at(strand * 2 + (k & 1), pts[k], pt, deg, r, 0.22f + 0.18f * static_cast<float>(k), 24.0f);
                    }
                }
            }

            for (const auto& [pa, pb, sc_id] : petioles) {
                if (herbaceous) {
                    stamp_herbaceous_petiole(c, owner, pa, pb, 2.5f, sc_id);
                } else {
                    stamp_petiole_stub(c, owner, pa, pb, 2.3f, sc_id);
                }
            }
            for (const auto& lf : leaves) {
                stamp_sprig_leaf(c, owner, sp, mesh, lf);
            }

            dilate_cell_channels(c, 6, K_LEAF_CELL_PAD_PX);
            return c;
        }

        // Bake all 16 cells of the 2nd 4x4 Botanical Sprig Atlas (seed-independent).
        std::array<CellChannels, 16> bake_botanical_atlas_cells(const std::array<int, 2>& cluster_cell_grid) {
            std::array<CellChannels, 16> cells;
            auto at = [&](int row, int col) -> CellChannels& {
                return cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)];
            };

            for (LeafShape sp : k_botanical_species_in_atlas) {
                const int col = leaf_atlas_cell_col(sp);
                at(0, col) = bake_single_leaf_cell(sp);
                for (int row = K_LEAF_SPRIG_ROW_MIN; row <= K_LEAF_SPRIG_ROW_MAX; ++row) {
                    at(row, col) = bake_botanical_sprig_cell(sp, row, cluster_cell_grid);
                }
            }
            return cells;
        }

        // Bake all 16 atlas cells once (4x4 grid indexed row * 4 + col).
        std::array<CellChannels, 16> bake_all_atlas_cells(const std::array<int, 2>& cluster_cell_grid) {
            std::array<CellChannels, 16> cells;
            auto at = [&](int row, int col) -> CellChannels& {
                return cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)];
            };

            // Row 0: single-leaf cells for all 4 species.
            for (LeafShape sp : k_species_in_atlas) {
                at(leaf_atlas_cell_row(sp), leaf_atlas_cell_col(sp)) = bake_single_leaf_cell(sp);
            }

            // Rows 1..3 x Cols 0, 2, 3: 3 botanical sprig variants per broadleaf species.
            for (LeafShape sp : {LeafShape::OakLobed, LeafShape::BirchSerrated, LeafShape::MapleStar}) {
                const int col = leaf_cluster_cell_col(sp);
                for (int row = K_LEAF_SPRIG_ROW_MIN; row <= K_LEAF_SPRIG_ROW_MAX; ++row) {
                    at(row, col) = bake_broadleaf_sprig_cell(sp, row, cluster_cell_grid);
                }
            }

            // Rows 1..3 x Col 1: Pine fascicle shoot + two pine whorl tufts.
            {
                const int col = leaf_atlas_cell_col(LeafShape::PineNeedle);
                at(1, col) = bake_pine_fascicle_strip_cell();
                at(2, col) = bake_pine_whorl_cell(2, cluster_cell_grid);
                at(3, col) = bake_pine_whorl_cell(3, cluster_cell_grid);
            }
            return cells;
        }

        // Encode one 1024x1024 atlas PNG from pre-baked cells using lossless compact channels:
        // Albedo -> RGBA8, Normal/Roughness -> RGB8 (opaque A=255), Translucency -> Gray8 (.r = trans).
        std::vector<uint8_t> encode_atlas_channel_from_cells(
            const std::array<CellChannels, 16>& cells, AtlasChannelKind kind) {
            constexpr size_t total_px = static_cast<size_t>(K_LEAF_ATLAS_PX) * K_LEAF_ATLAS_PX;

            if (kind == AtlasChannelKind::Albedo) {
                std::vector<uint8_t> rgba(total_px * 4, 0);
                for (int row = 0; row < K_LEAF_ATLAS_DIM; ++row) {
                    for (int col = 0; col < K_LEAF_ATLAS_DIM; ++col) {
                        blit_cell_to_atlas(rgba.data(), row, col,
                                           cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)],
                                           AtlasChannelKind::Albedo);
                    }
                }
                return encode_png_rgba8(K_LEAF_ATLAS_PX, K_LEAF_ATLAS_PX,
                                        K_LEAF_ATLAS_PX * 4, rgba.data());
            }

            if (kind == AtlasChannelKind::Translucency) {
                std::vector<uint8_t> gray(total_px, 0);
                for (int row = 0; row < K_LEAF_ATLAS_DIM; ++row) {
                    for (int col = 0; col < K_LEAF_ATLAS_DIM; ++col) {
                        const CellChannels& c = cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)];
                        const int x0 = col * K_LEAF_CELL_PX;
                        const int y0 = row * K_LEAF_CELL_PX;
                        for (int y = 0; y < K_LEAF_CELL_PX; ++y) {
                            for (int x = 0; x < K_LEAF_CELL_PX; ++x) {
                                const size_t ci = static_cast<size_t>(y) * K_LEAF_CELL_PX + x;
                                gray[static_cast<size_t>(y0 + y) * K_LEAF_ATLAS_PX + (x0 + x)] = c.trans[ci];
                            }
                        }
                    }
                }
                return encode_png_gray8(K_LEAF_ATLAS_PX, K_LEAF_ATLAS_PX,
                                        K_LEAF_ATLAS_PX, gray.data());
            }

            // Normal or Roughness: lossless opaque RGB8 PNG (decodes to bit-exact RGBA8 with A=255).
            std::vector<uint8_t> rgb(total_px * 3, 0);
            for (int row = 0; row < K_LEAF_ATLAS_DIM; ++row) {
                for (int col = 0; col < K_LEAF_ATLAS_DIM; ++col) {
                    const CellChannels& c = cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)];
                    const int x0 = col * K_LEAF_CELL_PX;
                    const int y0 = row * K_LEAF_CELL_PX;
                    for (int y = 0; y < K_LEAF_CELL_PX; ++y) {
                        for (int x = 0; x < K_LEAF_CELL_PX; ++x) {
                            const size_t ci  = static_cast<size_t>(y) * K_LEAF_CELL_PX + x;
                            const size_t idx = (static_cast<size_t>(y0 + y) * K_LEAF_ATLAS_PX + (x0 + x)) * 3;
                            if (kind == AtlasChannelKind::Normal) {
                                rgb[idx + 0] = c.norm_x[ci];
                                rgb[idx + 1] = c.norm_y[ci];
                                rgb[idx + 2] = c.norm_z[ci];
                            } else {
                                rgb[idx + 0] = 255;
                                rgb[idx + 1] = c.rough[ci];
                                rgb[idx + 2] = 0;
                            }
                        }
                    }
                }
            }
            return encode_png_rgb8(K_LEAF_ATLAS_PX, K_LEAF_ATLAS_PX,
                                   K_LEAF_ATLAS_PX * 3, rgb.data());
        }

        std::vector<uint8_t> encode_atlas_channel(AtlasChannelKind kind,
                                                  const std::array<int, 2>& cluster_cell_grid) {
            const auto cells = bake_all_atlas_cells(cluster_cell_grid);
            return encode_atlas_channel_from_cells(cells, kind);
        }

    }  // namespace

    LeafAtlasPngBundle encode_leaf_bundle_pngs(uint64_t /*seed*/,
                                               const std::array<int, 2>& cluster_cell_grid,
                                               LeafShape species,
                                               float translucency_scale) {
        auto cells = is_botanical_shape(species)
            ? bake_botanical_atlas_cells(cluster_cell_grid)
            : bake_all_atlas_cells(cluster_cell_grid);
        // Apply per-scenario translucency scale override only when it deviates from
        // the species' canonical CLM5 Table 2.3.1 scale baked into the shared atlas.
        const float canonical = canonical_translucency_scale(species);
        if (translucency_scale > 0.0f && std::abs(translucency_scale - canonical) > 1e-4f) {
            const float factor = translucency_scale / canonical;
            const int col = leaf_atlas_cell_col(species);
            for (int row = 0; row < K_LEAF_ATLAS_DIM; ++row) {
                CellChannels& c = cells[static_cast<size_t>(row * K_LEAF_ATLAS_DIM + col)];
                for (size_t ci = 0; ci < CellChannels::N; ++ci) {
                    if (c.trans[ci] == 0u) continue;
                    const float scaled = clampf((static_cast<float>(c.trans[ci]) / 255.0f) * factor, 0.065f, 0.96f);
                    c.trans[ci] = u8_from_01(scaled);
                }
            }
        }
        LeafAtlasPngBundle out;
        out.albedo_png       = encode_atlas_channel_from_cells(cells, AtlasChannelKind::Albedo);
        out.normal_png       = encode_atlas_channel_from_cells(cells, AtlasChannelKind::Normal);
        out.translucency_png = encode_atlas_channel_from_cells(cells, AtlasChannelKind::Translucency);
        out.roughness_png    = encode_atlas_channel_from_cells(cells, AtlasChannelKind::Roughness);
        return out;
    }

    std::vector<uint8_t> encode_leaf_atlas_png(uint64_t /*seed*/, const std::array<int, 2>& cluster_cell_grid) {
        return encode_atlas_channel(AtlasChannelKind::Albedo, cluster_cell_grid);
    }

    std::vector<uint8_t> encode_leaf_normal_png(uint64_t /*seed*/, const std::array<int, 2>& cluster_cell_grid) {
        return encode_atlas_channel(AtlasChannelKind::Normal, cluster_cell_grid);
    }

    std::vector<uint8_t> encode_leaf_translucency_png(uint64_t /*seed*/, const std::array<int, 2>& cluster_cell_grid) {
        return encode_atlas_channel(AtlasChannelKind::Translucency, cluster_cell_grid);
    }

    std::vector<uint8_t> encode_leaf_roughness_png(uint64_t /*seed*/, const std::array<int, 2>& cluster_cell_grid) {
        return encode_atlas_channel(AtlasChannelKind::Roughness, cluster_cell_grid);
    }

}  // namespace treegen
