// Phase 4B — Deterministic /fp:precise CPU 8x8 upper-hemisphere octahedral crown baker.
// See octa_baker.hpp and docs/gfx-dense-forests-design-20261130.md §5.
#include "octa_baker.hpp"

#include "crown_probe.hpp"
#include "octa_math.hpp"
#include "png_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace treegen {

namespace {

// Exact IEC 61966-2-1 sRGB <-> linear conversion (deterministic under /fp:precise).
float srgb_u8_to_linear_exact(uint8_t u) noexcept {
    const double s = static_cast<double>(u) / 255.0;
    const double l = (s <= 0.04045) ? (s / 12.92) : std::pow((s + 0.055) / 1.055, 2.4);
    return static_cast<float>(l);
}

const std::array<float, 256>& srgb_to_lin_lut() noexcept {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = srgb_u8_to_linear_exact(static_cast<uint8_t>(i));
        return t;
    }();
    return lut;
}

inline uint8_t linear_to_srgb_u8(float x) noexcept {
    const double c = std::clamp(static_cast<double>(x), 0.0, 1.0);
    const double s = (c <= 0.0031308) ? (c * 12.92) : (1.055 * std::pow(c, 1.0 / 2.4) - 0.055);
    const int q = static_cast<int>(std::floor(std::clamp(s, 0.0, 1.0) * 255.0 + 0.5));
    return static_cast<uint8_t>(std::clamp(q, 0, 255));
}

inline uint8_t unorm_u8(float x) noexcept {
    const int q = static_cast<int>(std::floor(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f));
    return static_cast<uint8_t>(std::clamp(q, 0, 255));
}

inline std::array<float, 4> sample_bilinear_rgba(
    const OctaTextureView& tex, float u, float v, bool wrap_repeat) noexcept
{
    if (!tex.valid()) return { 1.0f, 1.0f, 1.0f, 1.0f };
    if (wrap_repeat) {
        u = u - std::floor(u);
        v = v - std::floor(v);
    } else {
        u = std::clamp(u, 0.0f, 1.0f);
        v = std::clamp(v, 0.0f, 1.0f);
    }
    const float fx = u * static_cast<float>(tex.width)  - 0.5f;
    const float fy = v * static_cast<float>(tex.height) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    auto wrap_idx = [wrap_repeat](int i, int dim) noexcept -> int {
        if (wrap_repeat) {
            int r = i % dim;
            return (r < 0) ? (r + dim) : r;
        }
        return std::clamp(i, 0, dim - 1);
    };
    const int ix0 = wrap_idx(x0,     tex.width);
    const int ix1 = wrap_idx(x0 + 1, tex.width);
    const int iy0 = wrap_idx(y0,     tex.height);
    const int iy1 = wrap_idx(y0 + 1, tex.height);

    const uint8_t* p00 = tex.rgba + (static_cast<size_t>(iy0) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix0)) * 4u;
    const uint8_t* p10 = tex.rgba + (static_cast<size_t>(iy0) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix1)) * 4u;
    const uint8_t* p01 = tex.rgba + (static_cast<size_t>(iy1) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix0)) * 4u;
    const uint8_t* p11 = tex.rgba + (static_cast<size_t>(iy1) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix1)) * 4u;

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    constexpr float inv255 = 1.0f / 255.0f;
    return {
        (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) * inv255,
        (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) * inv255,
        (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) * inv255,
        (p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11) * inv255
    };
}

// sRGB albedo bilinear fetch in linear light (avoids gamma-darkened filtering).
inline std::array<float, 4> sample_bilinear_srgb_linear(
    const OctaTextureView& tex, float u, float v, bool wrap_repeat) noexcept
{
    if (!tex.valid()) return { 0.35f, 0.35f, 0.35f, 1.0f };
    const auto& lut = srgb_to_lin_lut();
    if (wrap_repeat) {
        u = u - std::floor(u);
        v = v - std::floor(v);
    } else {
        u = std::clamp(u, 0.0f, 1.0f);
        v = std::clamp(v, 0.0f, 1.0f);
    }
    const float fx = u * static_cast<float>(tex.width)  - 0.5f;
    const float fy = v * static_cast<float>(tex.height) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    auto wrap_idx = [wrap_repeat](int i, int dim) noexcept -> int {
        if (wrap_repeat) {
            int r = i % dim;
            return (r < 0) ? (r + dim) : r;
        }
        return std::clamp(i, 0, dim - 1);
    };
    const int ix0 = wrap_idx(x0,     tex.width);
    const int ix1 = wrap_idx(x0 + 1, tex.width);
    const int iy0 = wrap_idx(y0,     tex.height);
    const int iy1 = wrap_idx(y0 + 1, tex.height);

    const uint8_t* p00 = tex.rgba + (static_cast<size_t>(iy0) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix0)) * 4u;
    const uint8_t* p10 = tex.rgba + (static_cast<size_t>(iy0) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix1)) * 4u;
    const uint8_t* p01 = tex.rgba + (static_cast<size_t>(iy1) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix0)) * 4u;
    const uint8_t* p11 = tex.rgba + (static_cast<size_t>(iy1) * static_cast<size_t>(tex.width) + static_cast<size_t>(ix1)) * 4u;

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    constexpr float inv255 = 1.0f / 255.0f;

    const float a00 = p00[3] * inv255;
    const float a10 = p10[3] * inv255;
    const float a01 = p01[3] * inv255;
    const float a11 = p11[3] * inv255;
    const float alpha = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;

    // Alpha-weighted linear RGB blend avoids darkening leaf cutouts with transparent border zeros.
    const float aw00 = w00 * (wrap_repeat ? 1.0f : a00);
    const float aw10 = w10 * (wrap_repeat ? 1.0f : a10);
    const float aw01 = w01 * (wrap_repeat ? 1.0f : a01);
    const float aw11 = w11 * (wrap_repeat ? 1.0f : a11);
    const float wsum = aw00 + aw10 + aw01 + aw11;
    const float inv_w = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;

    return {
        (lut[p00[0]] * aw00 + lut[p10[0]] * aw10 + lut[p01[0]] * aw01 + lut[p11[0]] * aw11) * inv_w,
        (lut[p00[1]] * aw00 + lut[p10[1]] * aw10 + lut[p01[1]] * aw01 + lut[p11[1]] * aw11) * inv_w,
        (lut[p00[2]] * aw00 + lut[p10[2]] * aw10 + lut[p01[2]] * aw01 + lut[p11[2]] * aw11) * inv_w,
        alpha
    };
}

// 4-ray hemispherical Beer-Lambert crown interior AO against CrownVolume F2_tensor.
float eval_vertex_crown_ao(const crown::PackedCrownVolume* vol, vec3 p, bool is_leaf) noexcept {
    if (!vol || vol->empty()) return is_leaf ? 1.0f : 0.72f;
    static const std::array<vec3, 4> k_dirs = {{
        vec3{  0.0f,        0.0f,        1.0f },
        normalized(vec3{  1.0f,        0.0f,        1.0f }),
        normalized(vec3{ -0.5f,  0.8660254f,        1.0f }),
        normalized(vec3{ -0.5f, -0.8660254f,        1.0f }),
    }};
    static constexpr float k_weights[4] = { 0.40f, 0.20f, 0.20f, 0.20f };
    float trans_sum = 0.0f;
    for (int r = 0; r < 4; ++r) {
        trans_sum += k_weights[r] * vol->transmittance_trilinear(
            p, k_dirs[static_cast<size_t>(r)], /*max_steps=*/24, /*exclude_receiver_cell=*/true);
    }
    const float ao_min = is_leaf ? 0.30f : 0.25f;
    return std::clamp(trans_sum, ao_min, 1.0f);
}

struct ProjectedVert {
    float sx = 0.0f;
    float sy = 0.0f;
    float depth = 0.5f;
};

struct SSAAFrame {
    int dim = 0;
    std::vector<float>   zbuf;
    std::vector<float>   r, g, b;
    std::vector<float>   nx, ny, nz;
    std::vector<float>   trans;
    std::vector<float>   rough;
    std::vector<float>   ao;
    std::vector<uint8_t> covered;

    explicit SSAAFrame(int d)
        : dim(d)
        , zbuf(static_cast<size_t>(d) * static_cast<size_t>(d), 2.0f)
        , r(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , g(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , b(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , nx(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , ny(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , nz(static_cast<size_t>(d) * static_cast<size_t>(d), 1.0f)
        , trans(static_cast<size_t>(d) * static_cast<size_t>(d), 0.0f)
        , rough(static_cast<size_t>(d) * static_cast<size_t>(d), 0.85f)
        , ao(static_cast<size_t>(d) * static_cast<size_t>(d), 1.0f)
        , covered(static_cast<size_t>(d) * static_cast<size_t>(d), 0u)
    {}
};

void rasterize_primitive(
    SSAAFrame&                     fb,
    const std::vector<ProjectedVert>& proj,
    const std::vector<float>&      normals,
    const std::vector<float>&      uvs,
    const std::vector<float>&      tangents,
    const std::vector<uint32_t>&   indices,
    const std::vector<float>&      vert_ao,
    const octa::ViewBasis&         basis,
    bool                           is_leaf,
    const OctaTextureView&         albedo_tex,
    const OctaTextureView&         normal_tex,
    const OctaTextureView&         ao_or_trans_tex,
    const OctaTextureView&         mr_tex)
{
    const bool has_uvs = (uvs.size() == proj.size() * 2u);
    const bool has_tan = (tangents.size() == proj.size() * 4u);
    const bool wrap    = !is_leaf;
    const int  dim     = fb.dim;

    for (size_t ti = 0; ti + 2u < indices.size(); ti += 3u) {
        uint32_t i0 = indices[ti + 0u];
        uint32_t i1 = indices[ti + 1u];
        uint32_t i2 = indices[ti + 2u];
        if (i0 >= proj.size() || i1 >= proj.size() || i2 >= proj.size()) continue;

        float x0 = proj[i0].sx, y0 = proj[i0].sy;
        float x1 = proj[i1].sx, y1 = proj[i1].sy;
        float x2 = proj[i2].sx, y2 = proj[i2].sy;

        float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (std::abs(area) < 1e-8f) continue;
        // Double-sided rasterization: flip triangle ordering when area < 0.
        if (area < 0.0f) {
            std::swap(i1, i2);
            std::swap(x1, x2);
            std::swap(y1, y2);
            area = -area;
        }
        const float inv_area = 1.0f / area;

        const int min_x = std::max(0, static_cast<int>(std::floor(std::min({ x0, x1, x2 }))));
        const int max_x = std::min(dim - 1, static_cast<int>(std::floor(std::max({ x0, x1, x2 }))));
        const int min_y = std::max(0, static_cast<int>(std::floor(std::min({ y0, y1, y2 }))));
        const int max_y = std::min(dim - 1, static_cast<int>(std::floor(std::max({ y0, y1, y2 }))));
        if (min_x > max_x || min_y > max_y) continue;

        const float d0 = proj[i0].depth, d1 = proj[i1].depth, d2 = proj[i2].depth;
        const float ao0 = vert_ao[i0], ao1 = vert_ao[i1], ao2 = vert_ao[i2];

        const vec3 n0{ normals[i0 * 3u + 0u], normals[i0 * 3u + 1u], normals[i0 * 3u + 2u] };
        const vec3 n1{ normals[i1 * 3u + 0u], normals[i1 * 3u + 1u], normals[i1 * 3u + 2u] };
        const vec3 n2{ normals[i2 * 3u + 0u], normals[i2 * 3u + 1u], normals[i2 * 3u + 2u] };

        const float u0 = has_uvs ? uvs[i0 * 2u + 0u] : 0.0f;
        const float v0 = has_uvs ? uvs[i0 * 2u + 1u] : 0.0f;
        const float u1 = has_uvs ? uvs[i1 * 2u + 0u] : 0.0f;
        const float v1 = has_uvs ? uvs[i1 * 2u + 1u] : 0.0f;
        const float u2 = has_uvs ? uvs[i2 * 2u + 0u] : 0.0f;
        const float v2 = has_uvs ? uvs[i2 * 2u + 1u] : 0.0f;

        vec3 t0{ 1, 0, 0 }, t1{ 1, 0, 0 }, t2{ 1, 0, 0 };
        float tw = 1.0f;
        if (has_tan) {
            t0 = { tangents[i0 * 4u + 0u], tangents[i0 * 4u + 1u], tangents[i0 * 4u + 2u] };
            t1 = { tangents[i1 * 4u + 0u], tangents[i1 * 4u + 1u], tangents[i1 * 4u + 2u] };
            t2 = { tangents[i2 * 4u + 0u], tangents[i2 * 4u + 1u], tangents[i2 * 4u + 2u] };
            tw = tangents[i0 * 4u + 3u] >= 0.0f ? 1.0f : -1.0f;
        }

        for (int py = min_y; py <= max_y; ++py) {
            const float cy = static_cast<float>(py) + 0.5f;
            for (int px = min_x; px <= max_x; ++px) {
                const float cx = static_cast<float>(px) + 0.5f;
                const float e0 = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1);
                const float e1 = (x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2);
                const float e2 = (x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0);
                if (e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) continue;

                const float w0 = e0 * inv_area;
                const float w1 = e1 * inv_area;
                const float w2 = e2 * inv_area;

                const float depth = w0 * d0 + w1 * d1 + w2 * d2;
                const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(dim) + static_cast<size_t>(px);
                if (depth >= fb.zbuf[pidx]) continue;

                const float u = w0 * u0 + w1 * u1 + w2 * u2;
                const float v = w0 * v0 + w1 * v1 + w2 * v2;

                const auto alb = sample_bilinear_srgb_linear(albedo_tex, u, v, wrap);
                if (is_leaf && alb[3] < 0.5f) continue;  // MASK alpha_cutoff = 0.5

                vec3 N_geom = normalized(n0 * w0 + n1 * w1 + n2 * w2);
                vec3 N_obj = N_geom;
                if (normal_tex.valid()) {
                    const auto nm_s = sample_bilinear_rgba(normal_tex, u, v, wrap);
                    vec3 nm{ nm_s[0] * 2.0f - 1.0f, nm_s[1] * 2.0f - 1.0f, nm_s[2] * 2.0f - 1.0f };
                    const float nml = length(nm);
                    if (nml > 1e-5f) nm = nm * (1.0f / nml);
                    else nm = { 0.0f, 0.0f, 1.0f };

                    vec3 T_raw = t0 * w0 + t1 * w1 + t2 * w2;
                    vec3 T = T_raw - N_geom * dot(T_raw, N_geom);
                    const float tl = length(T);
                    if (tl > 1e-5f) {
                        T = T * (1.0f / tl);
                    } else {
                        const vec3 ref = (std::abs(N_geom.z) < 0.9f) ? vec3{ 0, 0, 1 } : vec3{ 1, 0, 0 };
                        T = normalized(cross(ref, N_geom));
                    }
                    vec3 B = cross(N_geom, T) * tw;
                    // Match tree_surface.glsl:182 — flip back-facing bark ONLY; keep crown-blended leaf normals view-independent.
                    if (!is_leaf && dot(N_geom, basis.N) < 0.0f) {
                        N_geom = N_geom * -1.0f;
                        B = B * -1.0f;
                    }
                    N_obj = normalized(T * nm.x + B * nm.y + N_geom * nm.z);
                } else if (!is_leaf && dot(N_geom, basis.N) < 0.0f) {
                    N_obj = N_geom * -1.0f;
                }

                float rough = 0.85f;
                if (mr_tex.valid()) {
                    const auto mr = sample_bilinear_rgba(mr_tex, u, v, wrap);
                    rough = mr[1];  // glTF metallicRoughness green channel
                }
                if (is_leaf) rough = std::max(rough, 0.60f);

                float trans = 0.0f;
                float ao_val = w0 * ao0 + w1 * ao1 + w2 * ao2;
                if (is_leaf) {
                    trans = ao_or_trans_tex.valid()
                        ? std::max(sample_bilinear_rgba(ao_or_trans_tex, u, v, false)[0], 0.05f)
                        : 0.70f;
                } else {
                    const float bark_ao = ao_or_trans_tex.valid()
                        ? std::max(sample_bilinear_rgba(ao_or_trans_tex, u, v, true)[0], 0.28f)
                        : 0.65f;
                    ao_val = std::clamp(ao_val * bark_ao, 0.20f, 1.0f);
                }

                fb.zbuf[pidx]    = depth;
                fb.r[pidx]       = alb[0];
                fb.g[pidx]       = alb[1];
                fb.b[pidx]       = alb[2];
                fb.nx[pidx]      = N_obj.x;
                fb.ny[pidx]      = N_obj.y;
                fb.nz[pidx]      = N_obj.z;
                fb.trans[pidx]   = trans;
                fb.rough[pidx]   = rough;
                fb.ao[pidx]      = ao_val;
                fb.covered[pidx] = 1u;
            }
        }
    }
}

struct TilePixel {
    float   lin_r = 0.0f, lin_g = 0.0f, lin_b = 0.0f;
    float   nx = 0.0f, ny = 0.0f, nz = 1.0f;
    float   trans = 0.0f;
    float   rough = 0.85f;
    float   depth = 0.5f;
    float   ao    = 1.0f;
    uint8_t alpha = 0u;
    uint8_t valid = 0u;  // 1 if covered or dilated
};

}  // namespace

OctaBakeOutput bake_octa_crown(const OctaBakeInput& in) {
    OctaBakeOutput out{};
    out.grid_n  = in.grid_n;
    out.tile_px = in.tile_px;
    if (!in.l0 || in.grid_n < 2 || in.tile_px < 16) return out;

    const LodOutput& l0 = *in.l0;

    // 1. Tight bounding sphere over all L0 bark + leaf vertices + 3-px padded capture radius.
    vec3 mn{  1e30f,  1e30f,  1e30f };
    vec3 mx{ -1e30f, -1e30f, -1e30f };
    auto expand_aabb = [&](const std::vector<float>& pos) {
        for (size_t i = 0; i + 2u < pos.size(); i += 3u) {
            mn.x = std::min(mn.x, pos[i + 0u]); mx.x = std::max(mx.x, pos[i + 0u]);
            mn.y = std::min(mn.y, pos[i + 1u]); mx.y = std::max(mx.y, pos[i + 1u]);
            mn.z = std::min(mn.z, pos[i + 2u]); mx.z = std::max(mx.z, pos[i + 2u]);
        }
    };
    expand_aabb(l0.mesh.positions);
    if (l0.has_leaves) expand_aabb(l0.leaf_positions);

    const vec3 center = (mn + mx) * 0.5f;
    float r2_max = 0.0f;
    auto expand_r = [&](const std::vector<float>& pos) {
        for (size_t i = 0; i + 2u < pos.size(); i += 3u) {
            const vec3 d{ pos[i + 0u] - center.x, pos[i + 1u] - center.y, pos[i + 2u] - center.z };
            r2_max = std::max(r2_max, dot(d, d));
        }
    };
    expand_r(l0.mesh.positions);
    if (l0.has_leaves) expand_r(l0.leaf_positions);

    const float r_bound = std::max(std::sqrt(r2_max), 1e-3f);
    const float half_tile = 0.5f * static_cast<float>(in.tile_px);
    const float r_capture = r_bound * (half_tile / std::max(half_tile - 3.0f, 1.0f));

    out.sphere_center[0] = center.x;
    out.sphere_center[1] = center.y;
    out.sphere_center[2] = center.z;
    out.sphere_radius    = r_bound;
    out.capture_radius   = r_capture;

    // 2. Precompute deterministic view-independent 4-ray CrownVolume Beer-Lambert AO per L0 vertex.
    const size_t bark_vcount = l0.mesh.positions.size() / 3u;
    const size_t leaf_vcount = l0.has_leaves ? (l0.leaf_positions.size() / 3u) : 0u;
    std::vector<float> bark_vert_ao(bark_vcount, 0.72f);
    std::vector<float> leaf_vert_ao(leaf_vcount, 1.0f);

    if (in.crown_volume && !in.crown_volume->empty()) {
        crown::parallel_for(bark_vcount, [&](size_t vi) {
            const vec3 p{ l0.mesh.positions[vi * 3u + 0u],
                          l0.mesh.positions[vi * 3u + 1u],
                          l0.mesh.positions[vi * 3u + 2u] };
            bark_vert_ao[vi] = eval_vertex_crown_ao(in.crown_volume, p, false);
        });
        crown::parallel_for(leaf_vcount, [&](size_t vi) {
            const vec3 p{ l0.leaf_positions[vi * 3u + 0u],
                          l0.leaf_positions[vi * 3u + 1u],
                          l0.leaf_positions[vi * 3u + 2u] };
            leaf_vert_ao[vi] = eval_vertex_crown_ao(in.crown_volume, p, true);
        });
    }

    // 3. Allocate full-atlas pixel buffers (disjoint per tile -> safe parallel writes).
    const int atlas_dim = in.grid_n * in.tile_px;
    const size_t total_px = static_cast<size_t>(atlas_dim) * static_cast<size_t>(atlas_dim);
    std::vector<uint8_t> albedo_rgba(total_px * 4u, 0u);
    std::vector<uint8_t> normal_rgba(total_px * 4u, 0u);
    std::vector<uint8_t> depth_ao_rgb(total_px * 3u, 0u);

    const int num_views = in.grid_n * in.grid_n;
    const int ss_dim = in.tile_px * 2;
    const float inv_2r = 1.0f / (2.0f * r_capture);

    crown::parallel_for(static_cast<size_t>(num_views), [&](size_t view_idx) {
        const int cj = static_cast<int>(view_idx) / in.grid_n;
        const int ci = static_cast<int>(view_idx) % in.grid_n;
        const octa::ViewBasis basis = octa::cell_view_basis(ci, cj, in.grid_n);

        auto project_verts = [&](const std::vector<float>& pos, std::vector<ProjectedVert>& dst) {
            const size_t vc = pos.size() / 3u;
            dst.resize(vc);
            for (size_t i = 0; i < vc; ++i) {
                const vec3 q{ pos[i * 3u + 0u] - center.x,
                              pos[i * 3u + 1u] - center.y,
                              pos[i * 3u + 2u] - center.z };
                const float u = dot(q, basis.T) * inv_2r + 0.5f;
                const float v = dot(q, basis.B) * inv_2r + 0.5f;
                const float d = std::clamp((r_capture - dot(q, basis.N)) * inv_2r, 0.0f, 1.0f);
                dst[i] = { u * static_cast<float>(ss_dim), v * static_cast<float>(ss_dim), d };
            }
        };

        SSAAFrame fb(ss_dim);

        if (bark_vcount > 0 && !l0.indices_u32.empty()) {
            std::vector<ProjectedVert> bark_proj;
            project_verts(l0.mesh.positions, bark_proj);
            rasterize_primitive(fb, bark_proj, l0.mesh.normals, l0.mesh.uvs, l0.bark_tangents,
                                l0.indices_u32, bark_vert_ao, basis, /*is_leaf=*/false,
                                in.bark_diffuse, in.bark_normal, in.bark_ao, in.bark_mr);
        }
        if (leaf_vcount > 0 && !l0.leaf_indices_u32.empty()) {
            std::vector<ProjectedVert> leaf_proj;
            project_verts(l0.leaf_positions, leaf_proj);
            rasterize_primitive(fb, leaf_proj, l0.leaf_normals, l0.leaf_uvs, l0.leaf_tangents,
                                l0.leaf_indices_u32, leaf_vert_ao, basis, /*is_leaf=*/true,
                                in.leaf_albedo, in.leaf_normal, in.leaf_translucency, in.leaf_mr);
        }

        // 2x2 SSAA downsample -> straight RGB + coverage alpha.
        const int tp = in.tile_px;
        std::vector<TilePixel> tile(static_cast<size_t>(tp) * static_cast<size_t>(tp));
        for (int py = 0; py < tp; ++py) {
            for (int px = 0; px < tp; ++px) {
                int cnt = 0;
                float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                float snx = 0.0f, sny = 0.0f, snz = 0.0f;
                float str = 0.0f, srg = 0.0f, sdp = 0.0f, sao = 0.0f;
                for (int sy = 0; sy < 2; ++sy) {
                    for (int sx = 0; sx < 2; ++sx) {
                        const size_t si = static_cast<size_t>(py * 2 + sy) * static_cast<size_t>(ss_dim)
                                        + static_cast<size_t>(px * 2 + sx);
                        if (!fb.covered[si]) continue;
                        ++cnt;
                        sr  += fb.r[si];
                        sg  += fb.g[si];
                        sb  += fb.b[si];
                        snx += fb.nx[si];
                        sny += fb.ny[si];
                        snz += fb.nz[si];
                        str += fb.trans[si];
                        srg += fb.rough[si];
                        sdp += fb.zbuf[si];
                        sao += fb.ao[si];
                    }
                }
                TilePixel& dst = tile[static_cast<size_t>(py) * static_cast<size_t>(tp) + static_cast<size_t>(px)];
                if (cnt > 0) {
                    const float inv_c = 1.0f / static_cast<float>(cnt);
                    const vec3 navg = normalized(vec3{ snx, sny, snz });
                    dst.lin_r = sr * inv_c;
                    dst.lin_g = sg * inv_c;
                    dst.lin_b = sb * inv_c;
                    dst.nx    = navg.x;
                    dst.ny    = navg.y;
                    dst.nz    = navg.z;
                    dst.trans = str * inv_c;
                    dst.rough = srg * inv_c;
                    dst.depth = sdp * inv_c;
                    dst.ao    = sao * inv_c;
                    dst.alpha = unorm_u8(static_cast<float>(cnt) * 0.25f);
                    dst.valid = 1u;
                } else {
                    dst.alpha = 0u;
                    dst.valid = 0u;
                }
            }
        }

        // Deterministic wave-by-wave straight BFS dilation (12 px >= 8 px, covers full mip-3 footprint
        // strictly within this tile — zero cross-tile bleed and zero dark alpha fringes).
        constexpr int k_dilation_waves = 12;
        std::vector<TilePixel> next_tile = tile;
        for (int wave = 0; wave < k_dilation_waves; ++wave) {
            bool any_filled = false;
            for (int py = 0; py < tp; ++py) {
                for (int px = 0; px < tp; ++px) {
                    const size_t idx = static_cast<size_t>(py) * static_cast<size_t>(tp) + static_cast<size_t>(px);
                    if (tile[idx].valid) continue;
                    int ncnt = 0;
                    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                    float snx = 0.0f, sny = 0.0f, snz = 0.0f;
                    float str = 0.0f, srg = 0.0f, sdp = 0.0f, sao = 0.0f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = py + dy;
                        if (ny < 0 || ny >= tp) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = px + dx;
                            if (nx < 0 || nx >= tp) continue;
                            const TilePixel& nb = tile[static_cast<size_t>(ny) * static_cast<size_t>(tp) + static_cast<size_t>(nx)];
                            if (!nb.valid) continue;
                            ++ncnt;
                            sr  += nb.lin_r;
                            sg  += nb.lin_g;
                            sb  += nb.lin_b;
                            snx += nb.nx;
                            sny += nb.ny;
                            snz += nb.nz;
                            str += nb.trans;
                            srg += nb.rough;
                            sdp += nb.depth;
                            sao += nb.ao;
                        }
                    }
                    if (ncnt > 0) {
                        const float inv_n = 1.0f / static_cast<float>(ncnt);
                        const vec3 navg = normalized(vec3{ snx, sny, snz });
                        TilePixel& dst = next_tile[idx];
                        dst.lin_r = sr * inv_n;
                        dst.lin_g = sg * inv_n;
                        dst.lin_b = sb * inv_n;
                        dst.nx    = navg.x;
                        dst.ny    = navg.y;
                        dst.nz    = navg.z;
                        dst.trans = str * inv_n;
                        dst.rough = srg * inv_n;
                        dst.depth = sdp * inv_n;
                        dst.ao    = sao * inv_n;
                        dst.alpha = 0u;  // coverage stays strictly 0 on uncovered border
                        dst.valid = 1u;
                        any_filled = true;
                    }
                }
            }
            tile = next_tile;
            if (!any_filled) break;
        }

        // Write tile into disjoint slice of the 3 atlases.
        const int base_x = ci * tp;
        const int base_y = cj * tp;
        for (int py = 0; py < tp; ++py) {
            for (int px = 0; px < tp; ++px) {
                const TilePixel& src = tile[static_cast<size_t>(py) * static_cast<size_t>(tp) + static_cast<size_t>(px)];
                const size_t ax = static_cast<size_t>(base_x + px);
                const size_t ay = static_cast<size_t>(base_y + py);
                const size_t aidx = ay * static_cast<size_t>(atlas_dim) + ax;

                albedo_rgba[aidx * 4u + 0u] = linear_to_srgb_u8(src.lin_r);
                albedo_rgba[aidx * 4u + 1u] = linear_to_srgb_u8(src.lin_g);
                albedo_rgba[aidx * 4u + 2u] = linear_to_srgb_u8(src.lin_b);
                albedo_rgba[aidx * 4u + 3u] = src.alpha;

                const octa::vec2f oct_n = octa::oct_encode_normal(vec3{ src.nx, src.ny, src.nz });
                normal_rgba[aidx * 4u + 0u] = unorm_u8(oct_n.x);
                normal_rgba[aidx * 4u + 1u] = unorm_u8(oct_n.y);
                normal_rgba[aidx * 4u + 2u] = unorm_u8(src.trans);
                normal_rgba[aidx * 4u + 3u] = unorm_u8(src.rough);

                depth_ao_rgb[aidx * 3u + 0u] = unorm_u8(src.depth);
                depth_ao_rgb[aidx * 3u + 1u] = unorm_u8(src.ao);
                depth_ao_rgb[aidx * 3u + 2u] = 0u;
            }
        }
    });

    out.albedo_png   = encode_png_rgba8(atlas_dim, atlas_dim, atlas_dim * 4, albedo_rgba.data());
    out.normal_png   = encode_png_rgba8(atlas_dim, atlas_dim, atlas_dim * 4, normal_rgba.data());
    out.depth_ao_png = encode_png_rgb8 (atlas_dim, atlas_dim, atlas_dim * 3, depth_ao_rgb.data());
    return out;
}

}  // namespace treegen
