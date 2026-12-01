// Single-source-of-truth upper-hemisphere octahedral mapping (Z-up, R21 0..90 deg).
// Mirrored verbatim in rynx/build/shaders/octa_crown_common.glsl.
// /fp:precise required for byte-identical bake determinism.
#pragma once

#include "vec3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace treegen::octa {

struct vec2f {
    float x = 0.0f;
    float y = 0.0f;
};

// Unit direction v (tree object space, pointing toward viewer) with v.z >= 0 -> uv in [0, 1]^2.
// Perimeter lies on v.z == 0 (0 deg eye-height horizon); center (0.5, 0.5) is zenith (0, 0, 1).
inline vec2f hemi_oct_encode(vec3 v) noexcept {
    v.z = std::max(v.z, 0.0f);
    const float l1 = std::max(std::abs(v.x) + std::abs(v.y) + v.z, 1e-6f);
    v.x /= l1;
    v.y /= l1;
    const float ox = v.x + v.y;
    const float oy = v.x - v.y;
    return { ox * 0.5f + 0.5f, oy * 0.5f + 0.5f };
}

// uv in [0, 1]^2 -> unit direction v with v.z >= 0.
inline vec3 hemi_oct_decode(vec2f uv) noexcept {
    const float ox = uv.x * 2.0f - 1.0f;
    const float oy = uv.y * 2.0f - 1.0f;
    vec3 v{ 0.5f * (ox + oy), 0.5f * (ox - oy), 0.0f };
    v.z = std::max(1.0f - std::abs(v.x) - std::abs(v.y), 0.0f);
    return normalized(v);
}

// Pole-safe canonical view basis (T_k, B_k, N_k) for grid cell (ci, cj) in [0, grid_n - 1]^2.
// Right-handed orthonormal: cross(T_k, B_k) == N_k, N_k points from crown center toward viewer.
struct ViewBasis {
    vec3 T;
    vec3 B;
    vec3 N;
};

inline ViewBasis cell_view_basis(int ci, int cj, int grid_n) noexcept {
    const float inv_nm1 = (grid_n > 1) ? (1.0f / static_cast<float>(grid_n - 1)) : 1.0f;
    const vec3 N_k = hemi_oct_decode({ static_cast<float>(ci) * inv_nm1,
                                       static_cast<float>(cj) * inv_nm1 });
    const vec3 ref_up = (N_k.z > 0.999f) ? vec3{ 0.0f, 1.0f, 0.0f } : vec3{ 0.0f, 0.0f, 1.0f };
    const vec3 T_k = normalized(cross(ref_up, N_k));
    const vec3 B_k = cross(N_k, T_k);
    return { T_k, B_k, N_k };
}

// Full-sphere octahedral normal codec matching rynx/build/shaders/octahedral.glsl verbatim.
inline vec2f oct_encode_normal(vec3 n) noexcept {
    const float l1 = std::max(std::abs(n.x) + std::abs(n.y) + std::abs(n.z), 1e-6f);
    n.x /= l1;
    n.y /= l1;
    n.z /= l1;
    if (n.z < 0.0f) {
        const float ox = (1.0f - std::abs(n.y)) * (n.x >= 0.0f ? 1.0f : -1.0f);
        const float oy = (1.0f - std::abs(n.x)) * (n.y >= 0.0f ? 1.0f : -1.0f);
        n.x = ox;
        n.y = oy;
    }
    return { n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f };
}

inline vec3 oct_decode_normal(vec2f e) noexcept {
    const float ex = e.x * 2.0f - 1.0f;
    const float ey = e.y * 2.0f - 1.0f;
    vec3 n{ ex, ey, 1.0f - std::abs(ex) - std::abs(ey) };
    if (n.z < 0.0f) {
        const float ox = (1.0f - std::abs(n.y)) * (n.x >= 0.0f ? 1.0f : -1.0f);
        const float oy = (1.0f - std::abs(n.x)) * (n.y >= 0.0f ? 1.0f : -1.0f);
        n.x = ox;
        n.y = oy;
    }
    return normalized(n);
}

// 3-tap barycentric triangle selector in the (grid_n - 1) x (grid_n - 1) hemi-oct grid.
struct TriTaps {
    int   cx[3];
    int   cy[3];
    float w[3];
};

inline TriTaps select_hemi_oct_taps(vec3 v_obj, int grid_n) noexcept {
    const vec2f uv = hemi_oct_encode(v_obj);
    const float fmax = static_cast<float>(grid_n - 1);
    const float gx = std::clamp(uv.x, 0.0f, 1.0f) * fmax;
    const float gy = std::clamp(uv.y, 0.0f, 1.0f) * fmax;
    const int ix = std::min(static_cast<int>(std::floor(gx)), grid_n - 2);
    const int iy = std::min(static_cast<int>(std::floor(gy)), grid_n - 2);
    const float fx = gx - static_cast<float>(ix);
    const float fy = gy - static_cast<float>(iy);

    TriTaps t{};
    if (fx + fy <= 1.0f) {
        t.cx[0] = ix;     t.cy[0] = iy;     t.w[0] = 1.0f - fx - fy;
        t.cx[1] = ix + 1; t.cy[1] = iy;     t.w[1] = fx;
        t.cx[2] = ix;     t.cy[2] = iy + 1; t.w[2] = fy;
    } else {
        t.cx[0] = ix + 1; t.cy[0] = iy + 1; t.w[0] = fx + fy - 1.0f;
        t.cx[1] = ix + 1; t.cy[1] = iy;     t.w[1] = 1.0f - fy;
        t.cx[2] = ix;     t.cy[2] = iy + 1; t.w[2] = 1.0f - fx;
    }
    return t;
}

}  // namespace treegen::octa
