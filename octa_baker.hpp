// Phase 4B — Offline deterministic /fp:precise 8x8 upper-hemisphere octahedral crown
// baker (octa_crown). Rasterizes L0 bark + leaf geometry at 2x2 SSAA across 64 views,
// producing 3 lossless PNG atlases ready for GLB _RYNX_OCTA v1 serialization:
//   0: albedo_alpha     (RGBA8: straight sRGB RGB, 12-px BFS-dilated; A = coverage)
//   1: normal_tr_rough  (RGBA8: oct-encoded object normal RG, translucency B, roughness A)
//   2: depth_ao         (RGB8:  R = normalized ortho depth [0..1], G = CrownVolume F2_tensor AO)
#pragma once

#include "crown_volume.hpp"
#include "lod_emitter.hpp"
#include "vec3.hpp"

#include <cstdint>
#include <vector>

namespace treegen {

struct OctaTextureView {
    const uint8_t* rgba   = nullptr;
    int            width  = 0;
    int            height = 0;
    bool valid() const { return rgba != nullptr && width > 0 && height > 0; }
};

struct OctaBakeInput {
    const LodOutput*                l0           = nullptr;
    const crown::PackedCrownVolume* crown_volume = nullptr;  // optional (null for bark-only)

    OctaTextureView bark_diffuse;
    OctaTextureView bark_normal;
    OctaTextureView bark_ao;
    OctaTextureView bark_mr;

    OctaTextureView leaf_albedo;
    OctaTextureView leaf_normal;
    OctaTextureView leaf_translucency;
    OctaTextureView leaf_mr;

    int grid_n  = 8;
    int tile_px = 128;  // 128 for canopy trees, 64 for mid-story shrubs
};

struct OctaBakeOutput {
    int   grid_n           = 8;
    int   tile_px          = 128;
    float sphere_center[3] = { 0.0f, 0.0f, 0.0f };
    float sphere_radius    = 0.0f;
    float capture_radius   = 0.0f;

    std::vector<uint8_t> albedo_png;
    std::vector<uint8_t> normal_png;
    std::vector<uint8_t> depth_ao_png;
};

OctaBakeOutput bake_octa_crown(const OctaBakeInput& in);

}  // namespace treegen
