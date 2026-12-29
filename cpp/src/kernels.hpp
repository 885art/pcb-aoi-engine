// GPU kernels, compiled at start-up by NVRTC. This removes the nvcc build dependency: a plain g++
// plus the CUDA runtime headers is enough.
#pragma once

namespace pcb_aoi {

struct Candidate {  // must match the struct inside kKernelSource
    int tile, anchor, cls;
    float score, cx, cy, w, h;
};

inline constexpr const char* kKernelSource = R"CUDA(
struct Candidate { int tile, anchor, cls; float score, cx, cy, w, h; };
struct TileRef { const unsigned char* image; int pitch, x, y; };

// uint8 HWC BGR full image -> float CHW RGB tiles, written straight into the engine input tensor.
extern "C" __global__ void preprocess(const TileRef* refs, int first, int tile, float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tile || y >= tile) return;
    const TileRef r = refs[first + blockIdx.z];
    const unsigned char* p = r.image + (size_t)(r.y + y) * r.pitch + (size_t)(r.x + x) * 3;
    const size_t plane = (size_t)tile * tile;
    float* out = dst + blockIdx.z * 3 * plane + (size_t)y * tile + x;
    // Multiply by the reciprocal, as torch does for tensor / scalar, so inputs are bit-identical
    const float k = (float)(1.0 / 255.0);
    out[0] = p[2] * k;
    out[plane] = p[1] * k;
    out[2 * plane] = p[0] * k;
}

// Threshold (batch, 4 + nc, anchors) and compact survivors with one atomic counter.
extern "C" __global__ void filter(const float* pred, int nc, int anchors, int batch, int first,
                                  const float* conf, unsigned int capacity,
                                  unsigned int* count, Candidate* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * anchors) return;
    const int b = i / anchors, a = i % anchors;
    const float* p = pred + (size_t)b * (4 + nc) * anchors + a;
    int cls = 0;
    float best = p[4 * anchors];
    for (int c = 1; c < nc; ++c) {
        const float s = p[(4 + c) * anchors];
        if (s > best) { best = s; cls = c; }
    }
    if (!(best >= conf[first + b])) return;
    const unsigned int slot = atomicAdd(count, 1u);
    if (slot >= capacity) return;
    out[slot] = Candidate{first + b, a, cls, best, p[0], p[anchors], p[2 * anchors], p[3 * anchors]};
}
)CUDA";

}  // namespace pcb_aoi
