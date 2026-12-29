// CPU-only tiling and NMS. No CUDA/TensorRT include, so CI can build and test it without a GPU.
// Behaviour must match src/inference/tiling.py (enforced by tests/test_cpp_parity.py).
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pcb_aoi {

struct Detection {
    int class_id;
    float score, x1, y1, x2, y2;
};

inline std::vector<int> tile_coords(int dim, int tile, double overlap) {
    if (tile <= 0) throw std::invalid_argument("tile size must be positive");
    if (overlap < 0.0 || overlap >= 1.0) throw std::invalid_argument("overlap must be in [0, 1)");
    if (dim <= tile) return {0};
    const int stride = std::max(1, static_cast<int>(std::nearbyint(tile * (1.0 - overlap))));
    std::vector<int> out;
    for (int c = 0; c <= dim - tile; c += stride) out.push_back(c);
    if (out.back() != dim - tile) out.push_back(dim - tile);  // clamp to the edge, no padding
    return out;
}

inline std::vector<std::pair<int, int>> tile_grid(int w, int h, int tile, double overlap) {
    const auto xs = tile_coords(w, tile, overlap), ys = tile_coords(h, tile, overlap);
    std::vector<std::pair<int, int>> grid;
    grid.reserve(xs.size() * ys.size());
    for (int y : ys)
        for (int x : xs) grid.emplace_back(x, y);
    return grid;
}

// Greedy class-aware NMS that drops a box when IOS *or* IoU with a kept box reaches its threshold.
// IOS (intersection over the smaller area) removes partial boxes cut by a tile border.
inline std::vector<Detection> nms_ios(const std::vector<Detection>& in, float ios_thr,
                                      float iou_thr = 0.5f) {
    std::map<int, std::vector<Detection>> by_class;
    for (const auto& d : in) by_class[d.class_id].push_back(d);

    const auto by_score = [](const Detection& a, const Detection& b) { return a.score > b.score; };
    const auto area = [](const Detection& d) {
        return std::max(0.f, d.x2 - d.x1) * std::max(0.f, d.y2 - d.y1);
    };
    std::vector<Detection> out;
    for (auto& [cls, dets] : by_class) {
        std::stable_sort(dets.begin(), dets.end(), by_score);
        std::vector<char> dead(dets.size(), 0);
        for (size_t i = 0; i < dets.size(); ++i) {
            if (dead[i]) continue;
            out.push_back(dets[i]);
            const float area_i = area(dets[i]);
            for (size_t j = i + 1; j < dets.size(); ++j) {
                if (dead[j]) continue;
                const float iw = std::min(dets[i].x2, dets[j].x2) - std::max(dets[i].x1, dets[j].x1);
                const float ih = std::min(dets[i].y2, dets[j].y2) - std::max(dets[i].y1, dets[j].y1);
                const float inter = std::max(0.f, iw) * std::max(0.f, ih);
                const float area_j = area(dets[j]);
                const float smaller = std::min(area_i, area_j), uni = area_i + area_j - inter;
                const float ios = smaller > 0.f ? inter / smaller : 0.f;
                const float iou = uni > 0.f ? inter / uni : 0.f;
                if (ios >= ios_thr || iou >= iou_thr) dead[j] = 1;
            }
        }
    }
    std::stable_sort(out.begin(), out.end(), by_score);
    return out;
}

}  // namespace pcb_aoi
