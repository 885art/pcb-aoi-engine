#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pcb_aoi/geometry.hpp"

namespace pcb_aoi {

// Tightly packed 8-bit BGR image. The pointer may be pageable or pinned host memory.
struct ImageView {
    const uint8_t* data;
    int width, height;
};

// Milliseconds. In profile mode every stage ends with a stream sync, so stages are exact but the
// total is slower than normal. In normal mode only `post` and `total` are filled.
struct StageTimes {
    double prepare = 0, h2d = 0, gpu_pre = 0, infer = 0, filter = 0, d2h = 0, post = 0, total = 0;
    // CPU time spent issuing GPU work, before blocking on the final sync (normal mode only).
    double enqueue = 0;
};

class Pipeline {
public:
    explicit Pipeline(const std::string& engine_path, int tile = 640, double overlap = 0.2);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Thread-safe (serialised by a mutex). `conf` and `ios` hold one value per image.
    std::vector<std::vector<Detection>> predict(const std::vector<ImageView>& images,
                                                const std::vector<float>& conf,
                                                const std::vector<float>& ios,
                                                StageTimes* times = nullptr, bool profile = false);
    int max_batch() const;
    size_t device_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Page-locked host allocation, used by the benchmark to measure pinned H2D.
void* alloc_pinned(size_t bytes);
void free_pinned(void* ptr);

}  // namespace pcb_aoi
