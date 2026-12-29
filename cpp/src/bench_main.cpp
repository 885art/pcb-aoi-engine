// Python-free benchmark: pcb_aoi_bench <engine> <repeats> <conf> <pinned 0|1> <image.ppm>...
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

#include "pcb_aoi/pipeline.hpp"

struct Loaded {
    uint8_t* data;
    int w, h;
};

static Loaded load_ppm(const char* path, bool pinned) {
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    int w = 0, h = 0, maxval = 0;
    f >> magic >> w >> h >> maxval;
    f.get();
    if (!f || magic != "P6" || maxval != 255) throw std::runtime_error(std::string("Not an 8-bit P6 PPM: ") + path);
    const size_t n = size_t(w) * h * 3;
    auto* p = static_cast<uint8_t*>(pinned ? pcb_aoi::alloc_pinned(n) : std::malloc(n));
    f.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error(std::string("Truncated PPM: ") + path);
    for (size_t i = 0; i < n; i += 3) std::swap(p[i], p[i + 2]);  // RGB file -> BGR like OpenCV
    return {p, w, h};
}

static void print_row(const char* mode, const pcb_aoi::StageTimes& t, size_t dets) {
    std::printf("{\"mode\":\"%s\",\"prepare\":%.4f,\"h2d\":%.4f,\"gpu_pre\":%.4f,\"infer\":%.4f,\"filter\":%.4f,"
                "\"d2h\":%.4f,\"post\":%.4f,\"enqueue\":%.4f,\"total\":%.4f,\"detections\":%zu}\n",
                mode, t.prepare, t.h2d, t.gpu_pre, t.infer, t.filter, t.d2h, t.post, t.enqueue, t.total, dets);
}

int main(int argc, char** argv) try {
    if (argc < 6) {
        std::cerr << "usage: " << argv[0] << " <engine> <repeats> <conf> <pinned 0|1> <image.ppm>...\n";
        return 2;
    }
    const int repeats = std::atoi(argv[2]);
    const float conf = static_cast<float>(std::atof(argv[3]));
    const bool pinned = std::strcmp(argv[4], "1") == 0;
    pcb_aoi::Pipeline pipe(argv[1]);
    std::vector<Loaded> images;
    for (int i = 5; i < argc; ++i) images.push_back(load_ppm(argv[i], pinned));

    const auto run = [&](const Loaded& im, bool profile, pcb_aoi::StageTimes& t) {
        return pipe.predict({{im.data, im.w, im.h}}, {conf}, {0.5f}, &t, profile)[0].size();
    };
    pcb_aoi::StageTimes t;
    for (int i = 0; i < 20; ++i) run(images[i % images.size()], false, t);  // warm-up
    for (const bool profile : {false, true})
        for (int r = 0; r < repeats; ++r)
            for (const auto& im : images) {
                const size_t n = run(im, profile, t);
                print_row(profile ? "profile" : "normal", t, n);
            }
    return 0;  // image buffers are intentionally left to process exit
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
