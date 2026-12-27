#include "pcb_aoi/pipeline.hpp"

#include <NvInferRuntime.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>

#include "kernels.hpp"

namespace pcb_aoi {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + ": CUresult " + std::to_string(e));
}
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
#define CHECK(expr) check((expr), #expr)

class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kERROR) std::cerr << "[TRT] " << msg << '\n';
    }
};

// TensorRT keeps the first logger it sees, so it must live as long as the process.
Logger& logger() {
    static Logger instance;
    return instance;
}

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    ~DeviceBuffer() { cudaFree(ptr); }
    void reserve(size_t need) {
        if (need <= bytes) return;
        cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
        CHECK(cudaMalloc(&ptr, need));
        bytes = need;
    }
    template <class T> T* as() const { return static_cast<T*>(ptr); }
};

struct PinnedBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    ~PinnedBuffer() { cudaFreeHost(ptr); }
    void reserve(size_t need) {
        if (need <= bytes) return;
        cudaFreeHost(ptr);
        ptr = nullptr;
        bytes = 0;
        CHECK(cudaMallocHost(&ptr, need));
        bytes = need;
    }
    template <class T> T* as() const { return static_cast<T*>(ptr); }
};

struct TrtDelete {
    template <class T> void operator()(T* p) const { delete p; }
};
template <class T> using TrtPtr = std::unique_ptr<T, TrtDelete>;

std::vector<char> read_engine(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open engine: " + path);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    // Ultralytics prepends <uint32 length><JSON metadata>; plain TensorRT blobs have no header.
    uint32_t len = 0;
    if (raw.size() > 5) std::memcpy(&len, raw.data(), 4);
    if (len >= 2 && len <= std::min<size_t>(1u << 20, raw.size() - 4) && raw[4] == '{' &&
        raw[3 + len] == '}')
        raw.erase(raw.begin(), raw.begin() + 4 + len);
    return raw;
}

struct TileRef {  // must match the struct inside kKernelSource
    const uint8_t* image;
    int pitch, x, y;
};

constexpr size_t kEagerCandidates = 1024;  // copied together with the counter in a single D2H
constexpr size_t kHeader = 32;             // counter, padded so candidates stay aligned

}  // namespace

struct Pipeline::Impl {
    int tile, max_batch = 0, num_classes = 0, anchors = 0;
    double overlap;
    bool dynamic = false;
    std::string input, output;
    std::mutex mutex;

    // Declaration order matters: the context must be destroyed before engine and runtime.
    TrtPtr<nvinfer1::IRuntime> runtime;
    TrtPtr<nvinfer1::ICudaEngine> engine;
    TrtPtr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    CUmodule module = nullptr;
    CUfunction fn_pre = nullptr, fn_filter = nullptr;

    DeviceBuffer in_buf, out_buf, image_buf, meta_buf, cand_buf;
    PinnedBuffer meta_host, cand_host;

    Impl(const std::string& path, int tile_, double overlap_) : tile(tile_), overlap(overlap_) {
        CHECK(cudaStreamCreate(&stream));
        const auto blob = read_engine(path);
        runtime.reset(nvinfer1::createInferRuntime(logger()));
        check(runtime != nullptr, "createInferRuntime failed");
        engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
        check(engine != nullptr, "Engine deserialization failed (GPU or TensorRT version mismatch?)");
        context.reset(engine->createExecutionContext());
        check(context != nullptr, "createExecutionContext failed");

        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            const char* name = engine->getIOTensorName(i);
            check(engine->getTensorDataType(name) == nvinfer1::DataType::kFLOAT,
                  "Only float32 engine I/O is supported");
            (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input : output) = name;
        }
        const auto in = engine->getTensorShape(input.c_str());
        check(in.nbDims == 4 && in.d[1] == 3 && in.d[2] == tile && in.d[3] == tile,
              "Unexpected engine input shape");
        dynamic = in.d[0] == -1;
        max_batch = static_cast<int>(
            dynamic ? engine->getProfileShape(input.c_str(), 0, nvinfer1::OptProfileSelector::kMAX).d[0]
                    : in.d[0]);
        const auto out = engine->getTensorShape(output.c_str());
        check(out.nbDims == 3 && out.d[1] > 4 && out.d[2] > 0, "Unexpected engine output shape");
        num_classes = static_cast<int>(out.d[1]) - 4;
        anchors = static_cast<int>(out.d[2]);

        in_buf.reserve(size_t(max_batch) * 3 * tile * tile * sizeof(float));
        out_buf.reserve(size_t(max_batch) * out.d[1] * anchors * sizeof(float));
        CHECK(context->setTensorAddress(input.c_str(), in_buf.ptr));
        CHECK(context->setTensorAddress(output.c_str(), out_buf.ptr));
        compile_kernels();
    }

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (module) cuModuleUnload(module);
        if (stream) cudaStreamDestroy(stream);
    }

    void compile_kernels() {
        int major = 0, minor = 0, dev = 0;
        CHECK(cudaGetDevice(&dev));
        CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        const std::string arch =
            "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);
        const char* opts[] = {arch.c_str(), "--std=c++17"};

        nvrtcProgram prog = nullptr;
        check(nvrtcCreateProgram(&prog, kKernelSource, "kernels.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS,
              "nvrtcCreateProgram failed");
        if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
            size_t n = 0;
            nvrtcGetProgramLogSize(prog, &n);
            std::string log(n, '\0');
            nvrtcGetProgramLog(prog, log.data());
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC: " + log);
        }
        size_t n = 0;
        nvrtcGetPTXSize(prog, &n);
        std::string ptx(n, '\0');
        nvrtcGetPTX(prog, ptx.data());
        nvrtcDestroyProgram(&prog);
        CHECK(cuModuleLoadData(&module, ptx.data()));
        CHECK(cuModuleGetFunction(&fn_pre, module, "preprocess"));
        CHECK(cuModuleGetFunction(&fn_filter, module, "filter"));
    }

    void launch_preprocess(int first, int n) {
        CUdeviceptr refs = reinterpret_cast<CUdeviceptr>(meta_buf.ptr);
        void* dst = in_buf.ptr;
        void* args[] = {&refs, &first, &tile, &dst};
        CHECK(cuLaunchKernel(fn_pre, (tile + 31) / 32, (tile + 7) / 8, n, 32, 8, 1, 0, stream, args, nullptr));
    }

    void launch_filter(int first, int n, void* conf, unsigned capacity) {
        void* pred = out_buf.ptr;
        void* count = cand_buf.ptr;
        void* out = cand_buf.as<char>() + kHeader;
        void* args[] = {&pred, &num_classes, &anchors, &n, &first, &conf, &capacity, &count, &out};
        CHECK(cuLaunchKernel(fn_filter, (n * anchors + 255) / 256, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }

    std::vector<std::vector<Detection>> run(const std::vector<ImageView>& images,
                                            const std::vector<float>& conf, const std::vector<float>& ios,
                                            StageTimes* times, bool profile);
};

std::vector<std::vector<Detection>> Pipeline::Impl::run(const std::vector<ImageView>& images,
                                                        const std::vector<float>& conf,
                                                        const std::vector<float>& ios, StageTimes* times,
                                                        bool profile) {
    if (images.empty()) return {};
    if (conf.size() != images.size() || ios.size() != images.size())
        throw std::invalid_argument("conf and ios need one value per image");
    StageTimes t;
    const auto start = Clock::now();
    auto mark = start;
    const auto lap = [&](double& slot) {
        if (!profile) return;
        CHECK(cudaStreamSynchronize(stream));
        slot += ms_since(mark);
        mark = Clock::now();
    };

    // --- Tile layout. Images smaller than one tile get a zero-padded device area.
    struct Placed {
        int w, h;
        size_t offset;
    };
    std::vector<Placed> placed;
    std::vector<int> owner;
    std::vector<std::pair<int, int>> origins;
    size_t image_bytes = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto& im = images[i];
        if (!im.data || im.width <= 0 || im.height <= 0) throw std::invalid_argument("Empty image");
        const Placed p{std::max(im.width, tile), std::max(im.height, tile), image_bytes};
        placed.push_back(p);
        image_bytes += (size_t(p.w) * p.h * 3 + 255) / 256 * 256;
        for (const auto& o : tile_grid(p.w, p.h, tile, overlap)) {
            origins.push_back(o);
            owner.push_back(static_cast<int>(i));
        }
    }
    const int num_tiles = static_cast<int>(origins.size());
    image_buf.reserve(image_bytes);
    const size_t capacity = size_t(num_tiles) * anchors;  // worst case, so nothing is ever truncated
    cand_buf.reserve(kHeader + capacity * sizeof(Candidate));
    cand_host.reserve(kHeader + capacity * sizeof(Candidate));

    const size_t conf_offset = size_t(num_tiles) * sizeof(TileRef);
    const size_t meta_bytes = conf_offset + size_t(num_tiles) * sizeof(float);
    meta_buf.reserve(meta_bytes);
    meta_host.reserve(meta_bytes);
    auto* conf_host = reinterpret_cast<float*>(meta_host.as<char>() + conf_offset);
    for (int k = 0; k < num_tiles; ++k) {
        const auto& p = placed[owner[k]];
        meta_host.as<TileRef>()[k] = {image_buf.as<uint8_t>() + p.offset, p.w * 3, origins[k].first,
                                      origins[k].second};
        conf_host[k] = conf[owner[k]];
    }
    lap(t.prepare);

    // --- Host to device
    for (size_t i = 0; i < images.size(); ++i) {
        const auto& im = images[i];
        const auto& p = placed[i];
        uint8_t* dst = image_buf.as<uint8_t>() + p.offset;
        if (p.w == im.width && p.h == im.height) {
            CHECK(cudaMemcpyAsync(dst, im.data, size_t(p.w) * p.h * 3, cudaMemcpyHostToDevice, stream));
        } else {
            CHECK(cudaMemsetAsync(dst, 0, size_t(p.w) * p.h * 3, stream));
            CHECK(cudaMemcpy2DAsync(dst, size_t(p.w) * 3, im.data, size_t(im.width) * 3,
                                    size_t(im.width) * 3, im.height, cudaMemcpyHostToDevice, stream));
        }
    }
    CHECK(cudaMemcpyAsync(meta_buf.ptr, meta_host.ptr, meta_bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemsetAsync(cand_buf.ptr, 0, kHeader, stream));
    lap(t.h2d);

    // --- Chunked execution. One ordered stream lets every chunk reuse the same I/O buffers.
    for (int first = 0; first < num_tiles; first += max_batch) {
        const int n = std::min(max_batch, num_tiles - first);
        launch_preprocess(first, n);
        lap(t.gpu_pre);
        if (dynamic) CHECK(context->setInputShape(input.c_str(), nvinfer1::Dims4(n, 3, tile, tile)));
        CHECK(context->enqueueV3(stream));
        lap(t.infer);
        launch_filter(first, n, meta_buf.as<char>() + conf_offset, static_cast<unsigned>(capacity));
        lap(t.filter);
    }

    // --- Device to host: counter plus the first candidates in one copy, the rest only if needed
    const size_t eager = std::min(kEagerCandidates, capacity);
    CHECK(cudaMemcpyAsync(cand_host.ptr, cand_buf.ptr, kHeader + eager * sizeof(Candidate),
                          cudaMemcpyDeviceToHost, stream));
    t.enqueue = ms_since(start);
    CHECK(cudaStreamSynchronize(stream));
    const size_t count = *cand_host.as<unsigned>();
    auto* cands = reinterpret_cast<Candidate*>(cand_host.as<char>() + kHeader);
    if (count > eager) {
        CHECK(cudaMemcpyAsync(cands + eager, cand_buf.as<char>() + kHeader + eager * sizeof(Candidate),
                              (count - eager) * sizeof(Candidate), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
    lap(t.d2h);

    // --- Merge. The atomic counter makes GPU order random, so sort to stay deterministic.
    const auto post_start = Clock::now();
    std::sort(cands, cands + count, [](const Candidate& a, const Candidate& b) {
        return a.tile != b.tile ? a.tile < b.tile : a.anchor < b.anchor;
    });
    std::vector<std::vector<Detection>> per_image(images.size());
    for (size_t k = 0; k < count; ++k) {
        const auto& c = cands[k];
        const int img = owner[c.tile];
        const float tx = static_cast<float>(origins[c.tile].first), ty = static_cast<float>(origins[c.tile].second);
        const float w = static_cast<float>(images[img].width), h = static_cast<float>(images[img].height);
        per_image[img].push_back({c.cls, c.score, std::clamp(c.cx - c.w * 0.5f + tx, 0.f, w),
                                  std::clamp(c.cy - c.h * 0.5f + ty, 0.f, h),
                                  std::clamp(c.cx + c.w * 0.5f + tx, 0.f, w),
                                  std::clamp(c.cy + c.h * 0.5f + ty, 0.f, h)});
    }
    for (size_t i = 0; i < images.size(); ++i) per_image[i] = nms_ios(per_image[i], ios[i]);
    t.post = ms_since(post_start);
    t.total = ms_since(start);
    if (times) *times = t;
    return per_image;
}

Pipeline::Pipeline(const std::string& path, int tile, double overlap)
    : impl_(std::make_unique<Impl>(path, tile, overlap)) {}
Pipeline::~Pipeline() = default;

std::vector<std::vector<Detection>> Pipeline::predict(const std::vector<ImageView>& images,
                                                      const std::vector<float>& conf,
                                                      const std::vector<float>& ios, StageTimes* times,
                                                      bool profile) {
    const std::lock_guard<std::mutex> guard(impl_->mutex);
    // cuLaunchKernel needs the context current on this thread; any runtime call binds it.
    CHECK(cudaSetDevice(0));
    return impl_->run(images, conf, ios, times, profile);
}
int Pipeline::max_batch() const { return impl_->max_batch; }
size_t Pipeline::device_bytes() const {
    const auto& i = *impl_;
    return i.in_buf.bytes + i.out_buf.bytes + i.image_buf.bytes + i.meta_buf.bytes + i.cand_buf.bytes;
}

void* alloc_pinned(size_t bytes) {
    void* p = nullptr;
    CHECK(cudaMallocHost(&p, bytes));
    return p;
}
void free_pinned(void* p) { cudaFreeHost(p); }

}  // namespace pcb_aoi
