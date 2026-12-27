#include "smolvla_trt.h"

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kCamSize = 256;
constexpr int kNetSize = 512;
constexpr int kHidden = 960;
constexpr int kExpertHidden = 720;
constexpr int kImgTokens = 64;
constexpr int kLangLen = 48;
constexpr int kPrefixLen = 4 * kImgTokens + kLangLen + 1;  // 305
constexpr int kHorizon = 50;
constexpr int kMaxActionDim = 32;
constexpr int kMaxStateDim = 32;
constexpr int kStateDim = 8;
constexpr int kActionDim = 7;
constexpr int kExpSeqTotal = kPrefixLen + kHorizon;  // 355
constexpr int kVocab = 49280;
constexpr int kNumLayers = 16;
constexpr float kNormEps = 1e-8f;
constexpr float kMinPeriod = 0.004f;
constexpr float kMaxPeriod = 4.0f;

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (expr);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                             \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                 \
            return false;                                                                \
        }                                                                                \
    } while (0)

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TRT] %s\n", msg);
        }
    }
};

__global__ void preprocess_rgb_b2_kernel(
    const uint8_t* __restrict__ src_u8,  // [2, 256, 256, 3]
    half* __restrict__ dst_fp16          // [2, 3, 512, 512]
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (x >= kNetSize || y >= kNetSize || b >= 2) return;

    float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(kCamSize) / kNetSize) - 0.5f;
    float sy = (static_cast<float>(y) + 0.5f) * (static_cast<float>(kCamSize) / kNetSize) - 0.5f;
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(kCamSize - 1));
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(kCamSize - 1));

    int x0 = static_cast<int>(floorf(sx));
    int y0 = static_cast<int>(floorf(sy));
    int x1 = min(x0 + 1, kCamSize - 1);
    int y1 = min(y0 + 1, kCamSize - 1);
    float fx = sx - static_cast<float>(x0);
    float fy = sy - static_cast<float>(y0);
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w01 = fx * (1.0f - fy);
    float w10 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    const uint8_t* img = src_u8 + b * kCamSize * kCamSize * 3;
    const float inv255 = 1.0f / 255.0f;
    int p00 = (y0 * kCamSize + x0) * 3;
    int p01 = (y0 * kCamSize + x1) * 3;
    int p10 = (y1 * kCamSize + x0) * 3;
    int p11 = (y1 * kCamSize + x1) * 3;

    int out_base = b * 3 * kNetSize * kNetSize + y * kNetSize + x;
    int plane = kNetSize * kNetSize;
    for (int c = 0; c < 3; ++c) {
        float v = w00 * (img[p00 + c] * inv255) +
                  w01 * (img[p01 + c] * inv255) +
                  w10 * (img[p10 + c] * inv255) +
                  w11 * (img[p11 + c] * inv255);
        dst_fp16[out_base + c * plane] = __float2half(v * 2.0f - 1.0f);
    }
}

__global__ void scale_copy_half_kernel(
    const half* __restrict__ src,
    half* __restrict__ dst,
    half scale,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __hmul(src[idx], scale);
    }
}

__global__ void euler_step_half_kernel(
    float* __restrict__ latent,
    const half* __restrict__ vel,
    float dt,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        latent[idx] += dt * __half2float(vel[idx]);
    }
}

__global__ void euler_step_float_kernel(
    float* __restrict__ latent,
    const float* __restrict__ vel,
    float dt,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        latent[idx] += dt * vel[idx];
    }
}

size_t dtype_size(nvinfer1::DataType dt) {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kINT8:  return 1;
        case nvinfer1::DataType::kBOOL:  return 1;
        default: return 4;
    }
}

size_t dims_numel(const nvinfer1::Dims& d) {
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i) n *= static_cast<size_t>(d.d[i]);
    return n;
}

bool read_file_bytes(const std::string& path, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(out.data(), sz));
}

bool extract_tensor_offset(const std::string& header, const std::string& key, size_t& start, size_t& end) {
    std::string needle = "\"" + key + "\"";
    auto pos = header.find(needle);
    if (pos == std::string::npos) return false;
    auto off_pos = header.find("\"data_offsets\"", pos);
    if (off_pos == std::string::npos) return false;
    auto lb = header.find('[', off_pos);
    auto comma = header.find(',', lb);
    auto rb = header.find(']', comma);
    if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) return false;
    start = std::stoull(header.substr(lb + 1, comma - lb - 1));
    end = std::stoull(header.substr(comma + 1, rb - comma - 1));
    return true;
}

bool load_lean_safetensors(
    const std::string& path,
    std::vector<uint16_t>& embed_tokens,
    std::vector<float>& state_proj_w,
    std::vector<float>& state_proj_b,
    std::vector<float>& state_mean,
    std::vector<float>& state_std_eps,
    std::vector<float>& action_mean,
    std::vector<float>& action_std_eps
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > (1u << 24)) return false;
    std::string header(header_len, '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    size_t data_base = 8 + static_cast<size_t>(header_len);

    auto read_raw = [&](const std::string& name, void* dst, size_t expected_bytes) -> bool {
        size_t s = 0, e = 0;
        if (!extract_tensor_offset(header, name, s, e) || (e - s) != expected_bytes) {
            std::fprintf(stderr, "Safetensors error for %s (got %zu expected %zu)\n", name.c_str(), e - s, expected_bytes);
            return false;
        }
        f.seekg(static_cast<std::streamoff>(data_base + s), std::ios::beg);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(expected_bytes)));
    };

    embed_tokens.resize(static_cast<size_t>(kVocab) * kHidden);
    if (!read_raw("embed_tokens", embed_tokens.data(), embed_tokens.size() * 2)) return false;

    std::vector<uint16_t> spw_h(kHidden * kMaxStateDim);
    std::vector<uint16_t> spb_h(kHidden);
    if (!read_raw("state_proj_weight", spw_h.data(), spw_h.size() * 2)) return false;
    if (!read_raw("state_proj_bias", spb_h.data(), spb_h.size() * 2)) return false;

    state_proj_w.resize(spw_h.size());
    state_proj_b.resize(spb_h.size());
    for (size_t i = 0; i < spw_h.size(); ++i) {
        half hv;
        std::memcpy(&hv, &spw_h[i], 2);
        state_proj_w[i] = __half2float(hv);
    }
    for (size_t i = 0; i < spb_h.size(); ++i) {
        half hv;
        std::memcpy(&hv, &spb_h[i], 2);
        state_proj_b[i] = __half2float(hv);
    }

    state_mean.resize(kStateDim);
    state_std_eps.resize(kStateDim);
    action_mean.resize(kActionDim);
    action_std_eps.resize(kActionDim);
    if (!read_raw("state_mean", state_mean.data(), kStateDim * 4)) return false;
    if (!read_raw("state_std", state_std_eps.data(), kStateDim * 4)) return false;
    if (!read_raw("action_mean", action_mean.data(), kActionDim * 4)) return false;
    if (!read_raw("action_std", action_std_eps.data(), kActionDim * 4)) return false;
    for (int i = 0; i < kStateDim; ++i) state_std_eps[i] += kNormEps;
    for (int i = 0; i < kActionDim; ++i) action_std_eps[i] += kNormEps;
    return true;
}

std::vector<half> make_time_embeddings_half(int num_steps) {
    std::vector<half> out(static_cast<size_t>(num_steps) * kExpertHidden);
    int half_dim = kExpertHidden / 2;
    for (int i = 0; i < num_steps; ++i) {
        double t = 1.0 - static_cast<double>(i) / static_cast<double>(num_steps);
        for (int j = 0; j < half_dim; ++j) {
            double frac = static_cast<double>(j) / static_cast<double>(half_dim - 1);
            double period = kMinPeriod * std::pow(kMaxPeriod / kMinPeriod, frac);
            double angle = (1.0 / period) * 2.0 * 3.14159265358979323846 * t;
            out[i * kExpertHidden + j] = __float2half(static_cast<float>(std::sin(angle)));
            out[i * kExpertHidden + half_dim + j] = __float2half(static_cast<float>(std::cos(angle)));
        }
    }
    return out;
}

struct Handle {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> vision_eng, prefix_eng, expert_eng;
    std::unique_ptr<nvinfer1::IExecutionContext> vision_ctx, prefix_ctx, expert_ctx;
    cudaStream_t stream = nullptr;
    cudaGraph_t exp_graph = nullptr;
    cudaGraphExec_t exp_graph_exec = nullptr;
    bool graph_ready = false;
    bool use_cuda_graph = true;
    int denoising_steps = 5;
    float dt = -0.2f;
    bool vel_is_fp16 = true;
    half emb_scale_h;
    float emb_scale_f = 0.0f;

    std::vector<void*> allocs;
    uint8_t* d_rgb_u8 = nullptr;
    half* d_pixels = nullptr;
    half* d_vision_out = nullptr;
    half* d_prefix_emb = nullptr;
    uint8_t* d_prefix_allowed = nullptr;
    int32_t* d_prefix_pos = nullptr;
    float* d_latent = nullptr;
    half* d_time_cur = nullptr;
    half* d_times_all = nullptr;
    uint8_t* d_exp_allowed = nullptr;
    int32_t* d_exp_pos = nullptr;
    void* d_velocity = nullptr;

    // CPU weights & scratch
    std::vector<uint16_t> embed_tokens;
    std::vector<float> state_proj_w, state_proj_b;
    std::vector<float> state_mean, state_std_eps, action_mean, action_std_eps;
    std::vector<half> h_lang_state;        // [(48 + 1) * 960]
    std::vector<uint8_t> h_pfx_allowed;    // [305 * 305]
    std::vector<int32_t> h_pfx_pos;        // [305]
    std::vector<uint8_t> h_exp_allowed;    // [50 * 355]
    std::vector<int32_t> h_exp_pos;        // [50]
    std::vector<float> h_latent;           // [50 * 32]
    std::vector<int64_t> last_lang_ids;
    std::vector<uint8_t> last_lang_mask;
    std::vector<uint8_t> h_rgb_pair;       // [2 * 256 * 256 * 3]

    ~Handle() {
        if (exp_graph_exec) cudaGraphExecDestroy(exp_graph_exec);
        if (exp_graph) cudaGraphDestroy(exp_graph);
        expert_ctx.reset();
        prefix_ctx.reset();
        vision_ctx.reset();
        expert_eng.reset();
        prefix_eng.reset();
        vision_eng.reset();
        runtime.reset();
        for (void* p : allocs) {
            if (p) cudaFree(p);
        }
        if (stream) cudaStreamDestroy(stream);
    }

    void* alloc_bytes(size_t nbytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, nbytes) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc(%zu) failed\n", nbytes);
            return nullptr;
        }
        allocs.push_back(p);
        return p;
    }

    bool init(const std::string& bundle_dir, int steps, bool graph) {
        denoising_steps = steps;
        dt = -1.0f / static_cast<float>(steps);
        use_cuda_graph = graph;
        emb_scale_f = std::sqrt(static_cast<float>(kHidden));
        emb_scale_h = __float2half(emb_scale_f);

        if (!load_lean_safetensors(
                bundle_dir + "/lean_weights.safetensors",
                embed_tokens, state_proj_w, state_proj_b,
                state_mean, state_std_eps, action_mean, action_std_eps)) {
            std::fprintf(stderr, "Failed to load lean_weights.safetensors\n");
            return false;
        }

        CUDA_CHECK(cudaStreamCreate(&stream));
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) return false;

        auto load_eng = [&](const std::string& name) -> std::unique_ptr<nvinfer1::ICudaEngine> {
            std::vector<char> blob;
            if (!read_file_bytes(bundle_dir + "/" + name, blob)) {
                std::fprintf(stderr, "Failed to read %s\n", name.c_str());
                return nullptr;
            }
            return std::unique_ptr<nvinfer1::ICudaEngine>(
                runtime->deserializeCudaEngine(blob.data(), blob.size()));
        };

        vision_eng = load_eng("vision.plan");
        prefix_eng = load_eng("prefix.plan");
        expert_eng = load_eng("expert.plan");
        if (!vision_eng || !prefix_eng || !expert_eng) return false;

        vision_ctx.reset(vision_eng->createExecutionContext());
        prefix_ctx.reset(prefix_eng->createExecutionContext());
        expert_ctx.reset(expert_eng->createExecutionContext());
        if (!vision_ctx || !prefix_ctx || !expert_ctx) return false;

        // Allocate fixed buffers
        d_rgb_u8 = static_cast<uint8_t*>(alloc_bytes(2 * kCamSize * kCamSize * 3));
        d_pixels = static_cast<half*>(alloc_bytes(2 * 3 * kNetSize * kNetSize * sizeof(half)));
        d_vision_out = static_cast<half*>(alloc_bytes(2 * kImgTokens * kHidden * sizeof(half)));
        d_prefix_emb = static_cast<half*>(alloc_bytes(kPrefixLen * kHidden * sizeof(half)));
        d_prefix_allowed = static_cast<uint8_t*>(alloc_bytes(kPrefixLen * kPrefixLen));
        d_prefix_pos = static_cast<int32_t*>(alloc_bytes(kPrefixLen * sizeof(int32_t)));
        d_latent = static_cast<float*>(alloc_bytes(kHorizon * kMaxActionDim * sizeof(float)));
        d_time_cur = static_cast<half*>(alloc_bytes(kExpertHidden * sizeof(half)));
        d_times_all = static_cast<half*>(alloc_bytes(static_cast<size_t>(steps) * kExpertHidden * sizeof(half)));
        d_exp_allowed = static_cast<uint8_t*>(alloc_bytes(kHorizon * kExpSeqTotal));
        d_exp_pos = static_cast<int32_t*>(alloc_bytes(kHorizon * sizeof(int32_t)));

        auto vel_dt = expert_eng->getTensorDataType("velocity");
        vel_is_fp16 = (vel_dt == nvinfer1::DataType::kHALF);
        d_velocity = alloc_bytes(kHorizon * kMaxActionDim * dtype_size(vel_dt));

        if (!d_rgb_u8 || !d_pixels || !d_vision_out || !d_prefix_emb || !d_prefix_allowed ||
            !d_prefix_pos || !d_latent || !d_time_cur || !d_times_all || !d_exp_allowed ||
            !d_exp_pos || !d_velocity) return false;

        // Bind vision
        if (!vision_ctx->setTensorAddress("pixels", d_pixels) ||
            !vision_ctx->setTensorAddress("image_embedding", d_vision_out)) return false;

        // Bind prefix
        if (!prefix_ctx->setTensorAddress("embeddings", d_prefix_emb) ||
            !prefix_ctx->setTensorAddress("allowed", d_prefix_allowed) ||
            !prefix_ctx->setTensorAddress("positions", d_prefix_pos)) return false;

        // Share 32 KV-cache buffers directly between prefix and expert
        for (int i = 0; i < kNumLayers; ++i) {
            for (const char* kind : {"key", "value"}) {
                char name[32];
                std::snprintf(name, sizeof(name), "%s_%02d", kind, i);
                auto dims = prefix_eng->getTensorShape(name);
                auto dt_kv = prefix_eng->getTensorDataType(name);
                size_t nb = dims_numel(dims) * dtype_size(dt_kv);
                void* kv_ptr = alloc_bytes(nb);
                if (!kv_ptr) return false;
                if (!prefix_ctx->setTensorAddress(name, kv_ptr) ||
                    !expert_ctx->setTensorAddress(name, kv_ptr)) return false;
            }
        }

        // Bind expert
        if (!expert_ctx->setTensorAddress("latent", d_latent) ||
            !expert_ctx->setTensorAddress("time_embedding", d_time_cur) ||
            !expert_ctx->setTensorAddress("allowed", d_exp_allowed) ||
            !expert_ctx->setTensorAddress("positions", d_exp_pos) ||
            !expert_ctx->setTensorAddress("velocity", d_velocity)) return false;

        // Upload precomputed sinusoidal time embeddings
        auto h_times = make_time_embeddings_half(steps);
        CUDA_CHECK(cudaMemcpyAsync(d_times_all, h_times.data(), h_times.size() * sizeof(half),
                                   cudaMemcpyHostToDevice, stream));

        // Precompute constant empty camera embedding into d_prefix_emb[128:256]
        std::vector<half> empty_in(2 * 3 * kNetSize * kNetSize, __float2half(-1.0f));
        CUDA_CHECK(cudaMemcpyAsync(d_pixels, empty_in.data(), empty_in.size() * sizeof(half),
                                   cudaMemcpyHostToDevice, stream));
        if (!vision_ctx->enqueueV3(stream)) return false;
        int cam_numel = kImgTokens * kHidden;
        int threads = 256;
        scale_copy_half_kernel<<<(cam_numel + threads - 1) / threads, threads, 0, stream>>>(
            d_vision_out, d_prefix_emb + 2 * cam_numel, emb_scale_h, cam_numel);
        scale_copy_half_kernel<<<(cam_numel + threads - 1) / threads, threads, 0, stream>>>(
            d_vision_out, d_prefix_emb + 3 * cam_numel, emb_scale_h, cam_numel);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        h_lang_state.resize((kLangLen + 1) * kHidden);
        h_pfx_allowed.resize(kPrefixLen * kPrefixLen, 0);
        h_pfx_pos.resize(kPrefixLen, 0);
        h_exp_allowed.resize(kHorizon * kExpSeqTotal, 0);
        h_exp_pos.resize(kHorizon, 0);
        h_latent.resize(kHorizon * kMaxActionDim, 0.0f);
        h_rgb_pair.resize(2 * kCamSize * kCamSize * 3);
        last_lang_ids.assign(kLangLen, -1);
        last_lang_mask.assign(kLangLen, 0);

        if (use_cuda_graph) {
            if (!capture_expert_graph()) {
                std::fprintf(stderr, "Expert CUDA Graph capture failed, falling back to non-graph\n");
                use_cuda_graph = false;
            }
        }
        return true;
    }

    bool capture_expert_graph() {
        auto launch_loop = [&]() {
            int n = kHorizon * kMaxActionDim;
            int threads = 256;
            int blocks = (n + threads - 1) / threads;
            for (int s = 0; s < denoising_steps; ++s) {
                cudaMemcpyAsync(d_time_cur, d_times_all + s * kExpertHidden,
                                kExpertHidden * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                expert_ctx->enqueueV3(stream);
                if (vel_is_fp16) {
                    euler_step_half_kernel<<<blocks, threads, 0, stream>>>(
                        d_latent, static_cast<const half*>(d_velocity), dt, n);
                } else {
                    euler_step_float_kernel<<<blocks, threads, 0, stream>>>(
                        d_latent, static_cast<const float*>(d_velocity), dt, n);
                }
            }
        };

        // Warm up twice before capture
        CUDA_CHECK(cudaMemsetAsync(d_prefix_allowed, 0, kPrefixLen * kPrefixLen, stream));
        CUDA_CHECK(cudaMemsetAsync(d_prefix_pos, 0, kPrefixLen * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_exp_allowed, 0, kHorizon * kExpSeqTotal, stream));
        CUDA_CHECK(cudaMemsetAsync(d_exp_pos, 0, kHorizon * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_latent, 0, kHorizon * kMaxActionDim * sizeof(float), stream));
        for (int w = 0; w < 2; ++w) {
            launch_loop();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_loop();
        CUDA_CHECK(cudaStreamEndCapture(stream, &exp_graph));
        CUDA_CHECK(cudaGraphInstantiate(&exp_graph_exec, exp_graph, nullptr, nullptr, 0));
        graph_ready = true;
        return true;
    }

    int predict(
        const uint8_t* cam0_rgb,
        const uint8_t* cam1_rgb,
        const float* state8,
        const int64_t* lang_ids48,
        const uint8_t* lang_mask48,
        const float* noise1600,
        float* actions_out350,
        double* inference_ms,
        double* total_ms
    ) {
        auto t0 = std::chrono::steady_clock::now();

        // Update cached language embedding + masks only when prompt changes
        bool lang_same = true;
        for (int i = 0; i < kLangLen; ++i) {
            if (lang_ids48[i] != last_lang_ids[i] || lang_mask48[i] != last_lang_mask[i]) {
                lang_same = false;
                break;
            }
        }
        if (!lang_same) {
            for (int i = 0; i < kLangLen; ++i) {
                last_lang_ids[i] = lang_ids48[i];
                last_lang_mask[i] = lang_mask48[i];
                const uint16_t* row = embed_tokens.data() + static_cast<size_t>(lang_ids48[i]) * kHidden;
                for (int d = 0; d < kHidden; ++d) {
                    half hv;
                    std::memcpy(&hv, &row[d], 2);
                    h_lang_state[i * kHidden + d] = __float2half(__half2float(hv) * emb_scale_f);
                }
            }
            uint8_t pad[kPrefixLen] = {};
            for (int i = 0; i < 128; ++i) pad[i] = 1;
            for (int i = 0; i < kLangLen; ++i) pad[256 + i] = lang_mask48[i] ? 1 : 0;
            pad[304] = 1;

            int running = 0;
            for (int i = 0; i < kPrefixLen; ++i) {
                running += pad[i];
                h_pfx_pos[i] = running - 1;
            }
            int valid_sum = running;
            for (int r = 0; r < kPrefixLen; ++r) {
                int cum_r = (r == 304) ? 1 : 0;
                for (int c = 0; c < kPrefixLen; ++c) {
                    int cum_c = (c == 304) ? 1 : 0;
                    h_pfx_allowed[r * kPrefixLen + c] = (cum_c <= cum_r && pad[r] && pad[c]) ? 1 : 0;
                }
            }
            for (int r = 0; r < kHorizon; ++r) {
                h_exp_pos[r] = valid_sum + r;
                uint8_t* dst = h_exp_allowed.data() + r * kExpSeqTotal;
                for (int c = 0; c < kPrefixLen; ++c) dst[c] = pad[c];
                for (int c = 0; c < kHorizon; ++c) dst[kPrefixLen + c] = (c <= r) ? 1 : 0;
            }
        }

        // State projection (960 x 8 active dims + bias)
        float st_norm[kStateDim];
        for (int i = 0; i < kStateDim; ++i) {
            st_norm[i] = (state8[i] - state_mean[i]) / state_std_eps[i];
        }
        half* state_dst = h_lang_state.data() + kLangLen * kHidden;
        for (int o = 0; o < kHidden; ++o) {
            float acc = state_proj_b[o];
            const float* wrow = state_proj_w.data() + o * kMaxStateDim;
            for (int i = 0; i < kStateDim; ++i) acc += wrow[i] * st_norm[i];
            state_dst[o] = __float2half(acc);
        }

        // Copy RGB pair into contiguous host buffer
        size_t cam_bytes = kCamSize * kCamSize * 3;
        std::memcpy(h_rgb_pair.data(), cam0_rgb, cam_bytes);
        std::memcpy(h_rgb_pair.data() + cam_bytes, cam1_rgb, cam_bytes);

        auto t_gpu0 = std::chrono::steady_clock::now();

        // H2D raw uint8 images + fused GPU preprocess kernel
        if (cudaMemcpyAsync(d_rgb_u8, h_rgb_pair.data(), 2 * cam_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return -1;
        dim3 blk(16, 16);
        dim3 grd((kNetSize + 15) / 16, (kNetSize + 15) / 16, 2);
        preprocess_rgb_b2_kernel<<<grd, blk, 0, stream>>>(d_rgb_u8, d_pixels);

        // Vision batch=2 + GPU scale/copy directly into d_prefix_emb[0:128]
        if (!vision_ctx->enqueueV3(stream)) return -2;
        int both_numel = 2 * kImgTokens * kHidden;
        scale_copy_half_kernel<<<(both_numel + 255) / 256, 256, 0, stream>>>(
            d_vision_out, d_prefix_emb, emb_scale_h, both_numel);

        // Upload lang+state embeddings at token offset 256 (4 * 64 image tokens)
        cudaMemcpyAsync(d_prefix_emb + 4 * kImgTokens * kHidden, h_lang_state.data(),
                        h_lang_state.size() * sizeof(half), cudaMemcpyHostToDevice, stream);
        if (!lang_same) {
            cudaMemcpyAsync(d_prefix_allowed, h_pfx_allowed.data(), h_pfx_allowed.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_prefix_pos, h_pfx_pos.data(), h_pfx_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_exp_allowed, h_exp_allowed.data(), h_exp_allowed.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_exp_pos, h_exp_pos.data(), h_exp_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_latent, noise1600, kHorizon * kMaxActionDim * sizeof(float), cudaMemcpyHostToDevice, stream);

        // Prefix
        if (!prefix_ctx->enqueueV3(stream)) return -3;

        // Expert 5-step Euler loop (CUDA Graph!)
        if (graph_ready) {
            if (cudaGraphLaunch(exp_graph_exec, stream) != cudaSuccess) return -4;
        } else {
            int n = kHorizon * kMaxActionDim;
            for (int s = 0; s < denoising_steps; ++s) {
                cudaMemcpyAsync(d_time_cur, d_times_all + s * kExpertHidden,
                                kExpertHidden * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                if (!expert_ctx->enqueueV3(stream)) return -5;
                if (vel_is_fp16) {
                    euler_step_half_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                        d_latent, static_cast<const half*>(d_velocity), dt, n);
                } else {
                    euler_step_float_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                        d_latent, static_cast<const float*>(d_velocity), dt, n);
                }
            }
        }

        cudaMemcpyAsync(h_latent.data(), d_latent, h_latent.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -6;
        auto t_gpu1 = std::chrono::steady_clock::now();

        for (int s = 0; s < kHorizon; ++s) {
            for (int a = 0; a < kActionDim; ++a) {
                actions_out350[s * kActionDim + a] = h_latent[s * kMaxActionDim + a] * action_std_eps[a] + action_mean[a];
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        if (inference_ms) *inference_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
        if (total_ms) *total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return 0;
    }
};

}  // namespace

extern "C" {

void* smolvla_trt_create(const char* bundle_dir, int denoising_steps, int use_cuda_graph, double* cold_load_s) {
    auto t0 = std::chrono::steady_clock::now();
    auto* h = new Handle();
    if (!h->init(bundle_dir, denoising_steps, use_cuda_graph != 0)) {
        delete h;
        return nullptr;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (cold_load_s) *cold_load_s = std::chrono::duration<double>(t1 - t0).count();
    return h;
}

int smolvla_trt_predict(
    void* handle,
    const uint8_t* cam0_rgb,
    const uint8_t* cam1_rgb,
    const float* state8,
    const int64_t* lang_ids48,
    const uint8_t* lang_mask48,
    const float* noise1600,
    float* actions_out350,
    double* inference_ms,
    double* total_ms
) {
    if (!handle) return -99;
    return static_cast<Handle*>(handle)->predict(
        cam0_rgb, cam1_rgb, state8, lang_ids48, lang_mask48, noise1600,
        actions_out350, inference_ms, total_ms);
}

void smolvla_trt_destroy(void* handle) {
    delete static_cast<Handle*>(handle);
}

}  // extern "C"
