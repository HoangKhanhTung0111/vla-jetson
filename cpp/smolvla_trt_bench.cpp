#include "smolvla_trt.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

struct FixtureItem {
    std::vector<uint8_t> cam0, cam1;
    float state[8];
    int64_t lang_ids[48];
    uint8_t lang_mask[48];
    float noise[1600];
};

static long read_proc_kb(const char* field) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(field, 0) == 0) {
            return std::strtol(line.c_str() + std::strlen(field), nullptr, 10);
        }
    }
    return 0;
}

static double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    double pos = q * (v.size() - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = pos - lo;
    return v[lo] + (v[hi] - v[lo]) * frac;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <bundle_dir> <fixture.bin> <out.json> [repeat=3] [warmups=2] [steps=5] [graph=1]\n", argv[0]);
        return 1;
    }
    const char* bundle = argv[1];
    const char* fixture_path = argv[2];
    const char* out_path = argv[3];
    int repeat = (argc > 4) ? std::atoi(argv[4]) : 3;
    int warmups = (argc > 5) ? std::atoi(argv[5]) : 2;
    int steps = (argc > 6) ? std::atoi(argv[6]) : 5;
    int graph = (argc > 7) ? std::atoi(argv[7]) : 1;

    std::ifstream f(fixture_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open fixture %s\n", fixture_path);
        return 1;
    }
    uint32_t count = 0;
    f.read(reinterpret_cast<char*>(&count), 4);
    std::vector<FixtureItem> items(count);
    constexpr size_t kCamBytes = 256 * 256 * 3;
    for (uint32_t i = 0; i < count; ++i) {
        items[i].cam0.resize(kCamBytes);
        items[i].cam1.resize(kCamBytes);
        f.read(reinterpret_cast<char*>(items[i].cam0.data()), kCamBytes);
        f.read(reinterpret_cast<char*>(items[i].cam1.data()), kCamBytes);
        f.read(reinterpret_cast<char*>(items[i].state), sizeof(items[i].state));
        f.read(reinterpret_cast<char*>(items[i].lang_ids), sizeof(items[i].lang_ids));
        f.read(reinterpret_cast<char*>(items[i].lang_mask), sizeof(items[i].lang_mask));
        f.read(reinterpret_cast<char*>(items[i].noise), sizeof(items[i].noise));
    }

    double cold_s = 0.0;
    void* h = smolvla_trt_create(bundle, steps, graph, &cold_s);
    if (!h) {
        std::fprintf(stderr, "Failed to initialize handle\n");
        return 2;
    }

    std::vector<float> actions(50 * 7, 0.0f);
    double inf_ms = 0.0, tot_ms = 0.0;
    for (int w = 0; w < warmups; ++w) {
        int rc = smolvla_trt_predict(h, items[0].cam0.data(), items[0].cam1.data(),
                                     items[0].state, items[0].lang_ids, items[0].lang_mask,
                                     items[0].noise, actions.data(), &inf_ms, &tot_ms);
        if (rc != 0) {
            std::fprintf(stderr, "Warmup predict failed rc=%d\n", rc);
            return 3;
        }
    }

    std::vector<double> inf_list, tot_list;
    std::vector<std::vector<float>> first_pass_actions;
    for (int r = 0; r < repeat; ++r) {
        for (uint32_t i = 0; i < count; ++i) {
            int rc = smolvla_trt_predict(h, items[i].cam0.data(), items[i].cam1.data(),
                                         items[i].state, items[i].lang_ids, items[i].lang_mask,
                                         items[i].noise, actions.data(), &inf_ms, &tot_ms);
            if (rc != 0) {
                std::fprintf(stderr, "Predict failed rc=%d\n", rc);
                return 4;
            }
            inf_list.push_back(inf_ms);
            tot_list.push_back(tot_ms);
            if (r == 0) first_pass_actions.push_back(actions);
        }
    }

    long rss_kb = read_proc_kb("VmRSS:");
    long hwm_kb = read_proc_kb("VmHWM:");
    double inf_mean = std::accumulate(inf_list.begin(), inf_list.end(), 0.0) / inf_list.size();
    double tot_mean = std::accumulate(tot_list.begin(), tot_list.end(), 0.0) / tot_list.size();
    double inf_p95 = percentile(inf_list, 0.95);
    double tot_p95 = percentile(tot_list, 0.95);

    std::ofstream out(out_path);
    out << "{\n";
    out << "  \"runtime\": \"b2-vis-sq-pure-cpp-cuda-graph\",\n";
    out << "  \"cold_load_seconds\": " << cold_s << ",\n";
    out << "  \"n_chunks\": " << inf_list.size() << ",\n";
    out << "  \"vm_rss_mib\": " << (rss_kb / 1024.0) << ",\n";
    out << "  \"vm_hwm_mib\": " << (hwm_kb / 1024.0) << ",\n";
    out << "  \"inference_mean_ms\": " << inf_mean << ",\n";
    out << "  \"inference_p95_ms\": " << inf_p95 << ",\n";
    out << "  \"total_mean_ms\": " << tot_mean << ",\n";
    out << "  \"total_p95_ms\": " << tot_p95 << ",\n";
    out << "  \"actions\": [\n";
    for (size_t i = 0; i < first_pass_actions.size(); ++i) {
        out << "    [";
        for (size_t j = 0; j < first_pass_actions[i].size(); ++j) {
            out << first_pass_actions[i][j] << (j + 1 < first_pass_actions[i].size() ? ", " : "");
        }
        out << "]" << (i + 1 < first_pass_actions.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";

    std::printf("PURE_CPP cold_s=%.3f inf_mean=%.2f inf_p95=%.2f tot_mean=%.2f tot_p95=%.2f rss_mib=%.1f hwm_mib=%.1f\n",
                cold_s, inf_mean, inf_p95, tot_mean, tot_p95, rss_kb / 1024.0, hwm_kb / 1024.0);
    smolvla_trt_destroy(h);
    return 0;
}
