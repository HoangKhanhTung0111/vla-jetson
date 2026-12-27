#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void* smolvla_trt_create(const char* bundle_dir, int denoising_steps, int use_cuda_graph, double* cold_load_s);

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
);

void smolvla_trt_destroy(void* handle);

#ifdef __cplusplus
}
#endif
