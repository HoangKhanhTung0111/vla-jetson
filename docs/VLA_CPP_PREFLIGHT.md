# Preflight vla.cpp trên Jetson Orin NX

Ngày 2026-12-18. Kernel CUDA tối giản, cấu hình CMake, kiểm tra fused CUDA và smoke test SmolVLA đều đạt trên Orin NX 16 GB. Phép đo action trên 12 input ở mục 2 của handoff đã đạt ngưỡng chất lượng Phase 6.

## Jetson và bản upstream

- Máy xác nhận là Jetson Orin NX, `aarch64`, SM 8.7, Jetson Linux R36.4.7, CUDA 12.6.85, GCC 11.4.0 và CMake 3.28.3.
- Release `v1.0.0` trỏ tới commit `91f7369ea1000cae02f6b36695d37048e41cd85a`. Gói CUDA ARM64 của release dùng CUDA 13.4. Lượt này chọn cấu hình từ source với CUDA 12.6 hiện có. [Release](https://github.com/VinRobotics/vla.cpp/releases/tag/v1.0.0) · [Hướng dẫn CUDA tại commit đã kiểm tra](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/docs/backend/cuda.md)
- Smoke test biên dịch bằng `nvcc -arch=sm_87`. Kernel chạy một thread, tăng số nguyên từ 41 lên 42, đồng bộ rồi sao chép kết quả về host. Output là `device=Orin sm=8.7` và `result=42 expected=42`, exit 0.

## Cấu hình source đã kiểm chứng

Đã chạy trong thư mục riêng `~/vla-cpp-preflight.XHbdz5ht` trên Jetson. CMake nhận CUDA 12.6.85, kiến trúc 87 và backend CUDA. Configure mất 77,5 giây và sinh build files thành công. Log nằm ở `configure.log` trong thư mục đó. Cây preflight chiếm khoảng 750 MiB sau khi CMake lấy source phụ thuộc.

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DVLA_BUILD_SERVER=OFF -DVLA_BUILD_TESTS=ON
```

CMake đã lấy `llama.cpp` tại `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`, áp CUDA hook của upstream, lấy `ggml-compiler` tại `c873d06f73db118757da1b32704096eb532fffe3` từ mặc định `main`, và lấy SentencePiece tại `31646a467d2051eb904e0b45de3a73e91fe1c1e3`. Dùng lại cây đã cấu hình để giữ đúng các revision khi tiếp tục. [CMakeLists tại commit đã kiểm tra](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/CMakeLists.txt)

## Nguồn gốc và dtype của GGUF

Model card ghi GGUF được chuyển từ `HuggingFaceVLA/smolvla_libero`. Đã đọc 1 MiB đầu bằng HTTP Range tại revision GGUF `349851cd4e872d199c75e1802f037c8026767190`. File đầy đủ dài 1.126.360.736 byte. SHA-256 do Hugging Face công bố là `6fb2d475c98b4c2cef3e27c4eff4e67b483740cbf983fff320a3b8a5e5f74fe8`. [Model card tại revision đã kiểm tra](https://huggingface.co/vrfai/smolvla-libero-gguf/tree/349851cd4e872d199c75e1802f037c8026767190)

Header ghi chunk 50, 10 bước, state 8 chiều và action 7 chiều. Bảng tensor ghi 620 BF16 và 171 F32. Model card và 32 trường metadata trong header chưa chứng minh file xuất phát từ revision `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` của baseline dự án. Dtype lưu trong GGUF cũng chưa xác định dtype thực thi. File công khai này vì vậy chưa đủ điều kiện để dùng cho ablation cùng checkpoint và precision FP16. [Enum dtype của ggml](https://github.com/ggml-org/llama.cpp/blob/b1b770d90d94cad9e9ea5b993bdbc383a522fb28/ggml/include/ggml.h) · [Baseline tại revision đã ghim](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102)

## Chuyển đổi snapshot baseline trên Jetson

Đã tìm thấy `model.safetensors` của dự án trên Jetson và xác minh SHA-256 `71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f` khớp snapshot baseline. Converter upstream đọc normalization của state và action từ các processor của snapshot. File kết quả `baseline-6721902.gguf` trong cây preflight dài 1.126.360.736 byte và có SHA-256 `ed2c28e16ca6bb0d312483b6a57d306f6bb09360fc9a99e37a3a30f1beaa90c3`. Hash này khác GGUF công khai. Log là `convert-baseline.log`.

Converter chạy trên CPU bằng môi trường Python của dự án, module `gguf` từ checkout `llama.cpp`, và NumPy 1.26.4 có sẵn trên máy. Thư mục `python-overlay` trong cây preflight chỉ cung cấp đường dẫn NumPy cho lần chạy đó. [Converter SmolVLA](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/scripts/convert_smolvla_to_gguf.py)

## Build và smoke test upstream

- Build đầu với 3 job chạm timeout 15 phút ở 63%. Lượt build tiếp theo dùng lại object đã biên dịch với 6 job và tạo được `test_fused_cuda_availability`. CTest chạy 1/1 test đạt và in `fused_cuda_availability: PASS`. Log trong `build-smoke.log`, `build-smoke-resume.log` và `test-smoke.log`. [Test CUDA upstream](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/tests/test_fused_cuda_availability.cpp)
- Đã build target `vla_predict_check`. Lần chạy đầu load model bằng CUDA rồi từ chối ảnh mặc định 224 × 224. Lần chạy lại dùng hai ảnh tổng hợp 512 × 512, 48 token, noise cố định của harness, 10 bước solver và `--weight-dtype f16`. Log xác nhận backend CUDA, trọng số tower F16, state 8 chiều và action 7 chiều. Output có đủ 50 × 32 phần tử hữu hạn, với 7 chiều action thật mỗi hàng và các chiều còn lại là padding. Log trong `predict-smoke-224.log`, `predict-smoke.log` và output trong `predict-smoke.out`. [Harness upstream](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/tests/predict_check.cpp)

## Điều kiện cho mục 2

API của upstream nhận noise do caller cung cấp qua `vla_inputs.noise` và có tùy chọn số bước solver. SmolVLA mặc định dùng trọng số BF16 trên CUDA và hỗ trợ đặt trọng số F16. Tùy chọn activation F16 không có trong upstream này. Khi parity dùng các backend gốc, ghi đây là so sánh cấu hình triển khai cùng checkpoint và ghi dtype thực thi của từng backend. [API](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/include/vla.h) · [Tùy chọn dtype](https://github.com/VinRobotics/vla.cpp/blob/91f7369ea1000cae02f6b36695d37048e41cd85a/src/options.cpp)

## Replay 12 input ở mục 2

[Runner replay](../scripts/replay_vla_cpp.py) gọi ABI C của `vla.cpp` trên Jetson với GGUF được tạo từ snapshot baseline. Log xác nhận CUDA device 0 và trọng số tower BF16 mặc định của ABI C. Hai bộ tham chiếu là các output PyTorch FP16 và TensorRT FP16 đã lưu ở Phase 6, cùng 10 bước solver. Replay ghép theo SHA-256 của observation và noise, giữ thứ tự camera, resize bilinear về 512 × 512, dùng tokenizer của backbone đã ghim và truyền state thô để runtime áp normalization của checkpoint.

| So với output đã lưu | Chunk MAE trung bình | MAE action đầu cao nhất |
| --- | ---: | ---: |
| PyTorch FP16 | 0,000278 | 0,000463 |
| TensorRT FP16 | 0,000699 | 0,002151 |

Input đầu tiên đạt ngưỡng thử, với chunk MAE 0,000443 và MAE action đầu 0,000463 so với PyTorch. Sau đó đã chạy đủ 12 input. Hai chỉ số so với PyTorch đều dưới ngưỡng 0,04 của [Phase 6](PHASE6_TENSORRT_REPORT.md). Đã đối soát lại 12 cặp hash và toàn bộ metric theo từng input từ các file cục bộ. Đây là kết quả so sánh cấu hình triển khai ở cùng checkpoint. Phép đo latency, bộ nhớ, năng lượng và rollout được ghi trong [báo cáo runtime](VLA_CPP_RUNTIME_REPORT.md).

Evidence cục bộ trong `artifacts/vla-cpp-replay/` gồm `action-drift.csv`, `replay-12.json` chứa các action gốc và `replay-12.log`.
