# So sánh runtime SmolVLA trên Jetson Orin NX

Ngày 2026-12-20. Dùng bản `vla.cpp` v1.0.0 và GGUF chuyển từ snapshot baseline đã xác minh. [Preflight và kiểm tra action](VLA_CPP_PREFLIGHT.md)

## Phép đo trên 12 input LIBERO

Cùng Jetson Orin NX, CUDA 12.6.85 và chế độ MAXN (0). Mỗi runtime chạy trong tiến trình riêng, warm-up 2 lần và chạy 3 lượt trên cùng 12 observation. SHA-256 của từng observation và noise khớp giữa các cấu hình. PyTorch, TensorRT FP16 và `vla.cpp` dùng 10 bước solver. Speed-first dùng TensorRT W8A8 chọn lọc, CUDA Graph cho action expert và 5 bước solver.

| Cấu hình | Model trung bình (ms/chunk) | Model p95 (ms/chunk) | Backend trung bình (ms/chunk) | Điện năng (J/chunk) | RAM tăng lúc load + warm-up (MiB) | RAM tăng khi chạy (MiB) | Weights + engine (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP16 | 1.550,7 | 1.559,3 | 1.554,1 | 17,84 | 1.869 | 1.769 | 1.218,0 |
| TensorRT FP16 | 227,5 | 228,4 | 231,1 | 4,27 | 2.524 | 2.528 | 2.228,5 |
| `vla.cpp` | 315,3 | 319,4 | 329,0 | 7,39 | 1.259 | 1.331 | 1.126,4 |
| Speed-first | 148,5 | 150,7 | 151,8 | 3,01 | 2.257 | 2.262 | 2.180,9 |

So với TensorRT FP16, `vla.cpp` tăng 38,6% model latency và 73,0% năng lượng/chunk, giảm 47,3% phần RAM hệ thống tăng khi chạy và giảm 49,5% dung lượng weights + engine. So với PyTorch FP16, `vla.cpp` giảm 79,7% model latency và 58,6% năng lượng/chunk. Speed-first dẫn đầu về latency và năng lượng trong bốn cấu hình.

- Model latency của `vla.cpp` đo từ lúc gọi `vla_predict` đến lúc nhận chunk. Backend latency gồm thêm resize, tokenize và chuyển kết quả về định dạng Python. Các baseline dùng timer Phase 6.
- RAM là peak hệ thống từ `tegrastats` 100 ms trừ peak cửa sổ idle trước khi load của mỗi tiến trình. Peak RAM tuyệt đối khi chạy lần lượt là 9.670, 10.115, 9.229 và 10.170 MiB theo thứ tự trong bảng. Đây là mẫu RAM toàn board, có tính đến tác vụ nền và không quy riêng cấp phát CUDA.
- Năng lượng là tích phân rail VDD_IN trong cửa sổ đo, chia cho 36 chunk. Phủ mẫu nội suy bên trong cửa sổ đạt 97,7–99,9%. Nhiệt độ GPU trong các cửa sổ đo nằm trong 50,6–59,0 °C. Các runtime chạy nối tiếp theo thứ tự TensorRT FP16, Speed-first, PyTorch FP16 rồi `vla.cpp`.
- Size tính checkpoint weights và các engine được load. Hai cấu hình TensorRT giữ checkpoint PyTorch cho các thành phần còn dùng PyTorch. Size của `vla.cpp` tính GGUF. Các số này chưa gồm thư viện runtime và tokenizer.
- TensorRT FP16 ban đầu lỗi cấp phát khi nạp safetensors thẳng vào GPU. Lượt đo sử dụng load CPU rồi chuyển model sang CUDA FP16 cho cả ba cấu hình dùng PyTorch. Toàn bộ action của hai baseline 10 bước chạy lại khớp chính xác output Phase 6. Log `vla.cpp` ghi nhận tower BF16, fused CUDA ops và 416 trọng số GEMM của language model mở rộng sang F32 theo cấu hình matmul.

Runner trong [benchmark_vla_cpp.py](../scripts/benchmark_vla_cpp.py). Dữ liệu cục bộ trong `artifacts/vla-cpp-runtime/` gồm `resource-summary.csv`, bốn JSON theo runtime có action và mẫu thô, và log load ban đầu `trt-fp16-direct-load.log`.

Runner nhận bốn tên runtime `torch`, `trt-fp16`, `vla-cpp` và `speed-first`. Chạy riêng từng runtime với đường dẫn output mới. Ví dụ, từ checkout chứa runner và các artifact:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv-phase2/bin/python -s -m scripts.benchmark_vla_cpp vla-cpp \
  --library "$preflight/build/libvla.so" --gguf "$preflight/baseline-6721902.gguf" \
  --repeat 3 --output vla-cpp-runtime.json
```

## Rollout stock ghép cặp

Chạy ba ca Phase 6 trên LIBERO/WSL với mỗi runtime 10 bước solver trên Jetson. Cùng task 0 của từng suite, init và seed ghi trong bảng, hai warm-up, thực thi bốn action mỗi chunk và tối đa 280 bước. SHA-256 của observation đầu khớp giữa ba runtime trong từng ca. Đã xác minh noise theo seed và bước observation ở cả 369 lần replan của chín episode.

| Ca (suite, init, seed) | PyTorch FP16 | TensorRT FP16 | `vla.cpp` |
| --- | --- | --- | --- |
| Object, 0, 43 | Thành công, 155 bước, 83,75 s | Thành công, 142 bước, 29,79 s | Thành công, 132 bước, 34,11 s |
| Object, 1, 44 | Hết bước, 280 bước, 146,30 s | Hết bước, 280 bước, 67,57 s | Hết bước, 280 bước, 74,06 s |
| Spatial, 0, 42 | Thành công, 68 bước, 41,86 s | Thành công, 67 bước, 19,22 s | Thành công, 68 bước, 20,53 s |

Ba runtime đều đạt 2/3 và có cùng kết quả ở từng ca. Thời gian wall gồm mô phỏng, xử lý ảnh, truyền qua SSH và suy luận sau warm-up. Mẫu ba ca này chỉ kiểm tra việc giữ kết quả stock. Speed-first là mốc tài nguyên của bảng trên.

Lượt rollout TensorRT đầu gặp lỗi cấp phát execution context. Lượt sau giải phóng cache CUDA của tiến trình riêng trước khi tạo context và hoàn tất cả ba ca. Đã dừng dịch vụ thử sau khi chạy. Dữ liệu trong `artifacts/vla-cpp-runtime/` gồm `rollout-summary.csv`, video, JSON episode và log từng bước trong các thư mục `closed-*`.

Kết quả ủng hộ việc giữ `vla.cpp` làm phương án khi giới hạn RAM hoặc dung lượng lưu trữ chi phối lựa chọn. TensorRT FP16 và Speed-first có lợi thế về latency và năng lượng ở các cấu hình đã đo.
