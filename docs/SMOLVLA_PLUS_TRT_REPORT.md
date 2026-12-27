# Tối ưu TensorRT 10.3 cho `lerobot/smolvla_libero_plus` và Ma trận lựa chọn đa họ VLA trên Jetson Orin NX 16 GB

Ngày 2026-12-25. Tối ưu độc lập checkpoint `lerobot/smolvla_libero_plus` (`bb424c8a430f`, 450,0M tham số, 16 layer VLM, `expert_width_multiplier=0.75`, SHA-256 `a67a056ab0761afa5f5efef8edd45065cef4494735231b7eeeb8328e71fcfb72`) trực tiếp trên **NVIDIA Jetson Orin NX 16 GB** (`MAXN` mode `0`, TensorRT 10.3, `HF_HUB_OFFLINE=1`), dùng chung đúng bộ **12 input LIBERO validation** và **split calibration tách biệt** của Phase 6/6.5. Sau đó chạy đối chứng vòng kín **100 episode `libero_object` chuẩn** (khớp `initial_sha256` 100/100 với [libero-object-100.json](data/libero-object-100.json)) cùng **36 episode stress suite** qua `TunnelConnection`.

Không chỉnh sửa bất kỳ mã nguồn, test hay artifact nào của Phase 1–9. Pipeline độc lập: [smolvla_plus_trt.py](../scripts/smolvla_plus_trt.py) · Evaluator vòng kín: [eval_smolvla_plus_remote.py](../scripts/eval_smolvla_plus_remote.py).

## 1. Thử nghiệm xử lý `empty_cameras=2` (`probe`)

Khác với `HuggingFaceVLA/smolvla_libero` (605M, 2 camera thật), `smolvla_libero_plus` khai báo thêm `empty_camera_0` và `empty_camera_1` (tensor hằng `-1`, `img_mask=False`), đẩy số lượt gọi Vision lên **4** và chiều dài prefix từ **177 → 305 token**. Trước khi export ONNX, cả ba hướng được kiểm chứng ghép cặp trên 12 input validation ở PyTorch FP16 (10 bước khử nhiễu):

| Phương án | Ảnh / Prefix | Mean latency (ms/chunk) | Chunk MAE max | Chunk max abs | Quyết định |
| --- | :---: | ---: | ---: | ---: | --- |
| `full` (`empty_cameras=2`) | 4 / 305 | 917,04 | 0,00000 | 0,0000 | Mốc kiểm soát |
| `pruned` (`empty_cameras=0`) | 2 / 177 | 816,37 | 0,00016 | 0,00126 | Không chọn (`max_abs > 1e-3`) |
| **`cached_empty` (`empty_cameras=2`, cache embedding camera rỗng)** | **4 / 305 (2 Vision thật)** | **797,93** | **0,00000** | **0,0000** | **Chọn (sai số 0 tuyệt đối)** |

Do đó toàn bộ engine TensorRT giữ nguyên `empty_cameras=2` (`prefix_length=305`) và bật `--cache-empty-cameras` để bỏ qua 2 lượt Vision dư thừa mà **không gây bất kỳ sai khác số học nào**.

## 2. Build engine TensorRT 10.3 & xác minh INT8 native

- `trt-fp16` (strongly-typed, opset 19, `workspace=512 MiB`): `vision.plan` **197,8 MB** (scratch 16,8 MB), `prefix.plan` **300,8 MB** (scratch 99,2 MB), `expert.plan` **201,4 MB** (scratch 30,0 MB) → tổng engine **700,0 MB**.
- `trt-selective` (Q/DQ W8A8 có chọn lọc chỉ trên MLP tuyến tính của action expert, calibrate trên split tách biệt của Phase 6): `expert.plan` **134,2 MB** (**−33,4%** so với FP16, scratch 32,8 MB), dùng lại `vision.plan` và `prefix.plan` FP16 → tổng engine **632,8 MB**.
- Kiểm tra inspector [selective-expert.layers.json](../artifacts/smolvla-plus/jetson/selective-expert.layers.json): yêu cầu đủ **48/48** lớp Q/DQ MLP (16 layer × 3 chiếu tuyến tính); TensorRT 10.3 sinh **427 layer**, trong đó **64 layer** dùng tactic **INT8 native** (Myelin fused).

## 3. Ma trận benchmark trên Jetson Orin NX 16 GB (`MAXN` mode `0`)

Mỗi dòng đo **36 chunk** (12 input validation × 3 lặp, 2 warm-up, `tegrastats` 100 ms). Drift so trực tiếp với mốc `torch-fp16` (10 bước, `empty_cameras=2`). Độ phủ mẫu `VDD_IN` đạt `95,6%–99,4%`.

| Cấu hình (`smolvla_libero_plus` 450M) | Steps | Mean (ms) | p95 (ms) | Speedup vs eager | Chunk MAE | Max abs | Điện năng (J/chunk) | Deployable (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `torch-fp16` (eager, kiểm soát) | 10 | 910,93 | 920,59 | 1,00× | 0,00000 | 0,0000 | 13,28 | 0,912 |
| `torch-static-cached` (`Flow` + cache) | 10 | 800,97 | 835,32 | 1,14× | **0,00000** | **0,0000** | 10,85 | 0,912 |
| `trt-fp16-nocache` (không cache camera rỗng) | 10 | 247,75 | 248,95 | 3,68× | 0,00040 | 0,0054 | 5,11 | 1,612 |
| `trt-fp16` (cache camera rỗng) | 10 | 178,92 | 180,61 | 5,09× | 0,00040 | 0,0054 | 3,61 | 1,612 |
| `trt-selective` (W8A8 MLP + cache) | 10 | 169,88 | 171,28 | 5,36× | 0,00146 | 0,0127 | 3,39 | 1,544 |
| `trt-fp16-graph-10` (+ CUDA Graph expert) | 10 | 154,36 | 155,15 | 5,90× | 0,00040 | 0,0054 | 3,26 | 1,612 |
| `trt-selective-graph-10` (+ CUDA Graph expert) | 10 | 149,70 | 150,78 | 6,08× | 0,00146 | 0,0127 | 3,19 | 1,544 |
| `trt-fp16-graph-5` (+ CUDA Graph, 5 bước) | 5 | 128,76 | 129,91 | 7,07× | 0,00528 | 1,5006 | 2,74 | 1,612 |
| **`trt-selective-graph-5` (Speed-first)** | **5** | **125,93** | **126,74** | **7,23×** | **0,00569** | 1,2684 | **2,67** | **1,544** |

- Riêng `--cache-empty-cameras` cắt **−68,83 ms/chunk (−27,8%)** và **−1,50 J/chunk** trên `trt-fp16` với sai số **0,0**.
- Đo tách pha `--memory-stages` (`tegrastats` 50 ms, `repeat=1`):

| Cấu hình | RAM idle (MiB) | RAM steady (MiB) | Δ RAM board (MiB) | PyTorch CUDA alloc / reserved (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `torch-fp16` | 2.993 | 3.879 | **+886** | 881,0 / 1.318,0 |
| `trt-fp16-graph-5` | 2.856 | 4.404 | +1.548 | 887,3 / 946,0 |
| **`trt-selective-graph-5`** | 3.009 | 4.350 | **+1.341** | **887,3 / 946,0** |

## 4. Kết quả vòng kín LIBERO-Object đối chứng Jetson thật

Cấu hình phục vụ: `trt-selective-cached-empty-graph-expert` (`denoising_steps=5`, `nvpmodel` mode `0`, `smolvla_plus_trt.py serve`). Độ trễ inference trung bình phía server trong suốt rollout đạt **126,81 ms/chunk** (khớp benchmark cô lập `125,93 ms`).

### 4.1. Bộ chuẩn 100 episode `libero_object` (`horizon=10`, `step_cap=280`, khớp `initial_sha256` 100/100)

| Task | `SmolVLA 605M` PyTorch (RTX 4050, 10st) | `SmolVLA 605M` Speed-first (Orin NX, 5st) | **`SmolVLA-Plus 450M` Speed-first (Orin NX, 5st)** |
| :---: | ---: | ---: | ---: |
| 0 | 9/10 | 9/10 | **10/10** |
| 1 | 10/10 | 10/10 | **10/10** |
| 2 | 9/10 | 8/10 | **10/10** |
| 3 | 9/10 | 9/10 | **10/10** |
| 4 | 10/10 | 10/10 | **10/10** |
| 5 | 5/10 | 10/10 | **10/10** |
| 6 | 10/10 | 10/10 | **10/10** |
| 7 | 10/10 | 9/10 | **10/10** |
| 8 | 10/10 | 10/10 | **10/10** |
| 9 | 9/10 | 9/10 | **10/10** |
| **Tổng** | **91/100** | **94/100** | **100/100** |

### 4.2. Bộ stress 36 episode (`horizon=5`, ghép cặp với [báo cáo đối chứng](ALT_CHECKPOINTS_PILOT.md))

| Phiên bản `smolvla_libero_plus` | S2 gốc (`/3`) | S2 đổi (`/12`) | S0 gốc (`/2`) | S0 đổi (`/10`) | Free-form gốc (`/3`) | Free-form đổi (`/6`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager BF16 (RTX 4050, 10st, `h=10`) | `3/3` | `0/12` | `2/2` | `2/10` | `1/3` | `0/6` |
| **`trt-selective-graph-5` (Orin NX, 5st, `h=5`)** | **`3/3`** | `0/12` | **`2/2`** | **`2/10`** | `0/3` | `0/6` |

### 4.3. Tổng quát hóa đa bộ nhiệm vụ LIBERO (4 suite / 40 task / 180 episode trên cùng engine `125,9 ms`)

Dùng **đúng cùng một bộ engine** `trt-selective-graph-5` (`1,544 GB`, không train lại, không build lại) đánh giá thêm trên 3 bộ nhiệm vụ chưa từng tối ưu riêng (`horizon=10`, `step_cap` mặc định của từng suite, `seed = 42 + state`, độ trễ inference phía Jetson trung bình **`126,46 ms/chunk`**):

| Suite | Số task × số state | Đạt / Tổng | Tỷ lệ | Số bước TB | Ghi chú các ca trượt |
| --- | :---: | ---: | ---: | ---: | --- |
| `libero_object` | 10 × 10 | **100 / 100** | **100,0%** | — | Không có |
| `libero_spatial` | 10 × 3 | **29 / 30** | **96,7%** | 110,4 | `t=5, s=1` (280/280): *"pick up the black bowl on the ramekin and place it on the plate"* |
| `libero_goal` | 10 × 3 | **30 / 30** | **100,0%** | 107,6 | Không có |
| `libero_10` (LIBERO-Long) | 10 × 2 | **18 / 20** | **90,0%** | 268,6 | `t=4, s=1` (520/520): *"put the white mug on the left plate and put the yellow and white mug on the right plate"*; `t=8, s=1` (520/520): *"put both moka pots on the stove"* |
| **Tổng cộng** | **40 task** | **177 / 180** | **98,3%** | — | Toàn bộ 3 ca trượt đều là timeout trên 1 state (các state còn lại của cùng task đều PASS) |

Dữ liệu gốc: [multisuite-trt-selective-graph-5.json](../artifacts/smolvla-plus/eval/multisuite-trt-selective-graph-5.json).

## 5. Câu chuyện đa họ VLA: Ma trận quyết định 4 tiêu chí trên Jetson Orin NX 16 GB

Dựa trên bốn tiêu chí kỹ thuật cụ thể cho bài toán điều khiển cánh tay Panda trong mô phỏng LIBERO-Object trên biên (**tốc độ suy luận**, **RAM/VRAM**, **dung lượng triển khai**, **độ chính xác chuẩn & đổi vật**), bốn họ mô hình đã đo tạo thành biên lựa chọn rõ ràng:

| Họ mô hình & cấu hình triển khai | Tốc độ suy luận (`ms/chunk`) | RAM / GPU memory | Dung lượng đĩa | Điện năng (`J/chunk`) | `libero_object` chuẩn | S2 gốc / Free-form gốc | S0 đổi vật (`/10`) | Vai trò kỹ thuật phù hợp |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| **`SmolVLA-Plus 450M` Lean TRT `b2-vis-sq`** (Orin NX, 5st, Vision SQ W8A8) | **`94,6 ms`** (p95 `94,8`, live `93,9`) | **`VmRSS 1.946 MiB`** (`25,5 MiB` CUDA alloc) | **`0,653 GB`** (engine `555 MB` + `98 MB`) | **`2,10 J`** | **`100/100`** (`129/130` 4 suite) | — | — | **Đỉnh Pareto mới trên edge (< 100 ms, 99,2% đa suite)** |
| `SmolVLA-Plus 450M` Lean TRT Selective-Graph-5 (Orin NX, 5st) | `117,8 ms` (p95 `118,6`) | `+611 MiB` RAM (`28,3 MiB` CUDA alloc) | `0,731 GB` (engine `633 MB` + `98 MB`) | `2,57 J` | `100/100`\* (`20/20` Lean) | `3/3` / `0/3` | `2/10` | Mốc Vision FP16 bit-exact (`mae = 1,10e-9`) |
| `SmolVLA-Plus 450M` TRT Selective-Graph-5 (full wrapper) | `125,9 ms` (p95 `126,7`) | `+1.341 MiB` RAM (`946 MiB` CUDA res) | `1,54 GB` (`907 MB` + `633 MB`) | `2,67 J` | `100/100` (`177/180` 4 suite) | `3/3` / `0/3` | `2/10` | Mốc TRT trước khi bỏ PyTorch weights trùng |
| `SmolVLA-Plus 450M` TRT Selective-Graph-10 (Orin NX, 10st) | `149,7 ms` (p95 `150,8`) | ~`+1.341 MiB` RAM | `1,54 GB` | `3,19 J` | — (MAE `0,00146`) | — | — | Điểm cân bằng giữ đủ 10 bước flow |
| `SmolVLA 605M` Speed-first TRT (Orin NX, 5st) | `146,7 ms` (p95 `147,6`) | `+2.262 MiB`\* RAM (`2,24 GiB` CUDA) | `2,19 GB` (engine `963 MB`) | `2,85 J` | `94/100` | `2/3` / `0/3` (eager) | `0–1/10` | Mốc baseline Phase 6.5 (bị thay thế hoàn toàn bởi bản 450M) |
| `SmolVLA 605M` `vla.cpp` (Orin NX, 10st) | `315,3 ms` (p95 `319,4`) | **`+1.331 MiB` RAM** | **`1,13 GB`** | `7,39 J` | — (3/3 stock) | — | `1/10` | Ưu tiên dung lượng file tối thiểu & runtime C++ không cần PyTorch/TRT |
| `SmolVLA 605M` FullFT v3 (RTX 4050 eager) | — | ~`1,5 GiB` | `1,51 GB` | — | — | **`3/3` / `3/3`** | `2/10` | Khi cần bền diễn đạt prompt tự do cho vật chuẩn |
| `VLA-Adapter-Pro 1.47B` (RTX 4050 eager, `h=8`) | `152,5 ms` (4050 eager) | `3.629 MiB` CUDA | `2,94 GB` | — | — (`99,6%` paper) | **`3/3` / `3/3`** | `2/10` | Chậm triển khai hơn do stack phụ thuộc cũ riêng (`transformers 4.40.1`); vẫn `0/12` đổi vật S2 |
| `π0.5-LIBERO 3B` `Q8_0` (`vla.cpp`, Orin NX) | `739,3 ms` (p95 `783,1`) | `+2.826 MiB` RAM (`3,31 GiB` GPU) | `6,76 GB` | `15,33 J` | — (`2/2` S0) | — | **`4/10`** | Đổi vật S0 tốt nhất nhưng chậm **5,9×** và tốn **5,7×** điện năng |
| `π0.5-LIBERO 3B` `Q4_0` (`vla.cpp`, Orin NX) | `749,3 ms` (p95 `785,6`) | `+1.844 MiB` RAM (`2,39 GiB` GPU) | `5,77 GB` | `15,53 J` | — (`1/2` S0) | — | **`4/10`** | Cắt giảm bộ nhớ mạnh cho `π0.5` nhưng giữ nguyên nút thắt độ trễ ~750 ms |

*\*Lưu ý ghép cặp bộ nhớ: `+2.262 MiB` đo ở boot sạch trong [báo cáo runtime `vla.cpp`](VLA_CPP_RUNTIME_REPORT.md) (so sánh trực tiếp với `+1.341 MiB` ở cùng mức RAM idle ~`3,0 GiB`). Trong Phase 6.5 (`idle` ~`4,2 GiB`), `605M Speed-first` ghi nhận RAM đỉnh steady `7.571 MiB` (`+3.368 MiB`).*

### Kết luận lựa chọn

1. **Cho bài toán triển khai cánh tay Panda trên Jetson Orin NX 16 GB:** **`lerobot/smolvla_libero_plus` (`450M`) với TensorRT 10.3 `trt-selective-graph-5` + `--cache-empty-cameras`** là điểm thắng tuyệt đối so với `SmolVLA 605M Speed-first` trên cả bốn tiêu chí: nhanh hơn **14,1%** (`125,9` vs `146,7 ms`), nhẹ RAM hơn **40,7%** (`+1.341` vs `+2.262 MiB`), nhỏ hơn **29,4%** trên đĩa (`1,54` vs `2,19 GB`), tiết kiệm điện hơn **6,2%** (`2,67` vs `2,85 J/chunk`), và đạt **`100/100`** trên bộ chuẩn `libero_object` (so với `94/100`).
2. **Nếu bài toán bắt buộc đổi mục tiêu *in-scene* bằng ngôn ngữ tự do:** Cả 4 họ model đều cho thấy giới hạn chung của dữ liệu LIBERO end-to-end (`SmolVLA` `0–2/10`, `VLA-Adapter-Pro` `2/10`, `π0.5 Q8_0/Q4_0` `4/10` nhưng đắt gấp **5,9×** thời gian suy luận). Vì vậy trong kiến trúc thực tế trên biên, `SmolVLA-Plus 450M TRT` đảm nhận điều khiển nhanh & chính xác; bài toán đổi vật tùy ý nên được tách lên tầng nhận thức/chọn mục tiêu riêng thay vì phó mặc cho một model VLA end-to-end nặng trên Jetson.
3. **Điểm còn hạn chế cần ghi nhận trung thực:** Trên `scene2_freeform` (câu lệnh tự do chưa từng thấy), bản `trt-selective-graph-5` tụt nhẹ từ `1/3` (eager BF16 10 bước) xuống `0/3`, và chưa đo đủ 100 episode cho `trt-selective-graph-10` hay `VLA-Adapter-Pro` / `π0.5` do khác stack hoặc thời gian chạy.

## 6. Soak test nhiệt, ổn định độ trễ và rò rỉ bộ nhớ (5 phút liên tục, `MAXN` mode `0`)

Chạy liên tục **300,11 giây** (**2.291 chunk** back-to-back, luân phiên 12 input validation, `tegrastats` 100 ms, 2.784 mẫu) với `trt-selective-graph-5` trên Jetson Orin NX 16 GB. *(Lưu ý: `nvpmodel` yêu cầu mật khẩu `sudo` tương tác nên không chuyển sang `15W`/`25W` tự động; giữ nguyên `MAXN` mode `0`.)*

| Cửa sổ thời gian | Số chunk | Mean (ms) | p95 (ms) | p99 (ms) | Min / Max (ms) | Chunks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ (`0–300 s`) | 2.291 | **125,99** | **126,97** | **127,50** | 122,71 / 130,22 | 7,94 |
| `first_60s` | 459 | 125,58 | 126,51 | 126,79 | 122,71 / 128,46 | 7,96 |
| `mid_60s` (`120–180 s`) | 457 | 126,12 | 127,09 | 128,08 | 124,64 / 130,22 | 7,93 |
| `last_60s` (`240–300 s`) | 458 | 126,16 | 127,02 | 127,73 | 124,69 / 128,74 | 7,93 |

- **Độ lệch nhiệt (thermal drift):** `last_60s − first_60s` = **`+0,58 ms` mean (`+0,46%`)**, **`+0,51 ms` p95** — **không có dấu hiệu thermal throttling**.
- **Nhiệt độ & công suất:** GPU **`53,5 → 64,9 °C` TB → `68,0 °C` đỉnh**; CPU **`53,6 → 64,9 °C` TB → `68,0 °C` đỉnh**; `VDD_IN` TB **`21,09 W`** (`18,91–21,53 W`), **`2,76 J/chunk`** (độ phủ nội suy **`99,95%`**).
- **Kiểm tra rò rỉ bộ nhớ (`0 s → 300,1 s`):** PyTorch CUDA allocated **`887,28 → 887,28 MiB` (`+0,00`)**, CUDA reserved **`946,00 → 946,00 MiB` (`+0,00`)**, `VmRSS` `3.446,93 → 3.449,12 MiB` (**`+2,19 MiB`**), peak RAM toàn board `4.352 → 4.116 MiB` (**`−236 MiB`**).

Dữ liệu gốc: [soak.json](../artifacts/smolvla-plus/jetson/soak-sel-g5/soak.json) · [soak_chunks.csv](../artifacts/smolvla-plus/jetson/soak-sel-g5/soak_chunks.csv).

## 7. Tối ưu Standalone Lean TRT Runtime (loại bỏ `model.safetensors` & `lerobot`/`transformers`)

Ở bản TRT ban đầu (`1,544 GB`), runtime vẫn nạp kèm toàn bộ `model.safetensors` (`906,7 MB`) vào PyTorch GPU (`887 MiB` CUDA) và import cả `lerobot` + `transformers` dù `vision`, `prefix`, `expert` đều đã chạy bằng 3 file `.plan` TensorRT. [smolvla_plus_lean.py](../scripts/smolvla_plus_lean.py) đóng gói riêng một bundle **độc lập hoàn toàn** chỉ gồm `lean_weights.safetensors` (`94,68 MB`: `embed_tokens` FP16 + `state_proj` + normalizer stats), `tokenizer.json` (`3,55 MB`) và 3 engine `.plan` (`632,76 MB`), dùng `tokenizers` (Rust) và pure `torch` không import `lerobot`/`transformers`.

- **Kiểm chứng sai số (`verify.json`, 12 input validation vs full TRT):** **`chunk_mae_mean = 1,10e-9`**, **`chunk_mae_max = 1,80e-9`**, **`chunk_max_abs = 1,49e-8`** (**khớp bit-exact ở giới hạn FP32** sau khi chuyển `.div_(255)` về CPU giống `prepare()` gốc; trước đó `.div_(255)` trên GPU lệch 1 ULP FP16 `6,1e-5` ở ảnh đầu).

| Chỉ số (Jetson Orin NX 16 GB, `MAXN` mode `0`) | Full Wrapper (`trt-selective-graph-5`) | **Lean TRT (`lean-selective-graph-5`)** | Cải thiện |
| --- | ---: | ---: | ---: |
| **Dung lượng triển khai trên đĩa** | `1.544,4 MB` (`1,544 GB`) | **`731,0 MB` (`0,731 GB`)** | **`−52,7%`** *(nhỏ hơn cả `906,7 MB` gốc!)* |
| **Δ RAM board (`idle → steady`)** | `+1.341 MiB` (`3.009 → 4.350`) | **`+611 MiB`** (`3.024 → 3.635`) | **`−54,4%` (`−730 MiB`)** |
| **Process `VmRSS`** | `3.446,9 MiB` | **`1.975,2 MiB`** | **`−42,7%` (`−1.472 MiB`)** |
| **PyTorch CUDA alloc / reserved** | `887,3 / 946,0 MiB` | **`28,3 / 40,0 MiB`** | **`−96,8%` / `−95,8%`** |
| **Độ trễ suy luận (36 chunk)** | `125,93 ms` (p95 `126,74`) | **`117,79 ms`** (p95 **`118,63`**) | **`−6,5%` (`7,73×` vs eager `910,93 ms`)** |
| **Điện năng (`tegrastats`, 100 ms)** | `2,67 J/chunk` | **`2,57 J/chunk`** | **`−3,6%` (`−80,6%` vs eager `13,28 J`)** |
| **Khởi động (`serve` / warm cache)** | ~`10–15 s` | **`3,57 s`** (`1,77 s` warm) | **`~3–4×` nhanh hơn** |
| **`lerobot` / `transformers` imported** | `True` / `True` | **`False` / `False`** | **Bỏ toàn bộ thư viện ML nặng** |
| **Kiểm chứng vòng kín live Jetson** | `177/180` (4 suite, `126,46 ms`) | **`20/20`** (`object 10/10`, `goal 10/10`, **`117,59 ms`**) | **100% tương đương** |

*\*Ghi chú bảng đa họ (mục 5): kết quả `100/100` `libero_object` đo trên full TRT wrapper có sai số **`1,10e-9`** so với Lean TRT; riêng Lean TRT đã kiểm chứng trực tiếp **`20/20`** (`libero_object` 10 task + `libero_goal` 10 task).*

Dữ liệu gốc: [lean_manifest.json](../artifacts/smolvla-plus/jetson/lean/lean_manifest.json) · [verify.json](../artifacts/smolvla-plus/jetson/lean/verify.json) · [timing/benchmark.json](../artifacts/smolvla-plus/jetson/lean/timing/benchmark.json) · [memory/benchmark.json](../artifacts/smolvla-plus/jetson/lean/memory/benchmark.json) · [multisuite-lean-selective-graph-5.json](../artifacts/smolvla-plus/eval/multisuite-lean-selective-graph-5.json).

## 8. Profile điểm nghẽn & tối ưu sâu `Vision SmoothQuant W8A8` (`94,60 ms`, `0,653 GB`, `129/130`)

Pipeline [smolvla_plus_step2.py](../scripts/smolvla_plus_step2.py) đo breakdown bằng CUDA Event trong `lean-selective-graph-5` (`116,95 ms` GPU), calibrate activation theo từng kênh trên split tách biệt của Phase 6, export `vision_b2` (`[2, 3, 512, 512]`), và so sánh đối chứng **Outlier-Skip W8A8** (`absmax ≤ 50`) với **SmoothQuant W8A8** (`α = 0,5`) trên cả `vision_b2` lẫn `prefix`.

### 8.1. Breakdown CUDA Event (`lean-selective-graph-5`, 36 chunk, `MAXN`)

| Nhánh | Mean (ms) | p95 (ms) | Tỷ trọng GPU |
| --- | ---: | ---: | ---: |
| `vision_cam0` (FP16) | 35,02 | 36,03 | **29,9%** |
| `vision_cam1` (FP16) | 34,76 | 35,60 | **29,7%** |
| `prefix_prep` | 0,18 | 0,19 | 0,2% |
| `prefix_trt` (FP16) | 23,24 | 23,31 | 19,9% |
| `expert_graph_5st` (W8A8) | 23,71 | 23,74 | 20,3% |
| **Tổng GPU** (`total_gpu`) | **116,95** | **118,30** | **100,0%** |

`vision` chiếm tới **59,6% (`69,77 ms`)**. Dữ liệu calibration cho thấy phân bố outlier rất cô đặc: `prefix` (`112` layer) chỉ có đúng **2** layer vượt ngưỡng `50` (`layers.3.mlp.down_proj = 452,5`, `layers.13.mlp.down_proj = 67,6`), còn `vision` (`72` layer) chỉ vượt `80` ở `encoder.layers.10..11` (đỉnh `113,1`).

### 8.2. Kết quả build engine TensorRT 10.3 & ma trận ablation 7 cấu hình

- `vision_b2.plan` (FP16): `197,59 MB` (`0` INT8) · `vision_b2_w8_skip.plan` (`69/73`): `124,14 MB` (`92/143` INT8) · `vision_b2_w8_sq.plan` (SmoothQuant `72/73`): **`120,25 MB` (`108/166` INT8)**.
- `prefix_w8_skip.plan` (`105/107`): `163,75 MB` (`166/341` INT8) · `prefix_w8_sq.plan` (SmoothQuant `107/107`): **`158,97 MB` (`153/341` INT8)**.

| Cấu hình (`vision_batch=2`, 36 chunk, `MAXN`) | Dung lượng (MB) | Mean (ms) | p95 (ms) | Điện năng (J/chunk) | `MAE vs lean` | `MAE vs torch 10st` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lean-selective-graph-5` (mốc Bước 1, `b1`) | 731,00 | 117,79 | 118,63 | 2,573 | 0,00000 | 0,00569 |
| `b2-fp16` (chỉ gộp batch 2 FP16) | 730,82 | 118,47 | 120,01 | 2,680 | 0,00242 | 0,00569 |
| `b2-pfx-skip` (chỉ Prefix outlier-skip W8A8) | 593,81 | 117,61 | 118,38 | 2,607 | 0,01565 | 0,01597 |
| `b2-pfx-sq` (chỉ Prefix SmoothQuant W8A8) | 589,03 | 118,34 | 120,26 | 2,613 | 0,02145 | 0,02154 |
| `b2-vis-skip` (Vision outlier-skip W8A8) | 657,36 | **94,42** | 95,09 | 2,096 | 0,01154 | 0,01284 |
| **`b2-vis-sq` (Vision SmoothQuant W8A8 — chọn)** | **653,47** | **94,60** | **94,78** | **2,098** | **0,00685** | **0,00910** |
| `b2-all-skip` (Vision + Prefix skip) | 520,36 | 94,68 | 96,78 | 2,072 | 0,01949 | 0,01995 |
| `b2-all-sq` (Vision + Prefix SmoothQuant) | **511,69** | **93,48** | **93,62** | **2,027** | 0,02282 | 0,02320 |

- **Hai phát hiện định lượng chính:**
  1. Trên Orin NX, **`vision_b2` bị giới hạn tính toán (compute-bound)** nên INT8 IMMA cắt mạnh **`−23,2 ms` (`−19,7%` toàn mạng)**; ngược lại **`prefix` (`seq=305`) bị giới hạn băng thông** nên W8A8 giảm `137 MB` nhưng hầu như không giảm độ trễ (`~0,9 ms`).
  2. **SmoothQuant (`α=0,5`) cắt 40,6% sai số** của Vision W8A8 so với Outlier-Skip (`0,01154 → 0,00685` MAE vs lean) mà giữ nguyên tốc độ (`94,60` vs `94,42 ms`).
- **Bộ nhớ `--memory-stages`:**
  - **`b2-vis-sq`:** `idle 1.876 → steady 2.685 MiB` (`+809 MiB`), **`VmRSS = 1.946,2 MiB`**, PyTorch CUDA **`25,5 / 40,0 MiB`**, `cold_load = 3,59 s` khi khởi động server.
  - `b2-all-sq`: `idle 2.036 → steady 2.727 MiB` (`+691 MiB`), `VmRSS = 1.854,0 MiB`, CUDA `25,5 / 40,0 MiB`, `cold_load = 1,85 s`.

### 8.3. Kiểm chứng vòng kín `b2-vis-sq` trên Jetson thật (`129/130`, `99,2%`)

| Suite | Đạt / Tổng | Tỷ lệ | Số bước TB | Latency server TB | Ghi chú |
| --- | ---: | ---: | ---: | ---: | --- |
| `libero_object` (chuẩn 10×10) | **100 / 100** | **100,0%** | — | **93,85 ms** | Khớp `initial_sha256` 100/100 |
| `libero_spatial` (10×1) | **10 / 10** | **100,0%** | 103,4 | — | Không có ca trượt |
| `libero_goal` (10×1) | **9 / 10** | **90,0%** | 120,0 | — | `t=3, s=0` (`300/300`): *"open the top drawer and put the bowl inside"* |
| `libero_10` (Long, 10×1) | **10 / 10** | **100,0%** | 249,8 | — | Không có ca trượt |
| **Tổng cộng** | **129 / 130** | **99,2%** | — | **93,85–93,86 ms** | **Nhanh gấp 9,63× so với PyTorch FP16 eager (`910,93 ms`)** |

Dữ liệu gốc: [profile-lean.json](../artifacts/smolvla-plus/jetson/step2/profile-lean.json) · [step2/bench](../artifacts/smolvla-plus/jetson/step2/bench/) · [libero-object-100-b2-vis-sq.json](../artifacts/smolvla-plus/eval/libero-object-100-b2-vis-sq.json) · [multisuite-b2-vis-sq.json](../artifacts/smolvla-plus/eval/multisuite-b2-vis-sq.json).

## 9. Điều khiển bất đồng bộ & làm mượt chuyển chunk (`Async Overlap + Action Blending`)

[eval_async_control.py](../scripts/eval_async_control.py) kiểm chứng **120 episode ghép cặp** (`40 task × 3 chế độ` trên đủ 4 suite `object`, `spatial`, `goal`, `libero_10`, `state=0`, `seed=42`, `H=10`, khớp `initial_sha256` **120/120**, `SHA_MISMATCHES = 0`) trực tiếp qua server Jetson **`b2-vis-sq`** (`MAXN` mode `0`):

- **`sync` (`L=0, B=0`):** đợi đồng bộ tại mỗi biên chunk (`step = 0, 10, 20, ...`); deadline `20 Hz` là **`50 ms`**.
- **`async-l3` (`L=3, B=0`):** gửi prefetch nền tại `step = kH - 3` (`150 ms` trước biên ở `20 Hz`), tiêu thụ action căn chỉnh thời gian `C_new[3 + j]` (không trễ pha); deadline async là **`150 ms`**.
- **`async-l3-blend` (`L=3, B=4`):** thêm làm mượt tuyến tính `4` bước đầu biên trên **6 bậc EEF (`0..5`)** với trọng số `w ∈ {0,2; 0,4; 0,6; 0,8}`, giữ nguyên gripper (`dim 6`) sắc nét.

| Chế độ (`40` task, `H=10`) | Đạt (`/40`) | `object` / `spatial` / `goal` / `10` | `boundary_jump` L2 (mean / p95 / max) | Tỷ lệ jump / interior | `jerk` L2 (mean / p95) | Jetson `server_ms` (mean / p95) | Deadline miss `20 Hz` | Stall mean / max |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sync` (`L=0, B=0`) | **39/40** (97,5%) | 10 / 10 / 9 / 10 | 0,1462 / 0,3522 / 0,7620 | 2,045× | 0,0770 / 0,2026 | 99,42 / 99,95 ms | 582/582 (**100,0%**) | 49,42 / 56,46 ms |
| **`async-l3` (`L=3, B=0`)** | **39/40** (97,5%) | 10 / 10 / 9 / 10 | 0,1399 / 0,3621 / 0,9604 | 1,944× | 0,0732 / 0,1892 | 99,39 / 99,99 ms | **0/589 (0,0%)** | **0,0 / 0,0 ms** |
| **`async-l3-blend` (`L=3, B=4`)** | 37/40 (92,5%) | 10 / 10 / 9 / 8 | **0,0739 / 0,2019 / 0,3518** (−49,5%) | **0,999×** | **0,0586 / 0,1441** (−23,9%) | 99,42 / 99,99 ms | **0/635 (0,0%)** | **0,0 / 0,0 ms** |

- **Ba kết luận kỹ thuật điều khiển rõ ràng:**
  1. **Xóa 100% stall `20 Hz`:** Nhờ latency server chỉ `~99,4 ms` (`inf ~94,1 ms` + prep/post `~5,3 ms`), prefetch `L=3` (`150 ms`) đưa deadline miss từ **`582/582` (100%)** về **`0/1.224` (0,0%)** ở cả hai chế độ async (`0,0 ms` stall tối đa).
  2. **Làm mượt biên tuyệt đối:** `async-l3-blend` kéo `boundary_jump` từ `0,1462 → 0,0739` (**−49,5%** mean, **−53,8%** max), đưa tỷ lệ `jump/interior` từ `2,045×` về đúng **`0,999×`** (bằng chuyển động trơn trong chunk), và giảm `jerk` **`−23,9%` mean / `−28,9%` p95**.
  3. **Đánh đổi trung thực:** `B=4` khiến số bước TB tăng `151,2 → 164,6` và trượt thêm 2 task dài hạn `libero_10` (`t=3` đóng ngăn kéo và `t=8` đặt 2 ấm moka). Trên hệ thực tế, **`async-l3` (`39/40`, 0% stall)** là lựa chọn an toàn nhất cho tác vụ đa bước chính xác cao; có thể bật blending nhẹ hơn (`B=2`) khi ưu tiên độ êm cơ khí.

Các ca trượt cụ thể: `sync` (`libero_goal t=3`); `async-l3` (`libero_goal t=6`); `async-l3-blend` (`libero_goal t=6`, `libero_10 t=3`, `libero_10 t=8`). Dữ liệu gốc: [async-control-b2-vis-sq.json](../artifacts/smolvla-plus/eval/async-control-b2-vis-sq.json).

## 10. Độ bền thị giác ngoài phân phối (`Visual OOD Robustness`, 50 episode trên `b2-vis-sq`)

[eval_ood_robustness.py](../scripts/eval_ood_robustness.py) kiểm tra độ bền của **Vision SmoothQuant W8A8 (`b2-vis-sq`)** trên **10 task** (`libero_object 0..4` + `libero_spatial 0..4`, `state=0`, `seed=42`, `H=10`) × **5 điều kiện nhiễu RGB** tất định = **50 episode** trên Jetson Orin NX thật (`MAXN` mode `0`, độ trễ inference ổn định `~93,9–94,6 ms`):

| Điều kiện ảnh đầu vào | Mô tả | `libero_object` | `libero_spatial` | Tổng đạt | Số bước TB |
| --- | --- | ---: | ---: | ---: | ---: |
| `clean` | Ảnh gốc | 5/5 | 5/5 | **10/10 (100,0%)** | 116,5 |
| `dark_0.65` | Giảm sáng `−35%` | 5/5 | 5/5 | **10/10 (100,0%)** | 115,8 |
| `bright_1.35` | Tăng sáng / lóa `+35%` | 5/5 | 5/5 | **10/10 (100,0%)** | 117,5 |
| `noise_s10` | Nhiễu Gaussian `σ = 10/255` | 5/5 | 5/5 | **10/10 (100,0%)** | 115,9 |
| `shift_8px` | Lệch camera `8 px` (edge-pad) | 5/5 | 5/5 | **10/10 (100,0%)** | 116,8 |
| **Tổng cộng** | **5 điều kiện × 10 task** | **25/25** | **25/25** | **50/50 (100,0%)** | — |

Kết quả này xác nhận cả dữ liệu đa dạng của `libero_plus` lẫn **SmoothQuant W8A8** trên nhánh Vision giữ nguyên độ bền tuyệt đối trước thay đổi ánh sáng, nhiễu cảm biến và sai lệch lắp đặt camera nhỏ. *(Ghi chú phạm vi: bài test dùng `state=0` trên 10 task đầu; chưa bao gồm che khuất vật nặng hoặc đổi nền/bố cục lớn.)*

Tóm tắt dữ liệu công khai (không đường dẫn cá nhân): [smolvla-plus-summary.json](data/smolvla-plus-summary.json). Dữ liệu gốc: [ood-robustness-b2-vis-sq.json](../artifacts/smolvla-plus/eval/ood-robustness-b2-vis-sq.json).

## 11. Loại bỏ hoàn toàn PyTorch: Zero-Torch Python (`ctypes`) vs C++/CUDA `libnvinfer` thuần

Dù `lean-selective-graph-5` và `b2-vis-sq` đã gỡ `lerobot` và `transformers`, process Python vẫn nạp `torch` / `libtorch_cuda.so` (~`1,1–1,2 GiB` RSS nền), khiến `VmRSS` chạm `1.946 MiB` và `cold_load` mất `3,59 s`. Để phá trần bộ nhớ này trên **`b2-vis-sq`** (`0,653 GB`), project triển khai và đo đối chứng cả hai hướng **Zero-Torch** trên Jetson Orin NX (`MAXN` mode `0`, 12 input × 3 lượt = 36 chunk, 5 bước khử nhiễu):

- **Cách A — Zero-Torch Python** ([smolvla_plus_zerotorch.py](../scripts/smolvla_plus_zerotorch.py)): gọi trực tiếp `tensorrt` + `ctypes libcudart.so` + `numpy` + `tokenizers` + `safetensors.numpy`, **không import `torch`**, không dùng CUDA Graph.
- **Cách B1 — C++/CUDA thuần** ([smolvla_trt.h](../cpp/smolvla_trt.h), [smolvla_trt.cu](../cpp/smolvla_trt.cu), [smolvla_trt_bench.cpp](../cpp/smolvla_trt_bench.cpp)): biên dịch bằng `nvcc -O3 -std=c++17 -arch=sm_87` với `libnvinfer` 10.3 + `libcudart`, tự đọc `safetensors`, **3 kernel CUDA gộp** (`preprocess_rgb_b2_kernel` bilinear trên GPU, `scale_copy_half_kernel`, `euler_step_{half,float}_kernel`) và **CUDA Graph 5 bước thường trú GPU** (so sánh `graph=0` vs `graph=1`).
- **Cách B2 — Server `libsmolvla_trt.so` + Python Zero-Torch** ([smolvla_plus_cpp_serve.py](../scripts/smolvla_plus_cpp_serve.py)): bọc `libsmolvla_trt.so` qua `ctypes` + `tokenizers` + `HTTPServer` (`torch_imported: false`, `tensorrt_py_imported: false`).

| Runtime (`b2-vis-sq`, 5 bước, `MAXN`) | `torch` | `inf_mean` / `p95` (ms) | `server`/`total` (ms) | Prep + Post (ms) | `cold_load` (s) | `VmRSS` / `VmHWM` (MiB) | `ΔRAM` board (MiB) | Năng lượng (J/chunk) | MAE vs `b2-vis-sq` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch Lean (`b2-vis-sq`) | Có | 94,60 / 94,78 | 99,42 | ~4,8 | 3,59 | 1.946,2 / — | +809 | 2,098 | 0 (ref) |
| **Cách A: Zero-Torch Python** (`graph=0`) | **Không** | 100,31 / 100,53 | 138,67 | 38,24 (CPU NumPy) | 1,79 | 1.238,3 / 1.451,6 | **+383** | 2,497 | 0,00550 |
| **Cách B1: C++ thuần** (`graph=0`) | **Không** | 101,07 / 101,59 | 101,20 | **0,13** (GPU fused) | 1,14 | **1.174,9 / 1.177,9** | — | — | — |
| **Cách B1: C++ thuần** (`graph=1`) | **Không** | 90,57 / 90,69 | 90,70 | **0,13** (GPU fused) | 1,18 | 1.216,7 / 1.219,6 | — | — | — |
| **Cách B2: C++ `.so` Server** (`graph=1`) | **Không** | **90,28 / 90,49** | **90,55** | **0,27** (ctypes + GPU) | **1,14** | 1.264,8 / 1.264,8 | +441 | **1,973** | 0,00598 |

*(So với full TensorRT `trt-selective-graph-5`: `ΔRAM` giảm từ `+1.341 → +383/+441 MiB`, tức **−67,1% đến −71,4%**, năng lượng lần đầu xuống dưới `2,0 J/chunk` còn **`1,973 J`**, và `cold_load` giảm **3,16×** từ `3,59 → 1,14 s`.)*

- **Độ khớp số học (parity):**
  - CUDA Graph 5 bước vs không graph trong C++: **`mae = 0,0`**, **`max = 0,0`** (khớp bit-exact).
  - C++ thuần (`smolvla_trt_cpp_bench`) vs C++ `.so` server (`smolvla_plus_cpp_serve.py`): **`mae = 3,45e-7`**, **`max = 5,00e-6`** (chỉ là sai số làm tròn khi ghi JSON).
  - Drift của Cách A (`0,00550`) và Cách B2 (`0,00598`) so với `b2-vis-sq` PyTorch đến từ khác biệt nhỏ khi resize bilinear RGB (đôi khi làm lật 1 bước gripper quanh ngưỡng `0,0` nên `max_abs ≈ 1,96–2,00`).
- **Nghiệm thu closed-loop live Jetson (20 episode, `H=10`, `MAXN` mode `0`):** server **`b2-vis-sq-cpp-so`** đạt **`20 / 20` (100,0%)** gồm `libero_object` **`10/10`** (`132,4` bước TB) và `libero_goal` **`10/10`** (`107,3` bước TB), độ trễ suy luận live **`90,78 ms/chunk`**, `cold_load = 1,227 s`, xác nhận `torch_imported = false`, `tensorrt_py_imported = false`.
- **Nhận xét triển khai:** Cách A cho thấy gỡ PyTorch đã cắt ~`708 MiB` `VmRSS` ngay, nhưng bị nghẽn `38,09 ms` do resize NumPy trên CPU và thiếu CUDA Graph. Cách B2 (`libsmolvla_trt.so` + GPU fused preprocess + CUDA Graph 5 bước) giải quyết trọn vẹn cả **tốc độ (`90,55 ms` server, `−8,9 ms` vs PyTorch Lean)**, **bộ nhớ (`VmRSS 1.265 MiB`, `ΔRAM +441 MiB`)**, **năng lượng (`1,973 J/chunk`)**, lẫn **thời gian nạp (`1,14 s`)**.

Dữ liệu gốc: [zerotorch/benchmark.json](../artifacts/smolvla-plus/jetson/zerotorch/benchmark.json) · [cpp/cpp_bench.json](../artifacts/smolvla-plus/jetson/cpp/cpp_bench.json) · [cpp/cpp_bench_nograph.json](../artifacts/smolvla-plus/jetson/cpp/cpp_bench_nograph.json) · [cpp/benchmark.json](../artifacts/smolvla-plus/jetson/cpp/benchmark.json) · [multisuite-b2-vis-sq-cpp-so.json](../artifacts/smolvla-plus/eval/multisuite-b2-vis-sq-cpp-so.json).
