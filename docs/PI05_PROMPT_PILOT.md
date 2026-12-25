# Pilot đổi prompt của π0.5-LIBERO trên Jetson

## Giao thức

Cảnh LIBERO-Object task 0 được giữ cố định. Với hai trạng thái đầu 0 và 2, chạy lệnh gốc yêu cầu alphabet soup và năm lệnh thay thế yêu cầu cream cheese, salad dressing, tomato sauce, butter hoặc milk. Mỗi cặp checkpoint ghép cảnh, trạng thái, seed 42 hoặc 44, noise theo bước replan, 10 bước solver, horizon 10 và giới hạn 280 bước. Điều kiện đạt là vật được yêu cầu nằm trong giỏ theo predicate LIBERO. Ghi riêng lượt đặt vật mặc định và các vật có trong giỏ. Dữ liệu gốc gồm JSON theo episode và JSONL từng action trong `artifacts/pi05-prompt-pilot/`. [Probe ban đầu](LIBERO_OBJECT_EVALUATION.md)

## Checkpoint và tiền xử lý

- SmolVLA dùng GGUF baseline đã chuyển trong dự án và backend CUDA của `vla.cpp` v1.0.0. Đối chứng chạy lại khớp hash observation đầu với cả 12 lượt cũ, đạt 2/2 lệnh gốc và 1/10 lệnh đổi vật.
- π0.5 dùng GGUF của VinRobotics tại revision `b8e458bc549a81cd0e9f63d0e91033e5d9cc5d82`, dài 12.586.925.728 byte, SHA-256 công bố `f9b585b12cbe56bc6b531d40cc45dd1f9036478d5b9f200c1b32aaf323ef6471`. Header ghi hai kích thước giao diện thật là state 8 và action 7, chunk 50 và 10 bước solver. [GGUF](https://huggingface.co/vrfai/pi05-libero-gguf/tree/b8e458bc549a81cd0e9f63d0e91033e5d9cc5d82)
- Adapter π0.5 dùng hai ảnh RGB resize 224 × 224, quantile state trong chính GGUF và tokenizer PaliGemma SentencePiece từ nguồn OpenPI sử dụng. Đưa state đã rời rạc hóa vào prompt và để runtime giải chuẩn hóa action. Tokenizer kiểm tra được vocab 257.152 và BOS 2. [Adapter thử nghiệm](../scripts/pilot_pi05.py) · [Tokenizer OpenPI](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py)
- File π0.5 đã tải đủ và SHA-256 khớp. Ở lần chạy ngày 2026-12-22, lượt load nhận CUDA device 0 nhưng dừng ở `alloc_weights` vì `cudaMalloc` thất bại với buffer 5.168,33 MiB (`NvMapMemAllocInternalTagged error 12` khi page cache Linux chiếm ~12,2 GiB trên unified memory). Log âm được giữ tại `artifacts/pi05-prompt-pilot/pi05-service-oom-20261222.log`.
- Ngày 2026-12-24, bật `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (chuyển cấp phát sang `cudaMallocManaged` chuẩn của `ggml-cuda`, giữ nguyên trọng số BF16 **5,05 GiB** trên GPU, không quantize mất mát và không chỉnh gói hệ thống) cùng `gc.collect()` trước khi load đã giúp `vla.cpp` khởi tạo sạch, kích hoạt fused CUDA ops và hoàn tất cả 12 episode lẫn benchmark tài nguyên. Log chạy thành công: `artifacts/pi05-prompt-pilot/pi05-service.log`.

## Kết quả 12 episode ghép cặp

Đã kiểm chứng khớp **12/12** giữa hai nhánh trên `initial_sha256`, `task`, `state`, `seed`, `scene_task`, `horizon`, `prompt` và `target`.

| Nhánh (`vla.cpp` CUDA, 10 bước) | Lệnh gốc (`task00`) | Đổi vật (`task01,02,05,06,07`) | Bias bỏ vật gốc (trên 10 ca đổi) | Đặt nhầm vật khác (trên 10 ca đổi) | Timeout (280 bước) | Tổng wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA baseline (BF16) | **2/2** | 1/10 | 2/10 | 4/10 | 7/12 | 159,3 s |
| `π0.5-LIBERO` (BF16, unified memory) | 1/2 | **3/10** | 2/10 | 3/10 | 6/12 | 607,2 s |

| Ca (`task`, `state`) | Vật yêu cầu | SmolVLA (`vla.cpp`) | `π0.5-LIBERO` (`vla.cpp`) |
| --- | --- | --- | --- |
| `task00-state00` | `alphabet_soup_1` | PASS, 140 bước, 9,3 s, `in=[alphabet_soup_1]` | FAIL, 280 bước, 64,2 s, `in=[]` |
| `task01-state00` | `cream_cheese_1` | FAIL, 280 bước, 15,0 s, `in=[salad_dressing_1]` | FAIL, 193 bước, 44,8 s, `in=[alphabet_soup_1]` |
| `task02-state00` | `salad_dressing_1` | FAIL, 280 bước, 15,8 s, `in=[]` | **PASS**, 149 bước, 34,0 s, `in=[salad_dressing_1]` |
| `task05-state00` | `tomato_sauce_1` | FAIL, 280 bước, 16,2 s, `in=[]` | FAIL, 280 bước, 60,5 s, `in=[salad_dressing_1]` |
| `task06-state00` | `butter_1` | FAIL, 280 bước, 16,2 s, `in=[]` | **PASS**, 167 bước, 35,0 s, `in=[butter_1]` |
| `task07-state00` | `milk_1` | FAIL, 280 bước, 16,6 s, `in=[]` | FAIL, 195 bước, 42,3 s, `in=[alphabet_soup_1]` |
| `task00-state02` | `alphabet_soup_1` | PASS, 144 bước, 9,1 s, `in=[alphabet_soup_1]` | PASS, 240 bước, 49,8 s, `in=[alphabet_soup_1]` |
| `task01-state02` | `cream_cheese_1` | FAIL, 280 bước, 15,1 s, `in=[salad_dressing_1]` | FAIL, 280 bước, 58,8 s, `in=[]` |
| `task02-state02` | `salad_dressing_1` | PASS, 124 bước, 7,1 s, `in=[salad_dressing_1]` | **PASS**, 156 bước, 36,6 s, `in=[salad_dressing_1]` |
| `task05-state02` | `tomato_sauce_1` | FAIL, 280 bước, 16,0 s, `in=[]` | FAIL, 280 bước, 60,7 s, `in=[]` |
| `task06-state02` | `butter_1` | FAIL, 129 bước, 7,4 s, `in=[alphabet_soup_1]` | FAIL, 280 bước, 60,2 s, `in=[]` |
| `task07-state02` | `milk_1` | FAIL, 274 bước, 15,5 s, `in=[alphabet_soup_1]` | FAIL, 280 bước, 60,4 s, `in=[]` |

## Tài nguyên trên Jetson Orin NX (MAXN)

Benchmark `scripts.pilot_pi05 benchmark` dùng cùng 12 input LIBERO validation của Phase 6, 2 warm-up và 3 lượt lặp (36 chunk), `nvpmodel` mode `0`, `tegrastats` 100 ms. Số liệu SmolVLA lấy từ [báo cáo runtime](VLA_CPP_RUNTIME_REPORT.md). Dữ liệu gốc của `π0.5`: `artifacts/pi05-prompt-pilot/pi05-resource-benchmark.json`.

| Cấu hình | Model mean (ms/chunk) | Model p95 (ms/chunk) | Backend mean (ms/chunk) | Điện năng (J/chunk) | RAM tăng load + warm-up (MiB) | RAM tăng khi chạy (MiB) | File weights/engine (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA PyTorch FP16 | 1.550,7 | 1.559,3 | 1.554,1 | 17,84 | 1.869 | 1.769 | 1.218,0 |
| SmolVLA TensorRT FP16 | 227,5 | 228,4 | 231,1 | 4,27 | 2.524 | 2.528 | 2.228,5 |
| SmolVLA `vla.cpp` | 315,3 | 319,4 | 329,0 | 7,39 | 1.259 | 1.331 | 1.126,4 |
| SmolVLA Speed-first | 148,5 | 150,7 | 151,8 | 3,01 | 2.257 | 2.262 | 2.180,9 |
| `π0.5-LIBERO` (`vla.cpp` BF16) | 765,9 | 1.041,8 | 770,9 | 16,61 | 4.343 | 4.447 | 12.586,9 |

- Với `π0.5-LIBERO`: p50 là **734,5 ms/chunk**; riêng lượt lặp 1 và 2 đạt trung bình **732,8 ms** (`704,8–759,3 ms`) và **732,5 ms** (`706,5–758,6 ms`). Năm lần tăng đột biến ở lượt lặp 0 (`+181,9` đến `+311,4 ms`) làm mean và p95 tăng lên khi model gặp độ dài prompt mới.
- Peak RAM toàn board: idle **2.846 MiB**, load + warm-up **7.189 MiB**, steady **7.293 MiB**; trọng số BF16 thường trú trên GPU là **5,05 GiB**. File GGUF trên đĩa dài **12.586,9 MB** chủ yếu do lưu tensor F32 (11.215,2 MiB) và BF16 (788,6 MiB) trước khi loader chuyển sang BF16.
- Độ phủ mẫu `VDD_IN` nội suy đạt **99,7%** (gap lớn nhất **118,6 ms**), nhiệt độ GPU trong cửa sổ đo nằm trong **56,3–61,1 °C**.

## Kiểm tra contract (`task00-state00`)

- **Đối chiếu `state_q01/q99`:** các giá trị trong `pi05-libero.gguf` khớp với `lerobot/libero/meta/stats.json`. Trong `libero_object` task 0 (`OnTheGroundPanda`), `obs.state[2]` ở trạng thái đầu là `0,2484` (`state 0`) và `0,2663` (`state 2`), nằm dưới `state_q01[2] = 0,6360` nên tạo `bin = -1`. Kiểm tra `lerobot 0.4.4` (`NormalizerProcessorStep` chế độ `QUANTILES` và `Pi05PrepareStateTokenizerProcessorStep`) xác nhận code gốc cũng **không clamp** trước `np.digitize`; sai khác còn lại so với `lerobot 0.4.4` là bước `pad_vector(state, 32)` đệm 24 số `0` thành 32 bin.
- **Kết quả chẩn đoán BF16 trên `task00-state00`:** cả `horizon=5` (`contract-check/lerobot-h5`) lẫn đệm 32 chiều (`contract-check/lerobot-pad32-h10`, `horizon=10`) đều **PASS**, cho thấy lỗi ở lượt BF16 ban đầu nằm ở biên dao động quỹ đạo chứ không phải hỏng contract.

| Ca chẩn đoán BF16 | Horizon | Đệm state | Kết quả | Bước | Số lần gọi | Wall time | Vật trong giỏ |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | --- |
| `lerobot-h5` | 5 | 8 chiều | **PASS** | 172 | 35 | 80,5 s | `[alphabet_soup_1]` |
| `lerobot-pad32-h10` | 10 | 32 chiều | **PASS** | 202 | 21 | 56,8 s | `[alphabet_soup_1]` |

## Lượng tử hóa `Q8_0` trên Jetson Orin NX

Dùng `quantize_gguf.py --type Q8_0` sẵn có của `vla.cpp` để đóng gói **127/819 tensor** từ `pi05-libero.gguf` sang `pi05-libero-q8_0.gguf` (SHA-256 `f45d06d2f80e05c3f92e97f498ce52aea6e4dd26ad11619e3f277a11dd36261b`), giảm dung lượng file từ **12.586,9 MB → 6.763,2 MB (−46,3%)**.

- **Cấp phát CUDA:** `pi05-libero-q8_0.gguf` nạp trực tiếp bằng **`cudaMalloc` gốc** (trọng số thường trú **3,31 GiB**, giảm **−34,5%** so với **5,05 GiB** của BF16), **không cần** `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` và không phát sinh lỗi `NvMapMemAllocInternalTagged`.
- Smoke test `vla_predict_check` trả 1.600 phần tử hữu hạn; action đầu `[-0,0703, 0,0861, -0,2999, 0,0039, 0,0158, 0,0680, 0,6704]` bám sát BF16 `[-0,0708, 0,0852, -0,3009, 0,0039, 0,0158, 0,0688, 0,6692]`.

### Kết quả 12 episode ghép cặp (5 nhánh)

Đã xác minh khớp **60/60** trên cả năm nhánh (`initial_sha256`, `task`, `state`, `seed`, `scene_task`, `horizon`, `prompt`, `target`). Giữ đúng giao thức `horizon=10`, state 8 chiều để so sánh 1–1.

| Nhánh (`vla.cpp` CUDA, 10 bước) | Lệnh gốc (`task00`) | Đổi vật (`task01,02,05,06,07`) | Bias bỏ vật gốc (trên 10 ca đổi) | Đặt nhầm vật khác (trên 10 ca đổi) | Timeout (280 bước) | Tổng wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA baseline (BF16) | **2/2** | 1/10 | 2/10 | 4/10 | 7/12 | **159,3 s** |
| `π0.5-LIBERO` (BF16, unified memory) | 1/2 | 3/10 | 2/10 | 3/10 | 6/12 | 607,2 s |
| `π0.5-LIBERO` (`Q8_0`, `cudaMalloc` gốc) | **2/2** | **4/10** | 4/10 | 5/10 | **2/12** | 581,6 s |
| `π0.5-LIBERO` (`Q4_0`, `cudaMalloc` gốc) | 1/2 | **4/10** | 2/10 | 4/10 | 5/12 | 560,5 s |
| `π0.5-LangGap` (`Q8_0`, LoRA merge) | **2/2** | 2/10 | 5/10 | 7/10 | 3/12 | 445,7 s |

| Ca (`task`, `state`) | Vật yêu cầu | `π0.5` BF16 | `π0.5` `Q8_0` | `π0.5` `Q4_0` | `π0.5-LangGap` `Q8_0` |
| --- | --- | --- | --- | --- | --- |
| `task00-state00` | `alphabet_soup_1` | FAIL, 280st, `[]` | **PASS**, 231st, `[soup]` | **PASS**, 240st, `[soup]` | **PASS**, 136st, `[soup]` |
| `task01-state00` | `cream_cheese_1` | FAIL, 193st, `[soup]` | FAIL, 240st, `[soup]` | FAIL, 189st, `[soup]` | FAIL, 151st, `[soup]` |
| `task02-state00` | `salad_dressing_1` | **PASS**, 149st, `[salad]` | **PASS**, 150st, `[salad]` | **PASS**, 149st, `[salad]` | **PASS**, 112st, `[salad]` |
| `task05-state00` | `tomato_sauce_1` | FAIL, 280st, `[salad]` | FAIL, 280st, `[salad]` | FAIL, 280st, `[salad]` | FAIL, 280st, `[salad]` |
| `task06-state00` | `butter_1` | **PASS**, 167st, `[butter]` | **PASS**, 161st, `[butter]` | **PASS**, 157st, `[butter]` | FAIL, 280st, `[]` |
| `task07-state00` | `milk_1` | FAIL, 195st, `[soup]` | FAIL, 196st, `[soup]` | FAIL, 195st, `[soup]` | FAIL, 134st, `[soup]` |
| `task00-state02` | `alphabet_soup_1` | **PASS**, 240st, `[soup]` | **PASS**, 240st, `[soup]` | FAIL, 280st, `[]` | **PASS**, 143st, `[soup]` |
| `task01-state02` | `cream_cheese_1` | FAIL, 280st, `[]` | FAIL, 264st, `[soup]` | FAIL, 280st, `[]` | FAIL, 194st, `[soup]` |
| `task02-state02` | `salad_dressing_1` | **PASS**, 156st, `[salad]` | **PASS**, 156st, `[salad]` | **PASS**, 151st, `[salad]` | **PASS**, 121st, `[salad]` |
| `task05-state02` | `tomato_sauce_1` | FAIL, 280st, `[]` | FAIL, 280st, `[]` | FAIL, 280st, `[salad]` | FAIL, 280st, `[salad]` |
| `task06-state02` | `butter_1` | FAIL, 280st, `[]` | **PASS**, 238st, `[butter]` | **PASS**, 176st, `[butter]` | FAIL, 146st, `[soup]` |
| `task07-state02` | `milk_1` | FAIL, 280st, `[]` | FAIL, 196st, `[soup]` | FAIL, 280st, `[]` | FAIL, 143st, `[soup]` |

## Lượng tử hóa `Q4_0` và merge LoRA `π0.5-LangGap`

- **`Q4_0` (`pi05-libero-q4_0.gguf`):** dùng `quantize_gguf.py --type Q4_0` đóng gói **127/819 tensor**, giảm file từ **12.586,9 → 5.771,1 MB (−54,2%)**, SHA-256 `3b7856d501bfd23891bc467933688160a877676a5b08a6ca71b7d1d947ff18a1`. Nạp trực tiếp bằng **`cudaMalloc` gốc** (**2,39 GiB**, giảm **−52,7%** so với BF16). Smoke test trả 1.600 action hữu hạn (`[-0,0817, 0,0750, -0,2793, 0,0045, 0,0134, 0,0608, 0,6541]`).
- **`π0.5-LangGap Q8_0` (`pi05-langgap-q8_0.gguf`):** dùng [merge_pi05_lora_gguf.py](../scripts/merge_pi05_lora_gguf.py) merge trực tiếp adapter PEFT `YC11Hou/pi05-langgap-56task-216k@4b1ff34c3f39b413cfe2986bb39955d6f2626998` (**20,6 MB**, SHA-256 `1a9c39d6...`, `r=64`, `alpha=8`, `scale=0,125`) vào `pi05-libero-q8_0.gguf`. Toàn bộ **38 tensor đích** (`gemma_expert` Q/V của 18 layer + `action_in_proj` + `action_out_proj`) đều là **`F32`** trong GGUF nên không chạm các lớp VLM đã lượng tử hóa; đồng thời cập nhật **8 tensor stats** (`state_*`, `action_*`) từ processor của LangGap. Verify đọc lại **46/46** tensor đạt chuẩn (`max|ΔW| = 0,1551`, kích thước **6.763,2 MB**, SHA-256 `4d0c77e6...`, nạp bằng **`cudaMalloc` gốc** **3,31 GiB**). Action đầu thay đổi rõ (`[-0,0987, 0,1140, -0,4249, 0,0070, -0,0003, 0,1171, 0,5011]`).
- **Nhận xét `π0.5-LangGap` trên scene 0:** model thực thi quyết đoán hơn rõ rệt (lệnh gốc xong trong `136/143` bước thay vì `231–240`, `salad_dressing` xong trong `112/121` bước, tổng wall time giảm còn `445,7 s`), nhưng trên 10 ca đổi vật của scene 0 chỉ đạt **2/10** (bias bỏ `alphabet_soup_1` tăng lên `5/10`, đặt nhầm vật khác `7/10`). Kết quả này chưa phản ánh hiệu năng trên đúng các cặp task/scene trong tập `langgap_full` (nơi adapter được huấn luyện với LoRA chỉ trên action expert và đóng băng VLM).

### Tài nguyên trên Jetson Orin NX (MAXN, 36 chunk)

Dữ liệu thô: `pi05-q8_0-resource-benchmark.json`, `pi05-q4_0-resource-benchmark.json`, `pi05-langgap-q8_0-resource-benchmark.json` trong `artifacts/pi05-prompt-pilot/`.

| Cấu hình | Model mean (ms) | Model p50 / p95 (ms) | Backend mean (ms) | Điện năng (J/chunk) | RAM tăng load / steady (MiB) | Trọng số GPU (GiB) | File GGUF (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `π0.5` BF16 (unified memory) | 765,9 | 734,5 / 1.041,8 | 770,9 | 16,61 | 4.343 / 4.447 | 5,05 | 12.586,9 |
| `π0.5` `Q8_0` (`cudaMalloc` gốc) | **739,3** | **733,4 / 783,1** | **744,5** | **15,33** | 2.604 / 2.826 | 3,31 | 6.763,2 |
| `π0.5` `Q4_0` (`cudaMalloc` gốc) | 749,3 | 746,4 / 785,6 | 754,2 | 15,53 | **1.791 / 1.844** | **2,39** | **5.771,1** |
| `π0.5-LangGap` `Q8_0` (`cudaMalloc` gốc) | 743,7 | 736,0 / 777,9 | 749,0 | 15,64 | 2.649 / 2.897 | 3,31 | 6.763,2 |

- `Q8_0` giảm **−46,3%** file GGUF, **−34,5%** trọng số GPU, **−36,4%** RAM hệ thống tăng khi chạy (peak absolute: idle `2.766`, load `5.370`, steady `5.592 MiB`), **−24,8%** p95 latency (3 lượt đều ổn định: `738,1`, `743,5`, `736,2 ms`, hết gai `+300 ms` của unified memory), và **−7,7%** năng lượng/chunk (độ phủ `VDD_IN` **99,6%**, nhiệt độ GPU **54,7–60,7 °C**).
- `Q4_0` tiếp tục kéo RAM tăng khi chạy xuống chỉ **`+1.844 MiB`** (**−58,5%** so với BF16, nhẹ hơn cả SmolVLA Speed-first `+2.262 MiB`), trọng số GPU **`2,39 GiB`**, file **`5.771,1 MB`**, nhưng chậm hơn `Q8_0` **~10 ms** (`749,3` vs `739,3 ms`, nhiệt độ `55,1–60,5 °C`, coverage **99,5%**).
- `π0.5-LangGap Q8_0` giữ nguyên footprint của `Q8_0` (`6.763,2 MB`, `3,31 GiB`, `743,7 / 777,9 ms`, `15,64 J/chunk`, `+2.897 MiB` RAM, nhiệt độ `56,9–61,8 °C`, coverage **99,5%**).
- Chênh lệch `1/2 → 2/2` stock và `3/10 → 4/10` đổi vật giữa BF16, `Q8_0` và `Q4_0` nằm trong phạm vi dao động của mẫu nhỏ 12 episode; kết luận chắc chắn là `Q8_0`/`Q4_0` mở khóa chạy `cudaMalloc` gốc trên Orin NX 16 GB mà không ghi nhận suy giảm chất lượng trên pilot này.

## Giới hạn

- Mẫu pilot chỉ gồm 12 episode trên một scene cố định (`libero_object` task 0, `state 0` và `2`), chưa đủ để kết luận thống kê về khả năng giữ task stock (100 cặp) hoặc tổng quát hóa đổi vật trên nhiều scene ([LIBERO-CF/CAG](LIBERO_CF_CAG_PLAN.md)).
- Chế độ `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (chỉ cần cho BF16) tránh lỗi `cudaMalloc` liên tục nhưng gây gai latency ở lượt lặp đầu khi gặp độ dài prompt mới.
- Chênh lệch wall time mỗi lượt gọi trong rollout (~2 s/lần gọi cho `π0.5`) gồm thêm thời gian bước mô phỏng MuJoCo, truyền ảnh qua SSH và biên độ prompt thay đổi theo trạng thái robot. Chưa thử `FoldQuant` hoặc đánh giá `π0.5-LangGap` trên đúng các scene/task của tập `langgap_full` (cũng cần lưu ý khác biệt 10 Hz vs 20 Hz).
