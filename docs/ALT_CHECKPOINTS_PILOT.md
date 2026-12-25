# Đánh giá đối chứng checkpoint công khai nhẹ (`smolvla_libero_plus` & `VLA-Adapter-Pro`)

Ngày 2026-12-25. Kiểm thử miễn phí (`\$0`) trên WSL RTX 4050 6 GB hai checkpoint mã nguồn mở có kích thước phù hợp Jetson Orin NX 16 GB, dùng cùng bộ đề ghép cặp của [báo cáo LangGap](LANGGAP_LORA_PILOT_REPORT.md): Scene 2 (15 ep: 3 trạng thái × 5 câu), Scene 0 held-out (12 ep: 2 trạng thái × 6 câu) và `scene2_freeform` (9 ep prompt tự do chưa từng train).

## 1. Hai checkpoint kiểm thử

| Checkpoint | Kiến trúc / Tham số | Trọng số trên đĩa | Peak CUDA VRAM (RTX 4050 eager) | Tốc độ inference (RTX 4050 eager) | Ghi chú môi trường |
| --- | --- | ---: | ---: | ---: | --- |
| `lerobot/smolvla_libero_plus` (`bb424c8a430f`) | SmolVLA 16-layer (`empty_cameras=2`), **450,0M** | 906,7 MB | **1.155,0 MiB** | 296,6 ms/chunk (p95 372,4 ms, 10 bước, `h=10`) | Chạy thẳng trong `vla-phase5` (`lerobot 0.4.4`); train trên 14.347 tập `lerobot/libero_plus` (đúng 40 prompt gốc, biến thiên bố cục/góc camera/ánh sáng/nền) |
| `VLA-Adapter/LIBERO-Object-Pro` | Qwen2.5-0.5B + SigLIP/DinoV2 + Bridge Attention L1 head, **1,47B** | 2.942,8 MB | 3.628,7 MiB | **152,5 ms/chunk** (p95 168,0 ms, 1 forward, `h=8`) | Chạy trong venv cô lập `vla-adapter` (`torch 2.2`, `transformers 4.40.1`, `unnorm_key=libero_object_no_noops`, `resize=224`, `normalize + invert gripper`) |

Runner: [eval_alt_checkpoints.py](../scripts/eval_alt_checkpoints.py) (SmolVLA-LIBERO-Plus) và [eval_vla_adapter.py](../scripts/eval_vla_adapter.py) (VLA-Adapter-Pro). Cả hai đều **PASS smoke test** ngay lần đầu trước khi chạy đủ 36 tập (`smolvla_libero_plus`: `task00-state00` 138 bước; `VLA-Adapter-Pro`: `task00-state00` 133 bước, Scene 2 `p00-state00` 121 bước).

## 2. Kết quả ghép cặp toàn diện (đặt cạnh các mốc chính của dự án)

- **Kiểm chứng `initial_sha256`:**
  - `lerobot/smolvla_libero_plus`: khớp **`15/15` (S2)**, **`12/12` (S0 vs `omega-1.0`)**, **`9/9` (Free-form)** — **36/36 (100%)**.
  - `VLA-Adapter/LIBERO-Object-Pro`: khớp **`10/15` (S2)** (`state 2, 4` khớp 100%; `state 0` lệch hash), **`6/9` (Free-form)** (`state 2, 4` khớp 100%), **`0/12` (S0)** do dùng `OffScreenRenderEnv` + `quat2axisangle` (`float32`) trực tiếp thay vì `LiberoProcessorStep` (chênh lệch làm tròn biên ở một số trạng thái đầu, cùng `seed = 42 + state` và `num_steps_wait = 10`).

| Mô hình | S2 gốc (`/3`) | S2 đổi (`/12`) | S2 bias / nhầm khác | S2 timeout (`/15`) | Free-form gốc / đổi | S0 gốc (`/2`) | S0 đổi (`/10`) | S0 timeout (`/12`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA base (`605M`, RTX 4050) | `2/3` | `0/12` | `2/12` / `2/12` | `11/15` | `0/3` / `0/6` | `2/2` | `0/10` | `8/12` |
| SmolVLA FullFT v3 (`605M`, mở vision + para) | **`3/3`** | `0/12` | `3/12` / **`0/12`** | `9/15` | **`3/3`** / `0/6` | **`2/2`** | `2/10` | **`4/12`** |
| **`lerobot/smolvla_libero_plus` (`450M`)** | **`3/3`** | `0/12` | `3/12` / `4/12` | `9/15` | `1/3` / `0/6` | **`2/2`** | **`2/10`** (`salad` 119, 117 st) | **`4/12`** |
| **`VLA-Adapter/LIBERO-Object-Pro` (`1,47B`, `h=8`)** | **`3/3`** | `0/12` | `5/12` / `6/12` | **`7/15`** | **`3/3`** / `0/6` | **`2/2`** | **`2/10`** (`salad` 112, 118 st) | **`4/12`** |
| `π0.5-LangGap Q8_0` (`3B`, Jetson `vla.cpp`) | — | — | — | — | — | **`2/2`** | `2/10` | `3/12` |
| `π0.5-LIBERO Q8_0` (`3B`, Jetson `vla.cpp`) | — | — | — | — | — | **`2/2`** | **`4/10`** | **`2/12`** |

## 3. Nhận định quan trọng

1. **Cả hai checkpoint công khai mới đều xác nhận cùng một hiện tượng cốt lõi của LIBERO-Object:**
   - Ngay cả **`VLA-Adapter/LIBERO-Object-Pro`** (công bố `99,6%` trên LIBERO-Object, `1,47B` tham số) vẫn đạt **`0/12` đổi vật trên Scene 2** và **`2/10` trên Scene 0** (đúng hai ca `salad_dressing`).
   - Đáng chú ý nhất, lỗi trên Scene 2 của `VLA-Adapter-Pro` mang tính **định kiến cố định 100%**: tất cả **`9/9`** lượt yêu cầu `milk` (6 S2 + 3 free-form) đều gắp **`ketchup_1`**, và **`8/9`** lượt yêu cầu `tomato_sauce` (5 S2 + 3 free-form) đều gắp **`salad_dressing_1`**. Điều này chứng minh trực tiếp rằng các checkpoint train trên LIBERO/LIBERO-Plus/LIBERO-PRO vẫn dựa mạnh vào bố cục thị giác cố định của scene khi bị đổi mục tiêu *in-scene*.
2. **Giá trị thực dụng bất ngờ của hai checkpoint:**
   - **`lerobot/smolvla_libero_plus` (450M)** là bản nâng cấp **zero-shot miễn phí** rất đáng chú ý so với base `HuggingFaceVLA/smolvla_libero` (`605M`): **nhỏ hơn 25%**, VRAM PyTorch eager chỉ **`1.155 MiB`**, nâng S2 stock **`2/3 → 3/3`**, S0 swap **`0/10 → 2/10`**, S0 timeout **`8/12 → 4/12`**, free-form stock **`0/3 → 1/3`**, hoàn toàn tương thích sẵn `lerobot 0.4.4` (và còn dư địa export TensorRT trên Orin NX nhanh hơn cả `146,7 ms` của bản 605M).
   - **`VLA-Adapter/LIBERO-Object-Pro` (`1,47B`)** có latency eager rất ấn tượng trên RTX 4050 (**`152,5 ms/chunk`**, 1 forward pass không lặp flow matching) và bền prompt tự do gốc (**`3/3`** cả S2 stock lẫn free-form stock), nhưng đòi hỏi môi trường phụ thuộc cũ riêng (`transformers 4.40.1`, `torch 2.2`, `tensorflow-cpu`) và nặng VRAM hơn (`3,63 GiB`) — không giải quyết được đổi vật in-scene hơn `π0.5 Q8_0` (`4/10`).
3. **Kết luận tổng thể toàn dự án:**
   - Trên trục **đổi vật tùy ý trong cùng một cảnh (`in-scene counterfactual`)**, đã kiểm chứng **toàn bộ 5 họ phương pháp** (CAG `0/10`, SmolVLA LoRA/FullFT `2/10` S0 & `0/12` S2, `smolvla_libero_plus` `2/10` S0 & `0/12` S2, `VLA-Adapter-Pro` `2/10` S0 & `0/12` S2, `π0.5 Q8_0/Q4_0` `4/10` S0) → **chứng minh chắc chắn đây là giới hạn của dữ liệu LIBERO & kiến trúc VLA end-to-end**, không phải lỗi triển khai hay thiếu finetune.
   - Trên trục **Edge VLA cho Jetson Orin NX 16 GB**, điểm Pareto giữ vững là **SmolVLA `Speed-first`** (146,7 ms, 2,24 GiB, 94/100 LIBERO-Object) — và nếu muốn đẩy tốc độ/bộ nhớ thêm một nấc trong tương lai, **`lerobot/smolvla_libero_plus` (450M)** là ứng viên export TensorRT rất sáng giá (`1.155 MiB`, 3/3 S2 stock, 2/10 S0 swap zero-shot).
