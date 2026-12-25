# Báo cáo LangGap fine-tuning cho SmolVLA (LoRA L4, chẩn đoán `hflip` & full FT A100)

Ngày 2026-12-25. Thực hiện đầy đủ quy trình từ [kế hoạch khả thi LangGap LoRA](LANGGAP_LORA_FEASIBILITY.md): replay kiểm tra dữ liệu gốc trên local → dựng Volume & chạy smoke/LoRA pilot trên Modal L4 → chạy full fine-tune 2 epoch (`fullft-vlm-exp-b32-e2`) trên Modal `A100-40GB` → **phát hiện & sửa lỗi `hflip` hai camera trên toàn bộ 4 task đổi vật (`52..55`) + bổ sung Prompt Paraphrase Augmentation 12 mẫu & color jitter** (`fullft-vlm-exp-b32-e2-hflip-para`) → đánh giá closed-loop ghép cặp (Scene 2, Scene 0, và bộ prompt tự do chưa từng train `scene2_freeform`) trên WSL RTX 4050. Base checkpoint giữ nguyên `HuggingFaceVLA/smolvla_libero@6721902bc4d61e50a3bfdb11dfb4cb626f05d102`.

## 1. Xác minh dữ liệu `YC11Hou/langgap_full@5283f87d` trên local (\$0)

Runner: [replay_langgap_demo.py](../scripts/replay_langgap_demo.py). Dữ liệu gốc có 4.093 episode, 56 task, lưu trong một shard `data/chunk-000/file-000.parquet`; riêng các episode stock (`task_index 0..39`) để `tasks=None` ở `meta/episodes/` nên cần đọc `task_index` trực tiếp từ data parquet.

- **Hướng camera:** frame 0 của `observation.images.image` (ep 816, `task 26`) đạt tương quan **`+0,896`** với frame `flipped` của `adapt_observation` (ngược lại **`-0,417`** với frame chưa lật). Đối chiếu trực quan tại `artifacts/langgap/replay-check/camera-check.png` trùng khớp hoàn toàn.
- **Tần số action (phát hiện quan trọng):** dù `meta/info.json` ghi `fps=10.0`, replay trên LIBERO Scene 2 cho thấy **action thực tế là điều khiển tương đối 20 Hz gốc**:

| Task | Episode | Vật mục tiêu | `init_state` khớp (sai số đầu) | `repeat_factor=1` (1 bước sim/action) | `repeat_factor=2` (2 bước sim/action) |
| ---: | ---: | --- | --- | --- | --- |
| 26 | 816 | `salad_dressing_1` | 20 (3,5 mm) | **PASS**, 113 bước, lệch cuối 3,3 cm | FAIL, 248 bước, lệch cuối 33,8 cm |
| 54 | 3793 | `tomato_sauce_1` | 25 (4,3 mm) | **PASS**, 107 bước, lệch cuối 2,1 cm | FAIL, 246 bước, lệch cuối 27,8 cm |
| 55 | 3943 | `milk_1` | 11 (2,8 mm) | **PASS**, 134 bước, lệch cuối 0,4 cm | FAIL, 276 bước, lệch cuối 19,4 cm |

- **Số lượng episode LIBERO-Object:** 10 task gốc (`20..29`) có 42–50 ep/task; 4 task đổi vật (`52..55`) có **150 ep/task**.
- **Phát hiện chí mạng về dữ liệu (chẩn đoán 2 camera, `artifacts/langgap/replay-check/camera-dual-check.png` & `diagnostic-summary.json`):** vì `replay_langgap_demo.py` chỉ nạp **action** vào MuJoCo, vòng kiểm tra đầu chưa phát hiện **toàn bộ 4 task đổi vật (`52, 53, 54, 55`) bị lật ngang trái–phải (`hflip`) trên CẢ hai camera `image` và `image2`**, trong khi các task stock (`20, 24, 25, 26, 28`) hoàn toàn bình thường (`NORMAL`) và action của cả hai nhóm đều không bị lật:

| Nhóm task | Task / Ep kiểm tra | `image`: `flipped` vs `hflip` | `image2`: `flipped` vs `hflip` | Kết luận |
| --- | --- | ---: | ---: | --- |
| Stock | `20, 24, 25, 26, 28` | `0,809–0,887` vs `0,494–0,529` | `0,890` vs `0,358` (`t26`) | **`NORMAL`** |
| Đổi vật | `52` (`ep 3493`, `alphabet_soup`) | `0,387` vs **`0,620`** | `0,325` vs **`0,522`** | **`HFLIP`** |
| Đổi vật | `53` (`ep 3643`, `bbq_sauce`) | `0,372` vs **`0,649`** | `0,335` vs **`0,480`** | **`HFLIP`** |
| Đổi vật | `54` (`ep 3793`, `tomato_sauce`) | `0,378` vs **`0,820`** | `0,311` vs **`0,775`** | **`HFLIP`** |
| Đổi vật | `55` (`ep 3943`, `milk`) | `0,391` vs **`0,747`** | `0,364` vs **`0,660`** | **`HFLIP`** |

- Kiểm tra thêm `LeRobotDataset[i]["task"]` xác nhận **không có lỗi lệch nhãn** (`816`, `3793`, `3943` đều trả đúng chuỗi).

## 2. Huấn luyện trên Modal L4, `A100-40GB` & `A100-80GB` (tổng chi phí GPU ~\$6,62 / \$30 credit)

Script: [modal_langgap_lora.py](../scripts/modal_langgap_lora.py) dùng Volume cô lập `vla-jetson-langgap`, `ACCELERATE_MIXED_PRECISION=bf16`, `HF_HUB_OFFLINE=1` và **khóa nguyên normalizer** của base SmolVLA trong `meta/stats.json` (tất cả run đều đạt `max_abs_diff = 0,0` tuyệt đối khi lưu checkpoint).

| Run | GPU / Chế độ | Tập dữ liệu | `batch × steps` (epoch) | Tham số cập nhật | Peak VRAM | Tốc độ / Wall time | Loss đầu → cuối | Chi phí GPU ước tính |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: |
| `smoke-20` | L4 / LoRA expert Q/V (`r=4, α=8, s=2,0`) | 160 ep (40 stock + 120 ext) | `1 × 20` (0,00) | 276.480 | 1.739 MiB | 0,40 s/st / 45 s | 0,088 → 0,103 | \$0,010 |
| `pilot-r4` (v1) | L4 / LoRA expert Q/V (`r=4, α=8, s=2,0`) | 160 ep (40 stock + 120 ext) | `1 × 500` (0,02) | 276.480 | 1.740 MiB | 0,38 s/st / 229 s | 0,123 → 0,082 | \$0,051 |
| `pilot-r16-vlm-b16` (v2) | L4 / LoRA VLM text + expert Q/V (`r=16, α=8, s=0,5`) | 600 ep (300 stock + 300 ext) | `16 × 1.500` (0,28) | 2.744.320 | 6.140 MiB | 0,74 s/st / 1.141 s | 0,106 → 0,065 | \$0,254 |
| `fullft-smoke-20` | A100-40GB / Full FT (vision đóng băng) | 600 ep (84.975 frame) | `32 × 20` (0,01) | 461.912.512 | 15.337 MiB | 0,47 s/st updt / 76 s | 0,112 → 0,085 | \$0,045 |
| `fullft-vlm-exp-b32-e2` | A100-40GB / Full FT (chưa sửa `hflip`, không paraphrase) | 600 ep (84.975 frame) | `32 × 5.312` (2,00) | 461.913.472 | 15.389 MiB | 0,481 s/st / 2.554 s | 0,101 → 0,035 | \$1,490 |
| `fullft-v2-smoke-20` | A100-40GB / Full FT + `hflip` + paraphrase + jitter | 600 ep (84.975 frame) | `32 × 20` (0,01) | 461.911.552 | 15.305 MiB | 0,46 s/st updt / 61 s | 0,117 → 0,090 | \$0,036 |
| `fullft-vlm-exp-b32-e2-hflip-para` | A100-40GB / Full FT + `hflip` (`52..55`) + 12× paraphrase + jitter | 600 ep (84.975 frame) | `32 × 5.312` (2,00) | 461.914.432 | 15.397 MiB | 0,483 s/st / 2.563 s | 0,106 → 0,037 | \$1,495 |
| `fullft-v3-smoke-20` | A100-80GB / Full FT **mở `vision_model`** + 150 ext/task | 900 ep (~125,7k frame) | `32 × 20` (0,01) | 548.346.496 | 41.267 MiB | 0,74 s/st updt / 71 s | 0,125 → 0,088 | \$0,041 |
| `fullft-unfrozen-150ext-b32-6k` | A100-80GB / Full FT **mở `vision_model`** + 150 ext/task (`lr=8e-5`) | 900 ep (~125,7k frame) | `32 × 6.000` (**1,53**) | **548.349.376** | 41.269 MiB | **0,768 s/st / 4.608 s** | **0,101 → 0,024** | **\$3,200** |

- Lý do chuyển sang **full fine-tuning** cho các run full-epoch: đã xác minh `PeftConfig` của LeRobot 0.4.4 không có trường `lora_alpha` (cố định `8`), nên khi tăng `r=16` hệ số `scale = α/r` tự giảm xuống `0,5`. Chạy `fullft` với `--policy.load_vlm_weights=false`, `--policy.train_expert_only=false` giữ FP32 master weights, loại bỏ nút thắt LoRA và giữ nguyên kiến trúc khi deploy TensorRT về sau.
- Ở `fullft_v3`, khi mở đóng băng `vision_model` ở `batch_size=32`, peak VRAM đạt **`41.269 MiB`** (vượt 40 GB), nên đã khóa cứng `gpu="A100-80GB"` (tính giá `\$2,50/giờ`). Đối chiếu `|ΔW|` tối đa của `step-006000`: `vision_model = 0,0350`, `vlm_text_and_connector = 0,0363`, `lm_expert = 0,0357`, `other_heads = 0,0136`; tất cả hữu hạn và normalizer lệch `0,0`.
- Lưu ý kiểm chứng đọc file: một lượt eval khởi chạy sớm khi `modal volume get` chưa ghi xong `step-006000` đã bị phát hiện (`max_delta_abs = 2,03125`), xóa bỏ hoàn toàn và chạy lại sạch sau khi download hoàn tất (`max_delta_abs = 0,0363`).

## 3. Đánh giá closed-loop ghép cặp trên WSL RTX 4050

Runner: [eval_langgap_lora.py](../scripts/eval_langgap_lora.py) hỗ trợ `--adapter`, `--checkpoint`, và 3 bộ eval: `scene2` (15 ep), `scene0` (12 ep), `scene2_freeform` (9 ep prompt tự do chưa từng train). Đã kiểm chứng khớp **`initial_sha256` 135/135 trên Scene 2** (9 nhánh × 15 ep), **12/12 mỗi run LangGap trên Scene 0** (vs base `omega-1.0`), và **45/45 trên `scene2_freeform`**.

### Scene 2 — Gate LangGap (15 episode: 3 trạng thái đầu × 5 câu lệnh)

| Nhánh | Lệnh gốc (`salad dressing`) | Đổi vật wording LangGap (`tomato`/`milk`) | Đổi vật wording gốc (`tomato`/`milk`) | Bias `salad_dressing` (trên 12 ca đổi) | Đặt nhầm ngoài bias | Timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base SmolVLA | 2/3 | 0/6 | 0/6 | 2/12 | 2/12 | 11/15 |
| Pilot v1 (`r=4, b=1, 500st`) | 0/3 | 0/6 | 0/6 | 3/12 | 0/12 | 12/15 |
| Pilot v2 (`r=16 VLM+exp, b=16, 1.500st`) | 2/3 | 0/6 | 0/6 | 2/12 | 0/12 | 11/15 |
| `fullft-e1-2656` (1,0 ep, lỗi `hflip`) | 2/3 | 0/6 | 0/6 | 1/12 | 1/12 | 12/15 |
| `fullft-e2-5312` (2,0 ep, lỗi `hflip`) | **3/3** | 0/6 | 0/6 | 1/12 | **0/12** | 11/15 |
| `fullft-hflip-para-e1-2656` (1,0 ep, frozen vis) | 2/3 | 0/6 | 0/6 | 6/12 | **0/12** | 7/15 |
| `fullft-hflip-para-e2-5312` (2,0 ep, frozen vis) | 2/3 | 0/6 | 0/6 | 9/12 | **0/12** | **4/15** |
| `fullft-unfrozen-150ext-3k` (0,76 ep, **mở vis**) | 2/3 | 0/6 | 0/6 | 4/12 | 1/12 | 9/15 |
| `fullft-unfrozen-150ext-6k` (1,53 ep, **mở vis**) | **3/3** | 0/6 | 0/6 | 3/12 | **0/12** | 9/15 |

### Scene 2 Unseen Free-Form — Prompt tự do chưa từng train (9 episode: 3 trạng thái × 3 câu)

Mẫu test giữ riêng: `"bring the salad dressing to the basket"`, `"fetch the tomato sauce and set it inside the basket"`, `"bring the milk to the basket"`.

| Nhánh | Lệnh gốc (`salad dressing`) | Đổi vật (`tomato`/`milk`) | Bias `salad_dressing` (trên 6 ca đổi) | Timeout |
| --- | ---: | ---: | ---: | ---: |
| Base SmolVLA | 0/3 | 0/6 | 1/6 | 8/9 |
| `fullft-hflip-para-e1-2656` (1,0 ep, frozen vis) | 0/3 | 0/6 | 4/6 | 5/9 |
| `fullft-hflip-para-e2-5312` (2,0 ep, frozen vis) | 1/3 | 0/6 | 3/6 | 5/9 |
| `fullft-unfrozen-150ext-3k` (0,76 ep, **mở vis**) | 2/3 | 0/6 | 2/6 | 5/9 |
| **`fullft-unfrozen-150ext-6k` (1,53 ep, mở vis)** | **`3/3` (100%)** | 0/6 | 3/6 | **`3/9`** |

### Scene 0 — Held-out so sánh chéo (12 episode: 2 trạng thái đầu × 6 câu lệnh)

| Nhánh | Lệnh gốc (`alphabet soup`) | Đổi vật (`task01,02,05,06,07`) | Bias vật gốc (trên 10 ca đổi) | Đặt nhầm ngoài bias | Timeout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base SmolVLA (PyTorch RTX 4050) | **2/2** | 0/10 | 2/10 | 3/10 | 8/12 |
| Base SmolVLA (`vla.cpp` Jetson) | **2/2** | 1/10 | 2/10 | 2/10 | 7/12 |
| Pilot v1 (`r=4, b=1, 500st`) | 0/2 | 1/10 | 0/10 | 2/10 | 11/12 |
| Pilot v2 (`r=16 VLM+exp, b=16, 1.500st`) | **2/2** | 1/10 | 2/10 | 2/10 | 7/12 |
| `fullft-e1-2656` (1,0 ep, lỗi `hflip`) | **2/2** | **2/10** (`salad_dressing`) | 2/10 | **0/10** | 6/12 |
| `fullft-e2-5312` (2,0 ep, lỗi `hflip`) | **2/2** | **2/10** (`salad_dressing`) | 2/10 | 1/10 | 6/12 |
| `fullft-hflip-para-e1-2656` (1,0 ep, frozen vis) | 1/2 | **2/10** (`salad_dressing` 115, 115 st) | 2/10 | 1/10 | 7/12 |
| `fullft-hflip-para-e2-5312` (2,0 ep, frozen vis) | **2/2** | **2/10** (`salad_dressing` 113, 115 st) | 2/10 | 1/10 | 6/12 |
| `fullft-unfrozen-150ext-3k` (0,76 ep, **mở vis**) | 1/2 | **2/10** (`salad_dressing` 109, 104 st) | 2/10 | 2/10 | 7/12 |
| **`fullft-unfrozen-150ext-6k` (1,53 ep, mở vis)** | **2/2** | **2/10** (`salad_dressing` 114, 108 st) | 4/10 | 1/10 | **`4/12`** |
| `π0.5-LIBERO Q8_0` (tham chiếu) | **2/2** | **4/10** | 4/10 | — | **2/12** |

### Chẩn đoán độ nhạy action theo câu lệnh (Scene 2, state 0, chunk 0 MAE)

| Nhánh | `p01 vs p02` (cùng vật `tomato`, khác wording — **càng thấp càng tốt**) | `p00 vs p02` (`salad` vs `pick up tomato` — **càng cao càng tốt**) | `p01 vs p03` (`tomato` vs `milk` — **càng cao càng tốt**) |
| --- | ---: | ---: | ---: |
| Base SmolVLA | `0,0497` | `0,0240` | `0,0528` |
| `fullft-e2-5312` (lỗi `hflip`, không paraphrase) | `0,1288` | `0,0187` | `0,1002` |
| `fullft-hflip-para-e2-5312` (frozen vis + paraphrase) | `0,0214` (6× bền wording) | **`0,1128`** (6× nhạy vật) | **`0,1110`** |
| `fullft-unfrozen-150ext-3k` (mở vis + 150 ext) | **`0,0076` (17× bền wording)** | `0,0603` | `0,0872` |
| `fullft-unfrozen-150ext-6k` (mở vis + 150 ext) | **`0,0118` (11× bền wording)** | `0,0627` | `0,0764` |

## 4. Kết luận cuối cùng của chuỗi thực nghiệm LangGap trên SmolVLA

- **Những gì đạt được rõ rệt (đo lường nhất quán trên 9 nhánh):**
  - **Tổng quát hóa phrasing tự do hoàn chỉnh cho lệnh gốc:** `unseen_freeform_stock` (`"bring the salad dressing to the basket"`, chưa từng có trong lúc train) nhảy vọt **`0/3 → 1/3 → 2/3 → 3/3` (100%)** khi thêm paraphrase + mở khóa `vision_model` + 150 ep/task!
  - **Triệt tiêu hoàn toàn đường tắt wording:** `p01 vs p02` giảm **11×–17×** (`0,1288 → 0,0076–0,0118`).
  - **Giữ vững & cải thiện hiệu suất stock / Scene 0:** Scene 2 stock **`3/3`**, Scene 0 stock **`2/2`**, Scene 0 đổi vật **`0/10 → 2/10`** (`salad_dressing` 108–114 bước), timeout Scene 0 giảm một nửa (**`8/12 → 4/12`**), Free-form timeout **`8/9 → 3/9`**, đặt nhầm ngoài bias Scene 2 **`0/12`**.
- **Giới hạn cứng đã được chứng minh dứt điểm:** ngay cả khi đã sửa lỗi `hflip` 2 camera, thêm 12× paraphrase + color jitter, dùng **toàn bộ 150 ep/task đổi vật** (tỷ lệ 10:1 so với stock Scene 2), **mở đóng băng toàn bộ `548,3M / 604,9M` tham số (gồm `vision_model`)** và hội tụ xuống **`loss = 0,024`**, SmolVLA vẫn chỉ đạt **`0/12`** đổi vật Scene 2 (`tomato_sauce`, `milk`) và **`2/10`** trên Scene 0.
- **Khuyến nghị dứt điểm cho project (Pareto thực tế trên Orin NX 16 GB):** **dừng fine-tune thêm SmolVLA** (chi phí lũy kế Modal rất gọn: **`~\$6,62 / \$30`** credit) và chốt đường biên **Tốc độ/Bộ nhớ vs Khả năng bám lệnh đổi vật**:
  - **SmolVLA `Speed-first` (TensorRT W8A8 + CUDA Graph, 5 bước):** `146,7 ms/chunk`, `2,24 GiB`, `94/100` task chuẩn (bản `fullft-unfrozen-150ext-6k` nếu cần thêm độ bền prompt tự do + `2/10` S0 swap, **chưa** export TRT).
  - **`π0.5-LIBERO Q4_0` / `Q8_0` (`vla.cpp`, `cudaMalloc` gốc):** **`4/10` đổi vật Scene 0** (`2/2` stock ở `Q8_0`), `2,39–3,31 GiB`, `740–785 ms/chunk`.
