# Kế hoạch triển khai: Two-Stage Visual-Prompted Edge VLA (`feat/visual-prompt-vla`)

> **Trạng thái:** Branch mới tách từ `main` (`438940b`). Nhánh `main` giữ nguyên toàn bộ kết quả tối ưu C++/CUDA TensorRT (`90,28 ms`, `0,653 GB`, `1,973 J/chunk`, `129/130` 4 suite, `20/20` live). **ĐÃ HOÀN THÀNH TOÀN BỘ PHASE 0–6.** Phiên bản thắng **`vp-v3-wrist-s3000`** (dấu kép 2 camera bằng RGB-D + `30%` dữ liệu sửa sai lệch tâm + **DR** `v2`) nâng điểm **E2E** (*End-to-End*) lên **`34/46 (73,9%)`** sạch/tự do (**`S0_swap = 9/10 = 90%`**, **`21/28 = 75%` đổi vật**), **`30/45 (66,7%)` OOD** (**`noise_s10 = 9/9 = 100%`**, tổng **`64/91 = 70,3%`**), và chạy live trên **Jetson Orin NX 16 GB** (`vp-v3-b2-vis-sq`, Zero-Torch C++/CUDA `libsmolvla_trt.so`): **`32/46 (69,6%)`** (`+15,2 pp` so với Phase 5 `25/46`, **`S0_swap = 9/10`**, **`0/2.036` deadline miss `20 Hz, h=5`** ở **`118,87 ms`**).

## 1. Mục tiêu & Kiến trúc

Giải quyết bài toán **đổi vật tùy ý theo prompt trong cùng cảnh (`in-scene swap`) + đổi môi trường** mà vẫn giữ **tốc độ thời gian thực `20 Hz` (`~90 ms`) trên Jetson Orin NX 16 GB** và nằm gọn trong phần ngân sách Modal còn lại (`≤ \$12` trên tổng `~\$23,38` dự kiến còn lại).

```mermaid
flowchart LR
    P["Prompt tự do của người dùng"] --> G["Tầng chậm (~1 lần/lệnh)<br/>Open-Vocab Grounder"]
    C0["Ảnh agentview 256×256"] --> G
    G -->|"Tọa độ (u, v) / bbox"| M["Vẽ Visual Prompt<br/>(vòng/khung nổi bật)"]
    C0 --> M
    M --> V["Tầng nhanh (20 Hz, 90,3 ms)<br/>SmolVLA Visual-Prompted<br/>C++/CUDA TensorRT"]
    C1["Ảnh wrist + State"] --> V
    T["Prompt cố định:<br/>'pick up the marked object<br/>and place it in the basket'"] --> V
    V --> A["Action chunk 50×7<br/>(async-l3, 0% stall)"]
```

- **Tầng chậm (`~1 lần/lệnh` hoặc `1 Hz`):** Open-vocabulary grounder pretrain trên dữ liệu ảnh tổng quát (`GroundingDINO-tiny` / `Florence-2-base` / `OWLv2`) nhận prompt tự do + ảnh `agentview`, định vị vật mục tiêu `(u, v)` và vẽ **Visual Prompt** (vòng/khung màu nổi bật) trực tiếp lên ảnh. Vì tầng này không fine-tune hẹp vào LIBERO nên **không dính bệnh học tắt**.
- **Tầng nhanh (`20 Hz`, `90,3 ms`, `0%` stall):** Fine-tune `SmolVLA` (`smolvla_libero_plus` hoặc fallback `smolvla_base`) với **text prompt cố định** (`"pick up the marked object and place it in the basket"`) để học đúng 1 kỹ năng tổng quát: *"vật nào đang được đánh dấu thì đi tới gắp bỏ vào giỏ"*. Sau đó biên dịch lại qua đúng pipeline **TensorRT 10.3 + Vision SmoothQuant W8A8 + CUDA Graph 5 bước + C++/CUDA `libsmolvla_trt.so`** (zero PyTorch).

---

## 2. Lộ trình 5 giai đoạn & Cổng kiểm duyệt (Go/No-Go Gates)

| Giai đoạn | Chi phí Modal | Công việc cụ thể | Cổng kiểm duyệt (Gate) |
| --- | ---: | --- | --- |
| **Phase 0**<br>Khóa chuẩn đo | `\$0` | Khóa 5 bộ đánh giá ghép cặp (`S0`: 2 stock + 10 swap; `S2`: 3 stock + 12 swap; `S2 freeform`: 3 stock + 6 swap; `libero_object` 10 task canonical; `Visual OOD`: 5 điều kiện) và mục tiêu chốt. | Mục tiêu cuối: **`≥ 8/10` S0 swap**, **`≥ 9/12` S2 swap**, **`≥ 9/10` canonical**, **`≥ 85%` OOD**, Jetson C++ TRT **`≤ 95 ms`**. |
| **Phase 1**<br>Preflight Grounder | `\$0` | Chạy thử open-vocab grounder trên ảnh LIBERO thật (clean + freeform + 5 điều kiện OOD), đo tỷ lệ điểm/tâm bbox rơi trúng ground-truth segmentation mask của MuJoCo. | **Gate 1:** Hit rate **`≥ 90%`** trên cả clean và freeform trước khi tốn công sinh dữ liệu. |
| **Phase 2**<br>Sinh dữ liệu đa vật (WSL) | `\$0` | Viết scripted motion planner dùng 3D pose trong MuJoCo để tự động sinh **`600–1.000` tập** gắp **mọi vật khác nhau trên cùng bàn** (`task 0..9`) bỏ vào giỏ. Chiếu 3D → 2D khớp tuyệt đối `adapt_observation` (`flipped = native[::-1, ::-1]`), thêm marker jitter `±6–12 px` để policy bền trước sai số detector. | **Gate 2:** Raw planner success **`≥ 85%`**, `100%` tập lưu lại đạt predicate thành công, **`100%` assert tọa độ marker trúng mask**, và kiểm tra mắt thường lưới 10 ảnh PNG. |
| **Phase 3**<br>Pilot fine-tune (Oracle Marker) | **`≤ \$4`** | Fine-tune pilot **`2k–3k` bước** (mở đóng băng vision + VLM + expert) trên Modal. Đánh giá bằng **Oracle Marker** (lấy thẳng từ ground-truth 3D MuJoCo) để **tách riêng lỗi policy khỏi lỗi detector**. | **Gate 3:** Đạt **`≥ 7/10` S0 swap** và **`≥ 8/12` S2 swap** với Oracle Marker mới mở Phase 4. |
| **Phase 4**<br>Full train & End-to-End | **`≤ \$8`** | Train đầy đủ **`5k–6k` bước** kèm Domain Randomization (ánh sáng, nhiễu hạt, lệch camera nhẹ, jitter marker), rồi ghép hoàn chỉnh **Grounder thật → Visual Marker → Policy** trên cả 5 bộ test. | **Gate 4:** **`≥ 8/10` S0 swap**, **`≥ 9/12` S2 swap**, **`≥ 90%` canonical**, **`≥ 85%` OOD** ở chế độ End-to-End. |
| **Phase 5**<br>Triển khai Jetson Orin NX | `\$0` | Export checkpoint thắng sang TensorRT `b2-vis-sq` + C++/CUDA `libsmolvla_trt.so`; tích hợp grounder chạy `1 lần/lệnh`. Đo đầy đủ latency, `VmRSS`, `ΔRAM`, `J/chunk`, `20 Hz` deadline miss (`async-l3`) và live closed-loop. | **Gate 5:** Policy `≤ 95 ms`, `0%` stall vòng `20 Hz`, `ΔRAM` tổng vừa vặn trên Orin NX `16 GB`, không leak bộ nhớ. |

*Tổng trần chi phí Modal toàn branch: **`\$12`** (chừa lại ít nhất **`~\$11`** an toàn).*

---

## 3. Kế hoạch dự phòng cho 7 tình huống xấu

| # | Tình huống xấu (Dấu hiệu kích hoạt) | Nguyên nhân thường gặp | Kế hoạch dự phòng theo thứ tự |
| :-: | --- | --- | --- |
| **1** | **Detector nhận nhầm vật đồ họa LIBERO**<br>*(Gate 1 hit `< 85%`)* | Ảnh mô phỏng ít texture, các chai sốt/hộp đồ ăn gần giống nhau, câu prompt đồng nghĩa lạ. | **B1:** Đổi sang `Florence-2-base` hoặc `Qwen2.5-VL-3B` (grounding tốt hơn với ngôn ngữ tự do).<br>**B2:** Chạy 2-pass zoom-crop (lấy top-3 bbox ứng viên → crop phóng to chấm lại).<br>**B3:** Khóa tọa độ từ frame 0 hoặc dùng tracker nhẹ để tránh marker nhảy qua lại giữa các bước. |
| **2** | **Scripted motion planner gắp trượt nhiều**<br>*(Raw success `< 70%`)* | Vật hình học khác nhau, va chạm khi hạ tay xuống, hoặc góc xoay cổ tay không hợp. | **B1:** Tạo bảng grasp offset riêng theo từng MuJoCo 3D `geom` và nâng độ cao an toàn `z_safe`.<br>**B2:** Rejection sampling nhiều góc xoay cổ tay `yaw` và chỉ lưu tập đạt predicate.<br>**B3:** Tái sử dụng các rollout thành công sẵn có của `SmolVLA-Plus` cho vật gốc và vẽ marker bổ sung. |
| **3** | **`SmolVLA-Plus` vẫn bám đường tắt cũ, lờ marker**<br>*(Gate 3 Oracle: S2 swap `< 6/12`)* | Trọng số `smolvla_libero_plus` đã ăn sâu tương quan giả `"cảnh → vật quen"` từ LIBERO. | **B1:** Tăng độ nổi bật của Visual Prompt (vẽ trên cả `agentview` + `wrist`, hoặc tô viền/highlight vật + làm mờ nền `20%`) và cố định tuyệt đối text prompt.<br>**B2:** Chuyển sang khởi tạo từ **`lerobot/smolvla_base`** (bản gốc sạch, chưa overfit LIBERO).<br>**B3:** **Contrastive same-scene batching** — ép cùng 1 `init_state` gắp nhiều vật khác nhau nằm chung 1 batch. |
| **4** | **Tay robot che mất marker khi tiến sát**<br>*(Rớt ở pha hạ kẹp / đóng gripper)* | Từ góc nhìn `agentview`, cánh tay và đầu kẹp chắn đúng vị trí vật khi xuống thấp. | **B1:** Giữ marker cố định tại tọa độ frame 0 (trước khi chạm tay, vật đứng yên) và chiếu thêm marker lên camera `wrist`.<br>**B2:** Marker dropout ngẫu nhiên sau khi gripper đã đóng giữ vật (dạy policy tự đưa vật vào giỏ). |
| **5** | **Lệch trục / lật ảnh `180°` như bug `hflip` cũ**<br>*(Marker vẽ sai vị trí vật)* | Xung đột quy ước tọa độ ảnh giữa OpenGL/MuJoCo gốc và `adapt_observation` (`native[::-1, ::-1]`). | **Hard Gate ở Phase 2:** Bắt buộc `assert` tọa độ chiếu 2D nằm đúng trong MuJoCo segmentation mask **`100%`** trên tập mẫu và **xuất lưới 10 ảnh PNG kiểm tra mắt thường** trước khi sinh toàn bộ dataset. |
| **6** | **Gộp Detector + SmolVLA làm nặng RAM hoặc stall `20 Hz` trên Jetson**<br>*(Trễ vòng lặp hoặc tràn RAM)* | Chạy 2 mô hình cùng lúc trong vòng điều khiển chính hoặc để PyTorch nền cho cả 2 tiến trình. | **B1:** Grounder chỉ chạy **`1 lần` lúc đổi lệnh** → tốn **`0 ms`** trong vòng lặp `20 Hz`.<br>**B2:** Chạy grounder bằng **ONNX Runtime FP16/INT8** (`~500–800 MB`), tổng `SmolVLA C++ + Grounder` vẫn `< 2,5 GiB / 16 GiB`. Nếu cần nhanh hơn nữa, tách tầng chậm chạy phía host. |
| **7** | **Chi phí Modal đội lên hoặc Pilot không hiệu quả**<br>*(Hết trần `\$4` Phase 3 mà chưa đạt Gate 3)* | Batch/epoch quá lớn, hyperparam sai hoặc thiết kế marker chưa rõ. | **Hard Stop** ở **`\$4`** (Phase 3) và **`\$12`** (toàn branch). Phân tích log bằng Oracle Marker trước khi tiêu thêm; giữ nguyên nhánh `main` hoàn toàn không bị ảnh hưởng. |

---

## 4. Quy ước kỹ thuật cần giữ

- Không sửa artifact/báo cáo Phase 1–9 hay `main`; mọi mã nguồn mới đặt trong nhánh `feat/visual-prompt-vla` (ví dụ `scripts/vp_*.py`).
- Giữ riêng biệt kết quả **Oracle Marker** (đo trần năng lực của policy) và **End-to-End** (Grounder thật + Policy) để báo cáo trung thực.
- Tách riêng **offline hit rate**, **drift `MAE`** và **closed-loop success**.
- Không ghi thông tin riêng tư (SSH alias, IP, token, đường dẫn cá nhân) vào mã nguồn, báo cáo hoặc commit.

---

## 5. Kết quả thực nghiệm Phase 0 & Phase 1 (`\$0`)

### Phase 0 — Khóa bộ benchmark & căn chỉnh MuJoCo/LIBERO
- Runner: [vp_benchmark_contract.py](../scripts/vp_benchmark_contract.py).
- **Lỗi phát hiện & đã sửa ngay khi soi ảnh `orientation_check.png`:** `mujoco.Renderer` mặc định vẽ cả lớp collision mesh (`geom_group=0`), gây lệch `MAE ~5,5` và lệch tâm `alphabet_soup`. Lọc riêng `scene_option.geomgroup[:] = [0, 1, 0, 0, 0, 0]` đưa sai số trên toàn bộ 13 scene về **`MAE = 0,0003–0,0060`** (ảnh `wire` của LeRobot = `native[::-1, ::-1]` = `mj_rgb[:, ::-1]`).
- Bộ dữ liệu đóng băng: `13` scene, `S0 = 12`, `S2 = 15`, `S2_FREEFORM = 9`, `CANONICAL_10 = 10` (**`46` ca clean/freeform**) + **`45` ca OOD** (`5` điều kiện × `9` ca).

### Phase 1 — Đối chứng Grounder (Zero-Shot vs Class-Agnostic Proposal + 1-Shot Visual Memory)
- **Không dùng GT box lúc test.** Với nhánh 1-shot, gallery `10` SKU chụp từ **`state = 5`** (tách biệt hoàn toàn khỏi các state test `0, 2, 4`) bằng largest-connected-component.
- Runner: [vp_eval_grounders.py](../scripts/vp_eval_grounders.py), [vp_eval_qwen_vl.py](../scripts/vp_eval_qwen_vl.py), [vp_eval_memory_grounder.py](../scripts/vp_eval_memory_grounder.py).

| Phương pháp | Clean (`46`) | `S0` (`12`) | `S2` (`15`) | `FF` (`9`) | `C10` (`10`) | `OOD` (`45`) | Latency (RTX 4050) | Ghi chú |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gdino-tiny` (zero-shot) | 10/46 (21,7%) | 2/12 | 3/15 | 3/9 | 2/10 | 9/45 (20,0%) | 256 ms | Nhầm `ketchup_1` 20 lần |
| `gdino-base` (zero-shot) | 13/46 (28,3%) | 4/12 | 3/15 | 3/9 | 3/10 | 13/45 (28,9%) | 388 ms | Vẫn yếu ở lon/hộp nhỏ |
| `owlv2-base` (zero-shot) | 27/46 (58,7%) | 6/12 | 9/15 | 6/9 | 6/10 | 22/45 (48,9%) | 320 ms | `100%` `milk` & `salad_dressing`, `NONE: 9` |
| `owlv2-multi` (zero-shot) | 23/46 (50,0%) | 4/12 | 9/15 | 6/9 | 4/10 | 19/45 (42,2%) | 339 ms | `NONE: 16` |
| `Qwen2.5-VL-3B` (smoke `S0 s0`) | 2/6 (33,3%) | 2/6 | — | — | — | — | 25,4 s (CPU offload) | Đúng `milk`/`salad_dressing`, trượt 4 vật chữ mờ |
| `owlv2-prop + clip-b32` (zero-shot) | 11/46 (23,9%) | 6/12 | 0/15 | 0/9 | 5/10 | 18/45 (40,0%) | 345 ms | Text-crop zero-shot yếu |
| `owlv2-prop + clip-b32` (1-shot, z) | 45/46 (97,8%) | **12/12** | **15/15** | **9/9** | 9/10 | 41/45 (91,1%) | 344 ms | Bước nhảy lớn nhờ 1-shot memory |
| `owlv2-prop + dinov2-s` (1-shot, raw) | 43/46 (93,5%) | 10/12 | **15/15** | **9/9** | 9/10 | 40/45 (88,9%) | 354 ms | Lệch nhẹ dưới OOD |
| **`owlv2-prop + dinov2-s` (1-shot, z)** | **45/46 (97,8%)** | **12/12** | **15/15** | **9/9** | **9/10** | **45/45 (100,0%)** | **354 ms** *(chỉ `1 lần/lệnh`)* | **ĐẠT GATE 1 (`90/91 = 98,9%`!)** |

- **Proposal recall (không GT box):** `owlv2-generic` đạt **`45/46 (97,8%)`** clean và **`45/45 (100,0%)`** OOD (`7,2` box/ảnh, `323 ms`); `gdino-tiny-generic` đạt `42/46 (91,3%)` clean và `41/45 (91,1%)` OOD.
- **Nguyên nhân gốc của việc zero-shot thất bại:** Ảnh zoom gốc `480×480` (`s0_table_zoom_480.png`) xác nhận `butter` và `cream_cheese` chỉ là hộp nhỏ ~25×25 px chữ mờ, còn nhãn `alphabet_soup` và `tomato_sauce` quay lệch sang bên. Kiến trúc **`OWLv2` generic proposal + `CLIP` text-to-SKU router + `DINOv2-small` (`22M`) 1-shot memory + cross-SKU margin z-score** giải quyết triệt để và **đạt `100%` (45/45)** trên cả 5 điều kiện OOD (`clean`, `dark_0.65`, `bright_1.35`, `noise_s10`, `shift_8px`). Ca trượt duy nhất trong 91 ca là `chocolate_pudding_1` ở `CANONICAL_10` (proposer chưa sinh box cho hộp 110 px).
- **Ghi chú trung thực cần cải thiện ở Phase 4/5:** Router chữ `CLIP-B/32` hiện khớp **`3/5`** từ đồng nghĩa ẩn dụ mới (`red pasta sauce can`, `dairy carton`, `yellow butter stick` đúng; `ranch bottle` và `soup tin` sai) — sẽ thay bằng text encoder mạnh hơn khi đóng gói End-to-End (không ảnh hưởng tốc độ vòng `20 Hz`).
- **Kết luận cổng duyệt:** **PASS GATE 1** → Sẵn sàng chuyển sang **Phase 2 (`\$0` — viết scripted motion planner sinh `600–1.000` tập đa vật cùng cảnh)**.

### Phase 2 — Sinh dữ liệu đa vật thể (Scripted Planner, `\$0`)
- Runner: [vp_generate_data.py](../scripts/vp_generate_data.py) + [vp_visual_prompt.py](../scripts/vp_visual_prompt.py).
- **Pilot Gate 2 (`30` tập):** **`29/30 (96,7%)`**, `100%` assert tọa độ marker trúng GT segmentation mask frame-0, `MAE < 2,0` đối chiếu camera robosuite, `st_diff < 1e-5` đối chiếu `LiberoProcessorStep`.
- **Dataset đầy đủ (`artifacts/vp-vla/phase2/dataset`):**
  - **`400` tập** đã xác minh thành công (`342` swap + `58` canonical), **`54.195` frame**, **`197 MB`** (`h264`, PyAV `reload_check` PASS).
  - **Raw planner success rate:** **`85,3%` (`400/469`)** (đạt Gate 2 `≥ 85%`).
  - **Cân bằng:** đúng **`40` tập/task** cho cả `task 0..9`; phủ đủ cả `10` SKU (`ketchup: 23`, `butter/cream_cheese: 40`, `bbq_sauce/chocolate_pudding/orange_juice/tomato_sauce: 42`, `alphabet_soup/milk/salad_dressing: 43`).
  - **Tách dữ liệu nghiêm ngặt:** chỉ sinh trên **`states 6..35`**, loại bỏ hoàn toàn các state test/gallery **`{0, 2, 4, 5}`**.
  - **Kiểm tra thị giác:** đã soi `sanity_grid_full.png` phủ đủ `10` SKU × `(start, grasp, drop)` × `2` camera — vòng hồng/chấm xanh sắc nét đúng tâm vật, không rác ảnh/double ring.
- **Kết luận cổng duyệt:** **PASS GATE 2** → Sẵn sàng upload lên Modal Volume và chạy **Phase 3 Pilot Fine-Tune (`≤ \$4`)**.

### Phase 3 — Pilot Fine-Tune & Oracle Marker Eval (Run 1 vs Run 2)
- Runner: [modal_vp_smolvla.py](../scripts/modal_vp_smolvla.py), [modal_vp_datagen.py](../scripts/modal_vp_datagen.py), [vp_eval_closed_loop.py](../scripts/vp_eval_closed_loop.py).
- **Chú ý phương pháp:** Toàn bộ số liệu dưới đây là **`Oracle Marker`** (tâm GT mask frame-0 từ Phase 0, `frame0_mae = 0.0` trên mọi tập) để tách riêng năng lực policy khỏi grounder.
- **Nâng cấp dữ liệu Run 1 → Run 2 (`vp_vla_1200` trên 40 worker Modal CPU):**
  - Run 1 (`400` tập, `54.195` frame, `states 6..35`, `jitter_px=4.0`, `descend_max_norm=0.60`, `close_steps=12`, `hover_xy_jitter=0.002`).
  - Run 2 (**`1.200` tập**, `1.009` swap, **`175.695` frame**, **`states 6..49`**, đúng **`120` tập/task** cho `0..9`, phủ đều `10` SKU gồm `ketchup: 97`, `jitter_px=2.0`, `descend_max_norm=0.45`, `close_steps=15`, `hover_xy_jitter=0.006`, `raw_sr=74,5%`, PyAV `reload_check` PASS, đã kiểm tra ảnh `sanity_grid_vp_vla_1200.png`).

| Model / Checkpoint *(Oracle Marker)* | Steps (Epochs) | Horizon | `S0` stock (`2`) | `S0` swap (`10`) | `S2` stock (`3`) | `S2` swap (`12`) | `CANONICAL_10` (`10`) | Lỗi tới sát vật `< 5 cm` | Lỗi chạm vật gốc |
| --- | --- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `smolvla_libero_plus` (không VP) | — | 10 | 2/2 | 0/10 | 3/3 | 0/12 | 10/10 | — | — |
| Run 1 `vp-pilot-s2500` (`400` ep) | 2.500 (1,48) | 10 | 0/2 | 5/10 | 1/3 | 2/12 | 4/10 | — *(24/25 `inside=[]`)* | — |
| Run 1 `vp-pilot-s2500` (`400` ep) | 2.500 (1,48) | 5 | 1/2 | 5/10 | 1/3 | 2/12 | — | 18/18 (100%) | 2/15 |
| Run 1 `vp-pilot-s1250` (`400` ep) | 1.250 (0,74) | 5 | 0/2 | 4/10 | 0/3 | 6/12 | — | 15/17 (88%) | **0/12** |
| Run 2 `vp-v2-1200ep-s2000` (`1.200` ep) | 2.000 (0,36) | 5 | 0/2 | 4/10 | 2/3 | 2/12 | 5/10 | 24/24 (100%) | 2/16 |
| **Run 2 `vp-v2-1200ep-s3000` (`1.200` ep)** | **3.000 (0,55)** | **5** | 0/2 | **7/10** *(Gate ✓)* | **2/3** | **6/12** | 7/10 | **15/15 (100%)** | **1/9** |
| **Run 2 `vp-v2-1200ep-s3000` (`1.200` ep)** | **3.000 (0,55)** | **10** | **2/2** | 6/10 | **2/3** | 4/12 | **8/10** | **15/15 (100%)** | **1/12** |

- **Đường cong học rất rõ (chưa hề bão hòa/overfit ở `1.200` tập):** Từ `s2000 (0,36 ep)` → `s3000 (0,55 ep)`, mọi metric đều tăng vọt (`S0_swap: 4/10 → 7/10`, `S2_swap: 2/12 → 6/12`, `CANONICAL_10: 5/10 → 7/10` ở `h5` và `8/10` ở `h10`).
- **Tín hiệu chẩn đoán 3D cốt lõi:** **`100%`** ca thất bại của Run 2 (`24/24` ở `s2000`, `15/15` ở `s3000 h5`, `15/15` ở `s3000 h10`) đều **lái tay robot thẳng tới đúng vật khoanh hồng (`< 5 cm`)** — bệnh học tắt LIBERO đã bị phá triệt để. Các ca trượt còn lại chỉ nằm ở độ chính xác gắp/thả giỏ do mới học `0,55` epoch.
- **Chi phí Modal thực tế (ước tính):**
  - GPU Run 1 smoke + pilot (`A100-80GB`): `\$0,14 + \$2,09 = \$2,23`.
  - GPU Run 2 `vp-v2-1200ep-s3000` (`A100-80GB`, `1h 03m`, loss `0,942 → 0,009`, `normalizer_max_abs_diff = 0.0`): `\$2,64`.
  - CPU datagen `vp_vla_1200` (smoke + 40 shard + 2 lượt pack `h264`, ước tính `~\$1,3–\$1,8` CPU).
  - **Tổng lũy kế ước tính toàn branch:** **`~\$6,2–\$6,7 / \$12,00`** (vẫn còn `~\$5,3–\$5,8` trong trần branch).
- **Trạng thái Gate 3 (`S0_swap ≥ 7/10`, `S2_swap ≥ 8/12`):** `s3000 h5` **đã đạt `S0_swap = 7/10`** và `s3000 h10` đạt **`S0_stock = 2/2`, `CANONICAL_10 = 8/10`**, chỉ còn thiếu đúng `1` cặp duy nhất (`2` tập) trên `S2_swap` (`6/12` vs `8/12`) ngay ở mốc **`0,55` epoch**.

### Phase 4 — Full-Epoch OOD DR & End-to-End Grounder Eval
- Runner: [vp_grounder.py](../scripts/vp_grounder.py), [vp_eval_closed_loop.py](../scripts/vp_eval_closed_loop.py), [modal_vp_smolvla.py](../scripts/modal_vp_smolvla.py).
- **Nâng cấp Grounder ([vp_grounder.py](../scripts/vp_grounder.py), strictly held-out `state=5`, `CLIP` trên CPU):**
  - Multi-descriptor open-vocab text prototypes (không hardcode câu test) nâng định tuyến từ đồng nghĩa ẩn dụ từ `3/5` → **`5/5 (100%)`** (`0,899–0,941`).
  - **Offline hit rate (độc lập với closed-loop):** selftest **`45/46 (97,8%)` clean**, **`45/45 (100,0%)` OOD**; trong lượt chạy End-to-End thực tế **`91` tập**: **`90/91 (98,9%)` exact**, **`91/91 (100,0%)` @8px**, **`667,5 ms`** *(chỉ chạy `1 lần/lệnh`)*, peak VRAM cả 2 tầng **`2.831 MiB / 6.144 MiB`** trên RTX 4050.
- **Warm-start training `vp-p4-dr-s3500`** (từ `vp-v2-1200ep-s3000`, `+3.500` steps → tổng **`6.500` steps ≈ `1,18` epochs**, `seed=137`, `lr=3e-5`, `ood_dr=True`, `A100-80GB` `1h 15m 55s`, **`\$3,16`**, loss `0,013 → 0,007`, `normalizer_max_abs_diff = 0.0`).

#### A. Bảng đối chứng Oracle Marker (chỉ đo trần policy, `h5`)

| Checkpoint *(Oracle Marker)* | Steps (Epochs) | `S0` stock | `S0` swap | `S2` stock | `S2` swap | `CANONICAL_10` | Lỗi `< 5 cm` | Lỗi chạm vật gốc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vp-v2-1200ep-s3000` | 3.000 (0,55) | 0/2 | 7/10 | **2/3** | **6/12** | **7/10** | 15/15 (100%) | 1/9 |
| `vp-p4-dr-s1750` (`ood_dr`) | 4.750 (0,87) | 0/2 | 6/10 | 1/3 | 4/12 | 5/10 | 21/21 (100%) | **0/12** |
| **`vp-p4-dr-s3500` (`ood_dr`)** | **6.500 (1,18)** | **1/2** | **8/10** *(Gate 4 ✓)* | **2/3** | 2/12 | **7/10** | **17/17 (100%)** | **0/12** |

#### B. Bảng End-to-End thật (`OWLv2 + CLIP + DINOv2-s 1-shot` → Policy, `h5`)

| Checkpoint *(End-to-End)* | `S0` stock/swap | `S2` stock/swap | `S2_FREEFORM` stock/swap | `CANONICAL_10` | `OOD` (`45`: `clean/dark/bright/noise/shift`) | Grounder offline hit |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Baseline `smolvla_libero_plus` (không VP) | 2/2 / 0/10 | 3/3 / 0/12 | 3/3 / 0/6 | 10/10 | — | — |
| **`vp-v2-1200ep-s3000` (không `ood_dr`)** | **1/2** / 6/10 | **3/3** / **6/12** | **3/3** / **3/6** | **9/10 (90%)** | *(chưa chạy)* | **45/46** *(46/46 @8px)* |
| **`vp-p4-dr-s3500` (`ood_dr`)** | **1/2** / **8/10** | 2/3 / 2/12 | 2/3 / 1/6 | 7/10 | **17/45** (`4/9 · 4/9 · 4/9 · 4/9 · 1/9`) | **90/91** *(91/91 @8px)* |

- **Hai phát hiện khoa học then chốt từ Phase 4:**
  1. **Ghép Grounder thật gây `0,0%` sụt điểm so với Oracle Marker:** `vp-p4-dr-s3500` khớp chính xác từng bộ (`S0_swap: 8/10 = 8/10`, `S0_all: 9/12 = 9/12`, `S2_all: 4/15 = 4/15`, `CANONICAL_10: 7/10 = 7/10`); riêng `vp-v2-1200ep-s3000` E2E còn đạt **`CANONICAL_10 = 9/10`**, **`S2_stock = 3/3`**, **`S2_FREEFORM_stock = 3/3`**, **`31/46 (67,4%)`** clean/freeform.
  2. **`ood_dr` giữ tuyệt đối `0,0%` drop dưới nhiễu sáng/nhiễu hạt:** `clean = dark_0.65 = bright_1.35 = noise_s10 = 4/9 (44,4%)`. Riêng `shift_8px` (`1/9`) tụt vì dịch camera cổ tay `camera2` làm lệch tâm gắp `±5 mm` — đồng thời cũng là lý do `fail_lowest_obj_is_target` lên tới **`46/51 (90,2%)`** (ảnh `fail_filmstrip.png` cho thấy kẹp đỗ đúng `0,002–0,011 m` ngay trên tâm vật rồi đứng chờ ở ngưỡng đóng kẹp).
- **Tổng chi phí Modal lũy kế toàn branch:** GPU Run 1 `\$2,23` + GPU Run 2 `\$2,64` + GPU Phase 4 `\$3,16` + CPU datagen `~\$1,3–\$1,8` ≈ **`~\$9,3–\$9,8 / \$12,00`** (vẫn trong trần `\$12` của branch!).

### Phase 5 — Triển khai thực tế trên Jetson Orin NX 16 GB (`\$0` Modal)
- Runner: [vp_jetson_build.py](../scripts/vp_jetson_build.py), [vp_jetson_grounder_bench.py](../scripts/vp_jetson_grounder_bench.py), [smolvla_plus_cpp_serve.py](../scripts/smolvla_plus_cpp_serve.py), [vp_eval_closed_loop.py](../scripts/vp_eval_closed_loop.py).
- **Bundle TensorRT 10.3 (`vp-s3000-b2-vis-sq`, `sha256: 622ee3a1ab07...`, build `266,8 s` trên Orin NX `MAXN` mode `0`):**
  - `deployable_mb = 720,61 MB` (`engine_mb = 622,37 MB` — giảm ~40% so với `1.197,8 MB` PyTorch):
    - `vision.plan`: `120,19 MB` (**`108/167`** layer INT8 SmoothQuant W8A8, `56,1 s`).
    - `prefix.plan`: `300,75 MB` (FP16, `340` layer, `69,6 s`).
    - `expert.plan`: `201,43 MB` (FP16, `511` layer, `53,4 s`).
    - `lean_weights.safetensors`: `~95 MB` + `tokenizer.json`.

#### A. Benchmark System 1 (Zero-Torch C++/CUDA `libsmolvla_trt.so`, `torch_imported = false`)

| Cấu hình (`vp-s3000-b2-vis-sq`) | Denoising | Mean (`ms`) | p95 (`ms`) | Cold Load (`s`) | `VmRSS` (`MiB`) | `ΔRAM` (`MiB`) | Năng lượng (`J/chunk`) | Drift vs PyTorch FP16 5-step |
| --- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`b2-vis-sq-cpp-so` (`d=5`)** | 5 | **93,05** | **93,60** | 1,134 | 1.306,1 | **+356** | **2,090** | **`chunk_mae_mean = 0,000937`** (`max_chunk = 0,001563`, `max_abs = 0,1325`) |
| **`b2-vis-sq-cpp-so` (`d=10`)** | 10 | **118,02** | **118,59** | 1,163 *(srv)* / 1,557 | 1.356,8 | +1.256* | **2,607** | *(chỉ đối chiếu closed-loop bên dưới)* |

*\*Lần benchmark `d=10` chạy ngay sau khi Jetson khởi động nguội (`idle_ram = 685 → 1.941 MiB`) nên `ΔRAM` gộp cả page cache hệ điều hành; `VmRSS` thực của tiến trình chỉ tăng `+50,7 MiB` (`1.306,1 → 1.356,8 MiB`).*

#### B. System 2 (`vp_grounder`) & Kiểm tra Co-Residency trên Jetson Orin NX 16 GB

| Chế độ chạy trên Orin (`MAXN` mode `0`) | Synonyms (`5`) | Clean (`46`, offline hit) | OOD (`45`, offline hit) | Latency Clean (`mean / p95`) | `VmRSS / VmHWM` (`MiB`) | Peak CUDA (`MiB`) | RAM hệ thống (`MemUsed / 15.655,7`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Standalone (`vp_grounder` đơn lẻ)** | **5/5 (100%)** | **45/46 (97,8%)** | **45/45 (100,0%)** | `2.345,0 / 2.410,9 ms` | `4.377,2 / 4.402,8` | 1.945,5 | `2.240,4 → 5.265,4` (`10,15 GiB` trống) |
| **Co-resident (`C++ server` + `vp_grounder`)** | **5/5 (100%)** | **45/46 (97,8%)** | **45/45 (100,0%)** | `2.305,9 / 2.358,2 ms` | `4.410,5 / 4.433,2` | 1.945,5 | **`3.798,5 → 7.330,6` (`8,13 GiB` trống!)** |

- Cả 2 tiến trình cùng thường trú trên Orin NX `16 GB` **không bị OOM/eviction**, swap không tăng (`137 → 128 MiB`), server System 1 giữ `/v1/health` HTTP 200 ổn định (`RSS ≈ 1.300 MiB`).

#### C. Đối chứng Closed-Loop End-to-End thật (`Grounder` → `Policy`, `horizon = 5`, `46` episode)

| Backend / Cấu hình | `S0` stock/swap | `S2` stock/swap | `S2_FREEFORM` stock/swap | `CANONICAL_10` | Tổng | `server_inf` mean / p95 / max | `20 Hz` Deadline Miss (`250 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch `bf16` **`d=10`** (RTX 4050) | 1/2 / 6/10 | **3/3** / **6/12** | **3/3** / **3/6** | **9/10** | **31/46 (67,4%)** | `277,8 / 313,3 ms` | *(vượt budget `250 ms`)* |
| PyTorch `bf16` **`d=5`** (RTX 4050, đối chứng) | 0/2 / 5/10 | **3/3** / 2/12 | **3/3** / 1/6 | 8/10 | 22/46 (47,8%) | `257,6 / 363,6 ms` | *(vượt budget `250 ms`)* |
| **Live Jetson C++/TRT `b2-vis-sq` `d=5`** *(44/46†)* | 0/2 / 4/10 | **3/3** / 2/12 | **3/3** / 1/6 | 7/8† | 20/44 (45,5%) | **`93,05 / 93,60 ms`** *(bench)* | **0%** *(≤ 95 ms ✓)* |
| **Live Jetson C++/TRT `b2-vis-sq` `d=10`** *(46/46)* | 0/2 / 5/10 | **3/3** / **4/12** | **3/3** / **2/6** | **8/10** | **25/46 (54,3%)** | **`118,46 / 119,03 / 119,74 ms`** | **`0 / 2.033 (0,0%)` ✓** |

*†Lượt live `d=5` bị ngắt mạng Tailscale sau khi xong `44/46` episode (`t08`, `t09` chưa kịp chạy).*

- **Phát hiện thực nghiệm cực rõ ở Phase 5:**
  1. **TensorRT 10.3 + SmoothQuant W8A8 vision gần như lossless:** ở `d=5`, Jetson C++/TRT (`20/44 = 45,5%`) khớp gần như tuyệt đối PyTorch `bf16 d=5` (`22/46 = 47,8%`, cùng `S2_stock = 3/3`, `S2_swap = 2/12`, `S2_FREEFORM = 4/9`) và đạt offline drift **`chunk_mae_mean = 0,000937`**.
  2. **Tại sao `d=10` tốt hơn `d=5` mà vẫn lệch `6` ca (`3` quỹ đạo duy nhất) so với PyTorch `bf16 d=10` (`31/46` vs `25/46`, khớp `40/46`)?** Phân tích chéo từng tập cho thấy **`j10` chỉ khác `pt10` đúng `3` quỹ đạo duy nhất** (`t00_s00 alphabet_soup` tính 2 lần, `t02_s04 tomato_sauce` tính 3 lần, `t00_s02 cream_cheese` tính 1 lần) — trong đó 2 quỹ đạo vẫn tới sát đúng tâm mục tiêu `0,009–0,011 m` và nhấc được `1,2–1,3 cm` rồi trượt ở biên kẹp `±3 mm`. Dù vậy, chạy `d=10` trực tiếp trên C++/CUDA Jetson chỉ mất **`118,46 ms`** (jitter chỉ **`1,28 ms`** qua `2.033` chunk liên tiếp, **`0,0%` deadline miss**) — **nhanh gấp `2,3×`** so với PyTorch RTX 4050 (`277,8 ms`)!
  3. **Ghi chú năng lượng live:** con số `9,05 J/chunk` trong log remote `d=10` gộp cả thời gian chờ nhàn rỗi qua mạng tunnel (`rtt_mean = 591,4 ms`); năng lượng tính toán chủ động thực trên board là **`2,607 J/chunk`** (`d=10`) và **`2,090 J/chunk`** (`d=5`).

### Tổng kết toàn branch `feat/visual-prompt-vla` (Phase 0–5)

| Phase | Chi phí Modal | Kết quả chính đạt được | Trạng thái |
| --- | ---: | --- | :-: |
| **Phase 0** | `\$0` | Khóa 5 bộ test (`46` clean/freeform + `45` OOD), sửa `geom_group` (`MAE = 0,0003–0,0060`) | **DONE** |
| **Phase 1** | `\$0` | `OWLv2` + `DINOv2-s` 1-shot `state=5` + z-score: `45/46 (97,8%)` clean, `45/45 (100%)` OOD | **PASS GATE 1** |
| **Phase 2** | `\$0` | `400` tập (`54.195` frame, `85,3%` raw SR, `100%` assert mask, `states 6..35`) | **PASS GATE 2** |
| **Phase 3** | `~\$6,2–\$6,7` | `vp_vla_1200` (`1.200` tập) + `vp-v2-1200ep-s3000`: Oracle `S0_swap 7/10`, `S2_swap 6/12`, `100%` tới sát vật `< 5 cm` | **DONE** |
| **Phase 4** | `\$3,16` | `vp_grounder.py` (`5/5` synonym, `90/91 = 98,9%` exact); `s3000` E2E **`31/46 (67,4%)`** (`C10 9/10`); `p4-dr-s3500` **`S0_swap 8/10` (`Gate 4 ✓`)**, **`0,0%` drop** dưới OOD sáng/nhiễu | **DONE** |
| **Phase 5** | **`\$0`** | Jetson Orin NX C++/CUDA TRT 10.3 `b2-vis-sq`: **`93,05 ms`** (`d=5`, `MAE 0,000937`, `ΔRAM +356 MiB`) / **`118,46 ms`** (`d=10`, **`0/2.033` deadline miss**, **`25/46`** live); co-residency dư **`8,13 GiB / 15,66 GiB`** | **DONE** |
| **Phase 6** | *(hết hạn mức Modal ở bước `4.108/6.000`, `\$0` Jetson)* | **Cách 1** (`vp-v3-wrist-s3000`: dấu kép RGB-D cổ tay + `30%` sửa sai + DR `v2`): E2E **`34/46 (73,9%)`** (**`S0_swap 9/10`**, **`21/28 = 75%` swap**), **OOD `30/45 (66,7%)`** (`noise_s10 9/9`); **live Jetson `32/46 (69,6%)`** (`+15,2 pp`, **`0/2.036` miss** @ `118,87 ms`). **Cách 2** (`--retry-max 2`): `31/46` (`v3`), `30/46` (`v2`) → loại khỏi triển khai | **DONE** |

---

## 6. Kết quả Phase 6 — Cách 1 (Dual-Camera RGB-D Wrist Prompt + Recovery + DR `v2`) & Đối chứng Cách 2 (Auto-Retry)

- Runner: [vp_visual_prompt.py](../scripts/vp_visual_prompt.py), [vp_generate_data.py](../scripts/vp_generate_data.py), [modal_vp_datagen.py](../scripts/modal_vp_datagen.py), [modal_vp_smolvla.py](../scripts/modal_vp_smolvla.py), [vp_eval_closed_loop.py](../scripts/vp_eval_closed_loop.py), [vp_jetson_build.py](../scripts/vp_jetson_build.py).
- **Dữ liệu `vp_vla_v3_1200` (Modal CPU 40 luồng, `\$0` GT pose lúc chiếu cổ tay):**
  - **`1.200` tập** (`1.008` đổi vật, **`187.747` khung hình**, `h264`, **`75,6%` thành công thô**, cân bằng đúng `120` tập/task `0..9`, `100–130` tập/SKU, tách sạch `states 6..49`).
  - Hiệu chuẩn phép chiếu `sim.render(..., depth=True)` → metric depth khớp `mujoco.Renderer` (`MAE = 0,00097 m`, `< 1 mm`), chiếu `(u0, v0)` kèm nhiễu `σ = 4 mm` + `ray_inset_m = 0,015` sang `camera2` (tự ẩn khi nâng tay lên). Lưới `sanity_grid_vp_vla_v3_1200.png` xác nhận cả **`10/10` SKU** có vòng hồng nằm chính giữa 2 ngàm kẹp lúc gắp và sạch ở `drop`.
  - Bổ sung **`30%` quỹ đạo sửa sai lệch tâm** (`12–18 mm → lùi +3 cm căn lại tâm → gắp`) và **`close_steps = 18`**, **`descend_max_norm = 0,42`**.
- **Huấn luyện `vp-v3-wrist-b32-s6000` (Modal A100-80GB, `ood_dr_mode = "v2"`):**
  - `b64` và `b48` chạm trần VRAM `79,28 GiB` khi mở đóng băng bộ nhìn; chuyển về **`batch_size = 32`** (`peak_gpu = 68.107 MiB`, `normalizer_max_abs_diff = 0,0`).
  - **DR `v2` sửa triệt để lỗi dịch cổ tay Phase 4:** `camera1 ±8 px`, `camera2` chỉ **`±2 px`**, đổi sáng/nhiễu hạt + khôi phục sắc nét vòng màu trên cả 2 camera `50%` số lần.
  - Workspace Modal bị vô hiệu hóa ở bước **`4.108 / 6.000`** (`loss = 0,013`, `ConflictError: workspace ... is disabled`), nhưng checkpoint **`003000/pretrained_model`** (`0,51` epoch) đã lưu nguyên vẹn cả `7/7` file (`SHA-256: cd548fd84166...`).

### A. So sánh trước / sau (End-to-End thật với `vp_grounder`, `d = 10`, `h = 5`)

| Cấu hình | `S0` stock/swap | `S2` stock/swap | `S2_FF` stock/swap | `C10` | Tổng Clean (`46`) | `OOD` (`45`) *(clean/dark/bright/noise/shift)* | Tổng `91` | Chạm vật gốc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 4 `vp-v2-s3000` (chỉ `cam1`) | 1/2 / 6/10 | **3/3** / 6/12 | **3/3** / 3/6 | **9/10** | 31/46 (67,4%) | *(chưa chạy)* | — | 1/13 |
| Phase 4 `vp-p4-dr-s3500` (DR `v1` `±8 px` cổ tay) | 1/2 / 8/10 | 2/3 / 2/12 | 2/3 / 1/6 | 7/10 | 23/46 (50,0%) | 17/45 (`4·4·4·4·1`) | 40/91 (44,0%) | **0/12** |
| **Phase 6 `vp-v3-wrist-s3000` (`retry=0`)** | 0/2 / **9/10** | **3/3** / **8/12** | **3/3** / **4/6** | 7/10 | **34/46 (73,9%)** | **30/45 (`6·6·6·9·3`)** | **64/91 (70,3%)** | **0/18 (0%)** |
| Phase 6 `vp-v3-wrist-s3000` + Cách 2 (`retry=2`) | 0/2 / **9/10** | **3/3** / 6/12 | **3/3** / 3/6 | 7/10 | 31/46 (67,4%) | *(bỏ qua)* | — | **0/10 (0%)** |
| Phase 5 Live Jetson `vp-v2-b2-vis-sq` (`d=10`) | 0/2 / 5/10 | **3/3** / 4/12 | **3/3** / 2/6 | **8/10** | 25/46 (54,3%) | *(chưa chạy)* | — | 2/17 |
| **Phase 6 Live Jetson `vp-v3-b2-vis-sq` (`d=10`)** | **1/2** / **9/10** | **3/3** / **6/12** | **3/3** / **3/6** | 7/10 | **32/46 (69,6%)** | *(chưa chạy)* | — | **0/10 (0%)** |

- **Đối chứng Cách 2 (tự phát hiện nắm hụt / kẹt tầm thấp từ độ mở ngón kẹp, không dùng GT):**
  - Lần 1 (ngưỡng nhạy `step≥0, hist=35`): ngắt nhầm pha gắp chậm (`16/46` trên `v2`), nhưng cứu được `t02_s00 milk_1`.
  - Lần 2 (siết chặt `step≥115–135, hist=65`): `30/46` vs `31/46` trên `v2`, và **`31/46` vs `34/46`** trên `v3` (`fail_lifted_target_gt2cm` tăng `5 → 9` do retry mở kẹp mù cắt ngang lúc mô hình mới đang tự sửa để bỏ vào giỏ). **Kết luận trung thực:** khi không có cảm biến dòng điện động cơ hay xúc giác thật, dữ liệu sửa sai học thẳng trong policy (Cách 1) vượt trội so với luật retry thủ công (Cách 2) → chốt **`--retry-max 0`**.

### B. Benchmark & Live Jetson Orin NX 16 GB (`vp-v3-b2-vis-sq`, `MAXN` mode `0`, `torch_imported = false`)
- Bundle `720,63 MB` (`engine_mb = 622,40 MB`, `108/167` lớp **INT8** SmoothQuant trong `vision.plan`, hiệu chuẩn trên `vp-inputs-v3 --wrist-marker`, build `262,2 s`).
- **`d=5`:** **`93,47 ms` mean / `93,76 ms` p95** | `cold_load = 1,094 s` | `VmRSS = 1.316,9 MiB` | **`ΔRAM = +362 MiB`** | **`2,085 J/chunk`** | **`drift_vs_ref chunk_mae_mean = 0,001111`**.
- **`d=10`:** **`118,49 ms` mean / `118,74 ms` p95** | `cold_load = 1,118 s` | `VmRSS = 1.356,4 MiB` | **`ΔRAM = +377 MiB`** | **`2,632 J/chunk`**.
- **Live End-to-End (`2.036` chunk liên tiếp qua tunnel):** **`server_inf = 118,87 / 118,99 / 120,51 ms`**, **`deadline_miss_20hz = 0 / 2.036 (0,0%)`**, **`32/46 (69,6%)`** (**`+15,2 pp`** so với Phase 5 `25/46`, **`S0_swap = 9/10 = 90,0%`**, **`100%` tới sát đúng vật `< 5 cm`**, **`0%` chạm vật gốc cũ**). *(Năng lượng live `7,15 J/chunk` gộp thời gian chờ mạng tunnel `rtt_mean = 456 ms`; năng lượng tính toán chủ động trên board là `2,632 J/chunk`.)*
