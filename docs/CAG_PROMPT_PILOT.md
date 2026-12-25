# Pilot training-free CAG cho SmolVLA trên LIBERO-Object

Ngày 2026-12-24. Thử nghiệm [kế hoạch CAG](LIBERO_CF_CAG_PLAN.md) trên cùng 12 ca ghép cặp của `libero_object` task 0 (`state 0, 2`, 1 lệnh gốc + 5 lệnh đổi vật, 10 bước flow-matching, horizon 10, tối đa 280 bước) bằng `HuggingFaceVLA/smolvla_libero` trên RTX 4050 local (WSL). Runner: [pilot_cag_smolvla.py](../scripts/pilot_cag_smolvla.py).

## Kiểm tra nhánh bỏ ngôn ngữ (`a_null`)

Áp dụng trộn ở action đầu ra đã giải chuẩn hóa: `a_cag = a_null + ω × (a_cond − a_null)`, dùng chung observation và noise ở cả hai nhánh. Cả hai cách tạo `a_null` đều đạt kiểm tra sanity trên observation thật (`artifacts/cag-prompt-pilot/sanity.json`):

| Chế độ `a_null` | Hữu hạn | `max\|a_cond − a_null\|` | `max\|a_null − a_null(ảnh 0)\|` | Sai số tái tạo `ω=1` | Sai số tái tạo `ω=0` |
| --- | :---: | ---: | ---: | ---: | ---: |
| `mask_zero` (được chọn) | Đạt | 2,041 | 2,011 | `1,19e-7` | `0,0` |
| `empty_prompt` | Đạt | 2,011 | 1,988 | `1,19e-7` | `0,0` |

## Kết quả 5 nhánh ghép cặp (60 episode)

Đã xác minh khớp **60/60** trên `initial_sha256`, `task`, `state`, `seed`, `scene_task`, `horizon`, `prompt` và `target` với đối chứng SmolVLA ở `artifacts/pi05-prompt-pilot/smolvla/`.

| `ω` | Số pass | Lệnh gốc (`task00`) | Đổi vật (`task01,02,05,06,07`) | Bias vật gốc (trên 10 ca đổi) | Đặt nhầm vật khác (trên 10 ca đổi) | Timeout (280 bước) | Latency mean / p95 (ms/chunk) | Peak CUDA (MiB) | Phần tử `\|a\| > 1` | `max\|a\|` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | 1 | 0/2 | 0/10 | 0/10 | 0/10 | 12/12 | 536,0 / 680,6 | 1.217,3 | 7,35% | 1,091 |
| `1.0` | 1 | **2/2** | 0/10 | 2/10 | 5/10 | 8/12 | **517,1 / 651,2** | 1.217,3 | 5,70% | 1,082 |
| `1.25` | 2 | 1/2 | 0/10 | 0/10 | 0/10 | 11/12 | 1.077,6 / 1.384,2 | 1.218,8 | 11,34% | 1,582 |
| `1.5` | 2 | 1/2 | 0/10 | 0/10 | 0/10 | 11/12 | 1.045,5 / 1.216,9 | 1.218,8 | 14,14% | 2,108 |
| `2.0` | 2 | 0/2 | 0/10 | 0/10 | 0/10 | 12/12 | 992,2 / 1.139,9 | 1.218,8 | 14,13% | 3,138 |

## Kết luận và giới hạn

- **Kết quả âm rõ ràng:** Training-free CAG với `ω > 1` có phá vỡ đường tắt thị giác (giảm `swap_wrong_inside` từ `5/10 → 0/10` và `canonical_bias` từ `2/10 → 0/10`), **nhưng không tăng đổi vật (`0/10` ở mọi `ω`)**, làm giảm giữ lệnh gốc (`2/2 → 1/2 → 0/2`), đẩy tỷ lệ action vượt biên `[-1, 1]` từ **5,70% → 14,14%** (`max|a|` vọt lên **3,138**) và tăng latency gần **2×** (Peak CUDA trên RTX 4050 gần như không đổi vì hai pass chạy tuần tự).
- Vì SmolVLA gốc không được huấn luyện với language dropout, hiệu `(a_cond − a_null)` bị khuếch đại quá mạnh thay vì chỉ điều hướng sang vật được yêu cầu.
- Pilot này chạy bằng PyTorch trên RTX 4050 với 12 ca ở một scene (`libero_object` task 0), không thay thế benchmark LIBERO-CF đầy đủ. Dữ liệu thô: `artifacts/cag-prompt-pilot/omega-*/`.
