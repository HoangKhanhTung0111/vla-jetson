"""Interactive local web demo for Two-Stage Visual-Prompted Edge VLA (vp-v3-wrist-s3000).

Runs inside WSL with MUJOCO_GL=egl PYOPENGL_PLATFORM=egl and zero extra pip dependencies.
Usage:
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=. python -m scripts.vp_demo_web --port 7860
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from time import perf_counter

import cv2
import numpy as np
import torch

from scripts.vp_eval_closed_loop import (
    RemotePolicyBackend,
    VisualPromptSmolVLABackend,
    _apply_ood_wire,
    _cached_sensor,
    _estimate_p_est_from_rgbd,
)
from scripts.vp_grounder import VisualPromptGrounder
from scripts.vp_visual_prompt import (
    FIXED_VP_PROMPT,
    draw_visual_prompt,
    draw_wrist_prompt_if_visible,
)
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import SIZE

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visual-Prompted Edge VLA — Interactive Demo</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131a2e;
    --panel-2: #19233d;
    --border: #263357;
    --text: #e8eefc;
    --muted: #98a6c8;
    --accent: #6c8cff;
    --accent-2: #ff3cc7;
    --ok: #2bd576;
    --fail: #ff5b6e;
    --warn: #f7c948;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at top right, #1b2447 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 0.88rem; margin-top: 4px; }
  .pill {
    background: rgba(108,140,255,0.14); border: 1px solid rgba(108,140,255,0.35);
    color: #c8d6ff; padding: 6px 12px; border-radius: 999px; font-size: 0.8rem;
  }
  .grid { display: grid; grid-template-columns: 380px 1fr; gap: 16px; }
  @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.28);
  }
  label { display: block; font-size: 0.82rem; color: var(--muted); margin: 12px 0 6px; font-weight: 600; }
  select, input[type="text"] {
    width: 100%; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; font-size: 0.94rem; outline: none;
  }
  select:focus, input[type="text"]:focus { border-color: var(--accent); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .chip {
    background: var(--panel-2); border: 1px solid var(--border); color: #cbd7f7;
    border-radius: 999px; padding: 5px 10px; font-size: 0.77rem; cursor: pointer;
    transition: all 0.15s ease;
  }
  .chip:hover { border-color: var(--accent-2); color: #fff; }
  .btn-run {
    width: 100%; margin-top: 14px; padding: 12px 16px; border: none; border-radius: 10px;
    background: linear-gradient(135deg, #5d7dff, #d938b0);
    color: #fff; font-weight: 700; font-size: 0.96rem; cursor: pointer;
    transition: transform 0.1s ease, opacity 0.15s ease;
  }
  .btn-run:disabled { opacity: 0.5; cursor: wait; }
  .btn-run:active:not(:disabled) { transform: scale(0.99); }
  .preview-box {
    margin-top: 12px; border-radius: 10px; overflow: hidden;
    border: 1px solid var(--border); background: #070a14;
  }
  .preview-box img { width: 100%; display: block; }
  .obj-list {
    margin-top: 8px; font-size: 0.8rem; color: var(--muted); line-height: 1.45;
  }
  .stage-head {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px;
  }
  .badge {
    padding: 5px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
  }
  .badge.ok { background: rgba(43,213,118,0.16); border-color: rgba(43,213,118,0.5); color: var(--ok); }
  .badge.fail { background: rgba(255,91,110,0.16); border-color: rgba(255,91,110,0.5); color: var(--fail); }
  .badge.run { background: rgba(247,201,72,0.16); border-color: rgba(247,201,72,0.5); color: var(--warn); }
  .canvas-box {
    position: relative; background: #050812; border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden; aspect-ratio: 2 / 1;
    display: flex; align-items: center; justify-content: center;
  }
  .canvas-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .cam-labels {
    display: grid; grid-template-columns: 1fr 1fr; text-align: center;
    font-size: 0.78rem; color: var(--muted); margin-top: 6px;
  }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 12px;
  }
  .ctrl-btn {
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem;
  }
  .controls input[type="range"] { flex: 1; min-width: 140px; }
  .metrics {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px;
  }
  @media (max-width: 640px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
  .metric {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px;
  }
  .metric .k { font-size: 0.73rem; color: var(--muted); }
  .metric .v { font-size: 1rem; font-weight: 700; margin-top: 3px; word-break: break-word; }
  .note {
    margin-top: 14px; font-size: 0.8rem; color: var(--muted);
    background: rgba(255,255,255,0.03); border-radius: 10px; padding: 10px 12px;
    border: 1px solid var(--border); line-height: 1.5;
  }
  .status-line { font-size: 0.82rem; color: var(--muted); margin-top: 8px; min-height: 1.2em; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Two-Stage Visual-Prompted Edge VLA — Demo</h1>
      <div class="sub">System 2 (OWLv2 + CLIP + DINOv2-small 1-shot) → Dual-Camera RGB-D Marker → System 1 (<code>vp-v3-wrist-s3000</code>)</div>
    </div>
    <div class="pill" id="modelPill">Đang tải mô hình...</div>
  </header>

  <div class="grid">
    <div class="card">
      <label for="sceneSel">1. Chọn cảnh mô phỏng (LIBERO-Object)</label>
      <select id="sceneSel"></select>
      <div class="preview-box"><img id="scenePreview" alt="Scene preview" /></div>
      <div class="obj-list" id="sceneObjs"></div>

      <label for="promptInput">2. Nhập lệnh tự do (tiếng Anh, từ đồng nghĩa bất kỳ)</label>
      <input id="promptInput" type="text" value="pick up the milk and place it in the basket" placeholder="Ví dụ: grab the dairy carton" />
      <div class="chips" id="chipBar">
        <button class="chip" type="button" data-p="grab the dairy carton">dairy carton</button>
        <button class="chip" type="button" data-p="pick up the red pasta sauce can">red pasta sauce can</button>
        <button class="chip" type="button" data-p="fetch the ranch bottle">ranch bottle</button>
        <button class="chip" type="button" data-p="bring the yellow butter stick to the basket">yellow butter stick</button>
        <button class="chip" type="button" data-p="pick up the soup tin">soup tin</button>
        <button class="chip" type="button" data-p="take the cream cheese box">cream cheese box</button>
      </div>

      <label for="oodSel">3. Điều kiện môi trường (OOD)</label>
      <select id="oodSel">
        <option value="clean">clean (mặc định)</option>
        <option value="dark_0.65">dark_0.65 (tối 65%)</option>
        <option value="bright_1.35">bright_1.35 (chói sáng 135%)</option>
        <option value="noise_s10">noise_s10 (nhiễu hạt)</option>
        <option value="shift_8px">shift_8px (lệch khung hình 8 px)</option>
      </select>

      <label for="stepsSel">4. Số bước tối đa (20 Hz)</label>
      <select id="stepsSel">
        <option value="280">280 bước — 14 giây (chuẩn LIBERO)</option>
        <option value="400" selected>400 bước — 20 giây (khuyên dùng)</option>
        <option value="500">500 bước — 25 giây</option>
      </select>

      <button class="btn-run" id="runBtn" type="button">▶ Chạy cánh tay Panda</button>
      <div class="status-line" id="statusLine"></div>
    </div>

    <div class="card">
      <div class="stage-head">
        <strong>Kết quả điều khiển vòng kín (20 FPS)</strong>
        <span class="badge" id="resultBadge">Chưa chạy</span>
      </div>
      <div class="canvas-box">
        <img id="rolloutImg" alt="Rollout playback" />
      </div>
      <div class="cam-labels">
        <span>Table Camera (<code>camera1</code>) + Visual Marker</span>
        <span>Wrist Camera (<code>camera2</code>) + RGB-D Marker</span>
      </div>
      <div class="controls">
        <button class="ctrl-btn" id="playBtn" type="button" disabled>Pause</button>
        <input id="scrubber" type="range" min="0" max="0" value="0" disabled />
        <span id="frameLabel" style="font-size:0.82rem;color:var(--muted);min-width:74px;text-align:right;">0 / 0</span>
        <select id="speedSel" style="width:auto;padding:6px 10px;">
          <option value="1">1× (20 Hz)</option>
          <option value="0.5">0.5×</option>
          <option value="2">2×</option>
        </select>
      </div>

      <div class="metrics">
        <div class="metric"><div class="k">Grounder nhận diện</div><div class="v" id="mSku">—</div></div>
        <div class="metric"><div class="k">Điểm route / match</div><div class="v" id="mScore">—</div></div>
        <div class="metric"><div class="k">Grounder / Policy</div><div class="v" id="mLat">—</div></div>
        <div class="metric"><div class="k">Số bước / Vật trong giỏ</div><div class="v" id="mEnd">—</div></div>
      </div>

      <div class="note" id="modeNote">
        <strong>Lưu ý trung thực:</strong> Demo chạy trực tiếp trên RTX 4050 (chế độ <code>denoising_steps=10, horizon=5</code>).
        System 2 hiểu câu lệnh tiếng Anh tự do và từ đồng nghĩa cho <strong>10 vật thể trong LIBERO-Object</strong>
        (<em>alphabet soup, bbq sauce, butter, chocolate pudding, cream cheese, ketchup, milk, orange juice, salad dressing, tomato sauce</em>);
        tỷ lệ gắp thành công thực tế đạt khoảng <strong>70%–90%</strong> tùy góc đặt vật và điều kiện nhiễu.
      </div>
    </div>
  </div>
</div>

<script>
let scenes = [];
let frames = [];
let frameIdx = 0;
let playing = false;
let timer = null;

const sceneSel = document.getElementById('sceneSel');
const scenePreview = document.getElementById('scenePreview');
const sceneObjs = document.getElementById('sceneObjs');
const promptInput = document.getElementById('promptInput');
const oodSel = document.getElementById('oodSel');
const stepsSel = document.getElementById('stepsSel');
const runBtn = document.getElementById('runBtn');
const statusLine = document.getElementById('statusLine');
const resultBadge = document.getElementById('resultBadge');
const rolloutImg = document.getElementById('rolloutImg');
const playBtn = document.getElementById('playBtn');
const scrubber = document.getElementById('scrubber');
const frameLabel = document.getElementById('frameLabel');
const speedSel = document.getElementById('speedSel');

function updateScenePreview() {
  const s = scenes.find(x => x.scene_id === sceneSel.value);
  if (!s) return;
  scenePreview.src = 'data:image/jpeg;base64,' + s.preview_b64;
  sceneObjs.innerHTML = '<strong>Vật trên bàn:</strong> ' + s.objects.map(o => o.replace(/_1$/, '').replace(/_/g, ' ')).join(', ')
    + '<br><strong>Nhiệm vụ gốc:</strong> ' + s.canonical_goal.replace(/_1$/, '').replace(/_/g, ' ');
  if (!frames.length) rolloutImg.src = scenePreview.src;
}

function stopPlayback() {
  playing = false;
  if (timer) { clearInterval(timer); timer = null; }
  playBtn.textContent = 'Play';
}

function showFrame(i) {
  if (!frames.length) return;
  frameIdx = Math.max(0, Math.min(frames.length - 1, i));
  rolloutImg.src = 'data:image/jpeg;base64,' + frames[frameIdx];
  scrubber.value = String(frameIdx);
  frameLabel.textContent = `${frameIdx + 1} / ${frames.length}`;
}

function startPlayback() {
  if (!frames.length) return;
  stopPlayback();
  playing = true;
  playBtn.textContent = 'Pause';
  const spd = parseFloat(speedSel.value) || 1;
  // Captured every 2 sim steps -> 10 captured frames/sec at 20 Hz real time.
  const intervalMs = Math.max(25, Math.round(100 / spd));
  timer = setInterval(() => {
    if (frameIdx + 1 < frames.length) {
      showFrame(frameIdx + 1);
    } else {
      stopPlayback();
    }
  }, intervalMs);
}

playBtn.addEventListener('click', () => {
  if (playing) stopPlayback();
  else {
    if (frameIdx >= frames.length - 1) frameIdx = 0;
    startPlayback();
  }
});
scrubber.addEventListener('input', () => { stopPlayback(); showFrame(parseInt(scrubber.value, 10)); });
speedSel.addEventListener('change', () => { if (playing) startPlayback(); });
sceneSel.addEventListener('change', updateScenePreview);
document.querySelectorAll('.chip').forEach(btn => {
  btn.addEventListener('click', () => { promptInput.value = btn.dataset.p; });
});

async function loadScenes() {
  const res = await fetch('/api/scenes');
  const data = await res.json();
  scenes = data.scenes;
  const pill = document.getElementById('modelPill');
  pill.textContent = `${data.device} • ${data.denoising_steps} bước khử nhiễu`;
  if (data.backend_mode === 'jetson_remote') {
    pill.style.background = 'rgba(43,213,118,0.16)';
    pill.style.borderColor = 'rgba(43,213,118,0.5)';
    pill.style.color = '#2bd576';
    const note = document.getElementById('modeNote');
    if (note) {
      note.innerHTML = '<strong>LIVE Hardware-in-the-Loop (Jetson Orin NX 16 GB):</strong> Suy luận System 1 (<code>vp-v3-b2-vis-sq</code>, C++/CUDA TensorRT INT8/FP16, <code>torch=False</code>) đang chạy <strong>trực tiếp trên Jetson thật</strong> qua SSH/HTTP; laptop chạy mô phỏng LIBERO/MuJoCo + System 2 (<code>vp_grounder</code>). Con số trong ngoặc <code>RTT</code> là tổng thời gian khứ hồi cả mạng Tailscale.';
    }
  }
  sceneSel.innerHTML = scenes.map(s => `<option value="${s.scene_id}">${s.label}</option>`).join('');
  sceneSel.value = scenes.some(s => s.scene_id === 't00_s02') ? 't00_s02' : scenes[0].scene_id;
  updateScenePreview();
}

runBtn.addEventListener('click', async () => {
  const prompt = promptInput.value.trim();
  if (!prompt) { statusLine.textContent = 'Vui lòng nhập câu lệnh.'; return; }
  stopPlayback();
  runBtn.disabled = true;
  resultBadge.className = 'badge run';
  resultBadge.textContent = 'Đang chạy...';
  statusLine.textContent = 'Đang tìm vật bằng System 2 và điều khiển tay Panda (mất ~10–25 giây)...';
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scene_id: sceneSel.value,
        prompt,
        ood: oodSel.value,
        max_steps: parseInt(stepsSel.value, 10) || 400,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Server error');

    frames = data.frames_b64 || [];
    scrubber.max = String(Math.max(0, frames.length - 1));
    scrubber.disabled = frames.length === 0;
    playBtn.disabled = frames.length === 0;

    document.getElementById('mSku').textContent = data.routed_sku || 'NONE';
    document.getElementById('mScore').textContent = `${data.route_score ?? '—'} / ${data.match_score ?? '—'}`;
    document.getElementById('mLat').textContent = data.network_rtt_ms != null
      ? `${data.grounder_ms} ms / ${data.policy_mean_ms} ms (RTT ${data.network_rtt_ms} ms)`
      : `${data.grounder_ms} ms / ${data.policy_mean_ms} ms`;
    const insideTxt = (data.inside && data.inside.length) ? data.inside.map(x => x.replace(/_1$/, '')).join(', ') : 'trống';
    document.getElementById('mEnd').textContent = `${data.steps} • [${insideTxt}]`;

    if (data.success) {
      resultBadge.className = 'badge ok';
      resultBadge.textContent = 'SUCCESS ✓';
    } else {
      resultBadge.className = 'badge fail';
      resultBadge.textContent = 'FAIL ✗';
    }
    statusLine.textContent = `Hoàn tất trong ${data.elapsed_s}s (${frames.length} khung hình phát lại).`;
    frameIdx = 0;
    showFrame(0);
    startPlayback();
  } catch (err) {
    resultBadge.className = 'badge fail';
    resultBadge.textContent = 'LỖI';
    statusLine.textContent = String(err);
  } finally {
    runBtn.disabled = false;
  }
});

loadScenes().catch(err => { statusLine.textContent = 'Không tải được danh sách cảnh: ' + err; });
</script>
</body>
</html>
"""


def _jpg_b64(rgb: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class DemoRuntime:
    def __init__(self, args: argparse.Namespace):
        self.lock = threading.Lock()
        self.horizon = args.horizon
        self.denoising_steps = args.denoising_steps
        self.pack_dir = args.pack_dir.resolve()
        manifest = json.loads((self.pack_dir / "manifest.json").read_text(encoding="utf-8"))
        self.scenes_meta = manifest["scenes"]
        self.scene_catalog = []
        for sid in sorted(self.scenes_meta.keys()):
            sm = self.scenes_meta[sid]
            bgr = cv2.imread(str(self.pack_dir / sm["wire_png"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
            objs = sorted(k for k in sm.get("objects", {}).keys() if k != "basket_1")
            canon = sm.get("canonical_target", "")
            self.scene_catalog.append({
                "scene_id": sid,
                "task_id": int(sm["task_id"]),
                "state": int(sm["state"]),
                "canonical_goal": canon,
                "objects": objs,
                "label": f"{sid} — gốc: {canon.replace('_1', '').replace('_', ' ')}",
                "preview_b64": _jpg_b64(rgb, quality=82),
            })

        print("Loading System 2 VisualPromptGrounder...", flush=True)
        self.grounder = VisualPromptGrounder(args.gallery_dir, clip_on_cpu=True)
        if args.remote_port > 0:
            self.is_remote = True
            print(f"Connecting System 1 to LIVE Jetson ({args.remote_ssh or args.remote_host}:{args.remote_port})...", flush=True)
            self.backend = RemotePolicyBackend(
                args.remote_host, args.remote_port, horizon=args.horizon, ssh_target=args.remote_ssh
            )
            self.denoising_steps = int(self.backend.info.get("denoising_steps", args.denoising_steps))
            rt = self.backend.info.get("runtime", "trt-cpp")
            ti = self.backend.info.get("torch_imported", False)
            self.device_name = f"LIVE Jetson Orin NX ({rt}, torch={ti})"
        else:
            self.is_remote = False
            print(f"Loading System 1 SmolVLA ({args.model_dir})...", flush=True)
            self.backend = VisualPromptSmolVLABackend(
                args.model_dir, args.backbone_dir, horizon=args.horizon, denoising_steps=args.denoising_steps
            )
            self.device_name = self.backend.info["device"]
        self.step_cap = 400

    def run_demo(self, scene_id: str, prompt: str, ood_cond: str = "clean", max_steps: int = 400) -> dict:
        if scene_id not in self.scenes_meta:
            raise ValueError(f"Unknown scene_id: {scene_id}")
        if ood_cond not in ("clean", "dark_0.65", "bright_1.35", "noise_s10", "shift_8px"):
            raise ValueError(f"Unsupported OOD condition: {ood_cond}")
        eff_steps = max(100, min(600, int(max_steps)))
        sm = self.scenes_meta[scene_id]
        task_id = int(sm["task_id"])
        state = int(sm["state"])
        seed = 42 + state

        with self.lock:
            t_all = perf_counter()
            env, _ = make_env("libero_object", task_id=task_id, init_state=state)
            try:
                raw, _ = env.reset(seed=seed)
                native = env._env.env
                if hasattr(native, "horizon"):
                    native.horizon = max(int(native.horizon), eff_steps + 20)
                if hasattr(env._env, "horizon"):
                    env._env.horizon = max(int(env._env.horizon), eff_steps + 20)
                sim = native.sim
                relation, goal, destination = native.parsed_problem["goal_state"][0]

                first = adapt_observation(raw, prompt, seed, 0)
                first_wire = np.frombuffer(first.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                first_wire_p = _apply_ood_wire(first_wire, ood_cond, seed, 0, 0)

                upright_p = np.ascontiguousarray(first_wire_p[:, ::-1])
                g = self.grounder.ground(upright_p, prompt)
                routed_sku = g["routed_sku"]
                routed_key = f"{routed_sku.replace(' ', '_')}_1" if routed_sku else None
                target_obj = routed_key if (routed_key and routed_key in native.objects_dict) else None
                marker_uv = (float(g["center_uv_wire"][0]), float(g["center_uv_wire"][1])) if g["center_uv_wire"] else None
                p_est = _estimate_p_est_from_rgbd(sim, marker_uv, ood_cond) if marker_uv is not None else None

                cameras = []
                if self.horizon > 1:
                    for name in env.camera_name:
                        sensor = native._observables[name]
                        orig = sensor._sensor
                        cameras.append((sensor, orig, _cached_sensor(orig, raw["pixels"][env.camera_name_mapping[name]])))

                frames_b64: list[str] = []
                chunk = None
                has_descended = False
                success_settle = 0
                policy_lats: list[float] = []
                prev_sinf = len(self.backend.server_inf_ms) if self.is_remote else 0
                step = 0

                def _append_frame(raw_f, step_idx: int, eef_z: float, descended: bool) -> None:
                    obs_vis = adapt_observation(raw_f, prompt, seed, step_idx)
                    c1_raw = np.frombuffer(obs_vis.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                    c1_vis = _apply_ood_wire(c1_raw, ood_cond, seed, step_idx, 0)
                    if marker_uv is not None:
                        c1_vis = draw_visual_prompt(c1_vis, marker_uv[0], marker_uv[1])
                    c2_raw = np.frombuffer(obs_vis.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                    c2_vis = _apply_ood_wire(c2_raw, ood_cond, seed, step_idx, 1)
                    if p_est is not None:
                        c2_vis, _ = draw_wrist_prompt_if_visible(c2_vis, sim, p_est, eef_z, descended, size=SIZE)
                    frames_b64.append(_jpg_b64(np.concatenate([c1_vis, c2_vis], axis=1), quality=78))

                try:
                    for step in range(eff_steps):
                        raw_fmt = raw if step == 0 else env._format_raw_obs(raw)
                        cur_eef_z = float(raw_fmt["robot_state"]["eef"]["pos"][2])
                        if cur_eef_z < 0.145:
                            has_descended = True

                        if step % self.horizon == 0:
                            obs = first if step == 0 else adapt_observation(raw_fmt, prompt, seed, step)
                            c1 = np.frombuffer(obs.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                            c2 = np.frombuffer(obs.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                            c1_p = first_wire_p if step == 0 else _apply_ood_wire(c1, ood_cond, seed, step, 0)
                            c2_p = _apply_ood_wire(c2, ood_cond, seed, step, 1)
                            c1_in = draw_visual_prompt(c1_p, marker_uv[0], marker_uv[1]) if marker_uv is not None else c1_p
                            if p_est is not None:
                                c2_p, _ = draw_wrist_prompt_if_visible(c2_p, sim, p_est, cur_eef_z, has_descended, size=SIZE)
                            t0 = perf_counter()
                            chunk = self.backend.predict(obs, cam1_override=c1_in, cam2_override=c2_p, task_override=FIXED_VP_PROMPT)
                            policy_lats.append((perf_counter() - t0) * 1000.0)

                        if step % 2 == 0 or step == eff_steps - 1:
                            _append_frame(raw_fmt, step, cur_eef_z, has_descended)

                        action = chunk[step % self.horizon]
                        # Keep live frames every step for smooth playback, cache none when rendering video.
                        for sensor, orig, _ in cameras:
                            sensor._sensor = orig
                        raw, _, _done, _ = env._env.step(action)
                        if target_obj and native._eval_predicate([relation, target_obj, destination]):
                            success_settle += 1
                            if success_settle >= 4:
                                raw_end = env._format_raw_obs(raw)
                                end_eef_z = float(raw_end["robot_state"]["eef"]["pos"][2])
                                _append_frame(raw_end, step + 1, end_eef_z, has_descended or end_eef_z < 0.145)
                                break
                        else:
                            success_settle = 0
                finally:
                    for sensor, orig, _ in cameras:
                        sensor._sensor = orig

                inside = [
                    obj for obj in native.objects_dict
                    if obj != "basket_1" and native._eval_predicate([relation, obj, destination])
                ]
                success = bool(target_obj and (target_obj in inside))
                if self.is_remote:
                    ep_sinf = self.backend.server_inf_ms[prev_sinf:]
                    policy_mean_ms = round(float(np.mean(ep_sinf)), 1) if ep_sinf else 0.0
                    network_rtt_ms = round(float(np.mean(policy_lats)), 1) if policy_lats else 0.0
                else:
                    policy_mean_ms = round(float(np.mean(policy_lats)), 1) if policy_lats else 0.0
                    network_rtt_ms = None
                return {
                    "scene_id": scene_id,
                    "prompt": prompt,
                    "ood": ood_cond,
                    "routed_sku": routed_sku,
                    "target_obj": target_obj,
                    "route_score": round(float(g["route_score"]), 3) if g.get("route_score") is not None else None,
                    "match_score": round(float(g["match_score"]), 3) if g.get("match_score") is not None else None,
                    "grounder_ms": round(float(g["total_ms"]), 1),
                    "policy_mean_ms": policy_mean_ms,
                    "network_rtt_ms": network_rtt_ms,
                    "backend_mode": "jetson_remote" if self.is_remote else "local_pytorch",
                    "steps": step + 1,
                    "inside": inside,
                    "success": success,
                    "elapsed_s": round(perf_counter() - t_all, 1),
                    "frames_b64": frames_b64,
                }
            finally:
                env.close()


def make_handler(runtime: DemoRuntime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[demo] {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/scenes":
                self._send_json(200, {
                    "device": runtime.device_name,
                    "backend_mode": "jetson_remote" if runtime.is_remote else "local_pytorch",
                    "denoising_steps": runtime.denoising_steps,
                    "horizon": runtime.horizon,
                    "scenes": runtime.scene_catalog,
                })
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/run":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                res = runtime.run_demo(
                    scene_id=str(payload["scene_id"]),
                    prompt=str(payload["prompt"]).strip(),
                    ood_cond=str(payload.get("ood", "clean")),
                    max_steps=int(payload.get("max_steps", 400)),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/vp-vla/phase6/vp-v3-wrist-s3000/pretrained_model"))
    parser.add_argument("--backbone-dir", type=Path, default=Path("artifacts/alt-checkpoints/smolvla-libero-plus/backbone"))
    parser.add_argument("--gallery-dir", type=Path, default=Path("artifacts/vp-vla/phase1/gallery_state5"))
    parser.add_argument("--pack-dir", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--remote-host", default="127.0.0.1")
    parser.add_argument("--remote-port", type=int, default=0)
    parser.add_argument("--remote-ssh", default=None)
    args = parser.parse_args()

    torch.set_num_threads(2)
    runtime = DemoRuntime(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"DEMO_READY on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
