"use strict";

const element = id => document.getElementById(id);
const video = element("rollout-video");
const palette = {green: "#82e2ba", blue: "#8eafff", amber: "#edbf79", muted: "#a7b5bc", line: "#303a40"};
const format = (value, decimals, unit = "") => Number.isFinite(value) ? `${value.toFixed(decimals)}${unit}` : "—";

function text(id, value) {
  element(id).textContent = value;
}

function sampleAt(samples, time) {
  return samples.findLast(row => row.ms <= time) ?? samples[0];
}

function draw(canvas, samples, series, end, upper, unit, cursor) {
  const {width, height} = canvas.getBoundingClientRect();
  if (width === 0 || height === 0) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const left = 52, right = width - 23, top = 9, bottom = height - 19;
  const x = value => left + Math.max(0, Math.min(value / end, 1)) * (right - left);
  const y = value => bottom - value / upper * (bottom - top);
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [0, .5, 1]) {
    ctx.strokeStyle = palette.line;
    ctx.beginPath();
    ctx.moveTo(left, y(upper * tick));
    ctx.lineTo(right, y(upper * tick));
    ctx.stroke();
    ctx.fillStyle = palette.muted;
    ctx.fillText(`${upper * tick}${unit}`, left - 4, y(upper * tick));
  }
  ctx.textAlign = "center";
  for (const tick of [0, .5, 1]) ctx.fillText(`${(end * tick / 1000).toFixed(1)}s`, x(end * tick), bottom + 12);

  for (const [key, color] of series) {
    let started = false;
    ctx.beginPath();
    for (const row of samples) {
      if (!Number.isFinite(row[key])) {
        started = false;
      } else if (started) {
        ctx.lineTo(x(row.ms), y(row[key]));
      } else {
        ctx.moveTo(x(row.ms), y(row[key]));
        started = true;
      }
    }
    ctx.strokeStyle = palette[color];
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
  ctx.strokeStyle = palette.muted;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(x(cursor), top);
  ctx.lineTo(x(cursor), bottom);
  ctx.stroke();
}

function showBenchmarks(benchmarks) {
  for (const row of benchmarks) {
    const line = document.createElement("tr");
    if (row.id === "selective-graph-five") line.className = "speed";
    const cells = [row.label, format(row.latency_ms, 2), format(row.gpu_active_bytes / 2 ** 30, 3),
                   format(row.energy_j_per_chunk, 2), `${row.task_successes}/${row.task_episodes}`];
    cells.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      line.append(cell);
    });
    element("benchmark-rows").append(line);
  }
}

function loadReplay({summary, board, steps, benchmarks, object_audit}) {
  text("outcome", summary.success ? "Succeeded" : "Ended");
  text("steps-summary", `${summary.steps} steps · ${summary.trial_limit}-step cap`);
  text("wall", format(summary.wall_seconds, 2, " s"));
  text("model-mean", format(summary.model_ms.mean, 2, " ms"));
  text("rtt-mean", format(summary.client_rtt_ms.mean, 2, " ms"));
  text("model-context", `${summary.model_ms.count} chunks · ${format(summary.model_ms.p95, 2, " ms p95")}`);
  text("task", summary.instruction);
  text("run-config", `Seed ${summary.seed} · Initial state ${summary.init_state} · ${summary.actions_per_chunk} actions per chunk · ${summary.fps} Hz video`);
  element("step-progress").max = summary.steps;
  showBenchmarks(benchmarks);
  text("object-audit-summary", `Original PyTorch on RTX 4050: ${object_audit.reference_successes}/${object_audit.episodes}. ` +
    `Speed-first on Jetson: ${object_audit.speed_successes}/${object_audit.episodes}. ` +
    "Ten canonical tasks, ten matched starts per task, and ten actions before replanning.");

  const predictions = steps.filter(row => "model" in row);
  const clientDuration = steps.at(-1).ms;
  const boardDuration = summary.board_duration_ms;
  const powerMax = Math.ceil(Math.max(...board.map(row => row.power)) / 4) * 4;
  const latencyMax = Math.ceil(Math.max(...predictions.map(row => row.rtt)) / 200) * 200;

  function render() {
    const step = Math.min(summary.steps, Math.floor(video.currentTime * summary.fps));
    const clientTime = step ? steps[step - 1].ms : 0;
    const boardTime = boardDuration * (clientTime / clientDuration);
    const sample = sampleAt(board, boardTime);
    element("step-progress").value = step;
    text("rollout-steps", `${step} / ${summary.steps} steps`);
    text("board-time", `Jetson +${format(sample.ms / 1000, 1, " s")}`);
    text("gpu", format(sample.gpu, 0, "%"));
    text("cpu", format(sample.cpu, 1, "%"));
    text("power", format(sample.power, 1, " W"));
    text("temperature", format(sample.temperature, 1, " °C"));
    text("ram", `${format(sample.ram / 1024, 1)} / ${format(summary.ram_mib / 1024, 1, " GiB")}`);
    draw(element("utilization"), board, [["gpu", "green"], ["cpu", "blue"]], boardDuration, 100, "%", boardTime);
    draw(element("power-trace"), board, [["power", "amber"]], boardDuration, powerMax, " W", boardTime);
    draw(element("latency-trace"), predictions, [["model", "green"], ["rtt", "blue"]], clientDuration, latencyMax, " ms", clientTime);
  }

  video.addEventListener("timeupdate", render);
  video.addEventListener("seeked", render);
  new ResizeObserver(render).observe(element("utilization"));
  render();
}

fetch("replay.json", {credentials: "omit"}).then(response => {
  if (!response.ok) throw new Error(`Cannot load replay data (${response.status})`);
  return response.json();
}).then(loadReplay).catch(() => { element("load-error").hidden = false; });
