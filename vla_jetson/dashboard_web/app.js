"use strict";

const $ = id => document.getElementById(id);
const names = {speed: "Speed-first", memory: "Memory-first", unloaded: "Unloaded"};
const fmt = (number, unit = "", digits = 1) =>
  Number.isFinite(number) ? number.toLocaleString(undefined, {maximumFractionDigits: digits}) + unit : "—";
const gib = number => Number.isFinite(number) ? number / (1024 ** 3) : null;
const text = (id, value) => { $(id).textContent = value; };
let history = [];
let latest = null;
let pending = false;

function pill(id, value, kind = "") {
  const node = $(id);
  node.textContent = value;
  node.className = kind ? "pill " + kind : "pill";
}

function stats(id, entries) {
  $(id).replaceChildren(...entries.map(([label, value]) => {
    const item = document.createElement("div");
    const key = document.createElement("dt");
    const data = document.createElement("dd");
    key.textContent = label;
    data.textContent = value;
    item.append(key, data);
    return item;
  }));
}

function svgNode(tag, attributes = {}, label = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label) node.textContent = label;
  return node;
}

function chart(id, series, unit, fixedMax) {
  const element = $(id);
  const width = Math.max(220, element.clientWidth);
  const right = width - 10, left = 43, bottom = 123, top = 8;
  const svg = svgNode("svg", {viewBox: `0 0 ${width} 147`, "aria-hidden": "true"});
  const times = history.map(row => row.time);
  const values = series.flatMap(([, get]) => history.map(get)).filter(Number.isFinite);
  const tallest = Math.max(1, ...values);
  const magnitude = 10 ** Math.floor(Math.log10(tallest));
  const max = fixedMax || Math.ceil(tallest / magnitude) * magnitude;
  for (let index = 0; index <= 4; index++) {
    const y = top + (bottom - top) * index / 4;
    svg.append(svgNode("line", {x1: left, y1: y, x2: right, y2: y}),
      svgNode("text", {x: left - 7, y: y + 3, "text-anchor": "end"}, fmt(max * (1 - index / 4), unit)));
  }
  if (!values.length) {
    svg.append(svgNode("text", {x: (left + right) / 2, y: 70, "text-anchor": "middle", class: "empty"},
      "Waiting for measured samples"));
  } else {
    const start = times[0], end = times.at(-1);
    const x = stamp => left + (right - left) * (stamp - start) / Math.max(end - start, 1);
    const y = number => bottom - (bottom - top) * number / max;
    for (const [color, get] of series) {
      let previous = false;
      const path = history.map(row => {
        const point = get(row);
        if (!Number.isFinite(point)) { previous = false; return ""; }
        const command = previous ? "L" : "M";
        previous = true;
        return `${command}${x(row.time).toFixed(1)},${y(point).toFixed(1)}`;
      }).join(" ");
      svg.append(svgNode("path", {d: path, class: `series-${color}`}));
      const last = history.at(-1);
      if (Number.isFinite(get(last))) {
        svg.append(svgNode("circle", {cx: x(last.time), cy: y(get(last)), r: 2.7, class: `series-${color}`}));
      }
    }
    const ts = value => new Date(value * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
    svg.append(svgNode("text", {x: left, y: 142}, ts(start)));
    if (end !== start) svg.append(svgNode("text", {x: right, y: 142, "text-anchor": "end"}, ts(end)));
  }
  element.replaceChildren(svg);
}

function graphs() {
  chart("compute-chart", [["green", row => row.board?.gpu_pct], ["blue", row => row.board?.cpu_pct]], "%", 100);
  chart("latency-chart", [["green", row => row.gateway?.model_latency_ms?.p50],
    ["blue", row => row.gateway?.model_latency_ms?.p95]], "ms");
  chart("power-chart", [["amber", row => row.board?.vdd_in_mw == null ? null : row.board.vdd_in_mw / 1000]], "W");
}

function render({sample, control}) {
  if (!sample) return;
  latest = sample;
  const {board, gateway, triton, rollout} = sample;
  const stale = Date.now() / 1000 - sample.time > 8;
  const perf = gateway.model_latency_ms ?? {};
  const edge = gateway.gateway_latency_ms ?? {};
  pill("gateway", stale ? "Gateway · Stale" : `Gateway · ${gateway.live ? "Live" : "Offline"}`,
    !stale && gateway.live ? "ok" : "warn");
  pill("triton", stale ? "Triton · Stale" : `Triton · ${triton.live ? "Live" : "Offline"}`,
    !stale && triton.live ? "ok" : "warn");
  text("freshness", (stale ? "Stale · " : "Updated ") + new Date(sample.time * 1000).toLocaleTimeString());
  text("gpu", fmt(board.gpu_pct, "%", 0));
  text("cpu", fmt(board.cpu_pct, "%"));
  text("gpu-clock", "Frequency · " + fmt(board.gpu_mhz, " MHz"));
  text("cpu-online", "Online cores · " + fmt(board.cpu_online, "", 0));
  text("ram", fmt(board.ram_used_mib == null ? null : board.ram_used_mib / 1024, " GiB"));
  text("ram-available", "Available · " + fmt(gib(board.ram_available_bytes), " GiB"));
  text("power", fmt(board.vdd_in_mw == null ? null : board.vdd_in_mw / 1000, " W"));
  text("thermal", "GPU temperature · " + fmt(board.gpu_temperature_c, " °C"));
  const target = gateway.switch_target || (control?.state === "switching" ? control.target : null);
  pill("profile", names[gateway.profile] ?? "—", gateway.ready ? "ok" : "");
  text("profile-state", target ? `Switching to ${names[target]}` :
    control?.state === "failed" ? `Switch failed · ${control.reason}` :
    gateway.episode_active ? "Episode active · profile locked" :
    gateway.ready ? `Ready · ${gateway.denoising_steps} denoising steps` :
    gateway.profile ? "No model loaded" : "Gateway telemetry unavailable");
  for (const button of document.querySelectorAll("[data-profile]")) {
    const selected = gateway.profile === button.dataset.profile;
    button.classList.toggle("selected", selected);
    button.setAttribute("aria-pressed", String(selected));
    button.disabled = selected || stale || !gateway.profile || Boolean(target) || gateway.episode_active;
  }
  const last = gateway.last_switch;
  text("switch", last ? `Last switch · ${fmt(last.total_ms / 1000, " s", 2)}` : "Last switch · —");
  stats("latency-stats", [["Model mean", fmt(perf.mean, " ms")], ["Model p50", fmt(perf.p50, " ms")],
    ["Model p95", fmt(perf.p95, " ms")], ["Model p99", fmt(perf.p99, " ms")],
    ["Gateway p95", fmt(edge.p95, " ms")], ["Model samples", fmt(perf.count, "", 0)]]);
  const progress = rollout.progress;
  const active = progress?.status === "running" && Date.now() / 1000 - progress.observed_at <= 8;
  const status = progress?.status === "running" ? (active ? "Running" : "Stale") :
    {success: "Success", ended: "Ended", interrupted: "Interrupted"}[progress?.status] ?? "Idle";
  pill("rollout-status", status, active || status === "Success" ? "ok" : status === "Idle" ? "" : "warn");
  text("rollout-task", progress?.task ?? "Waiting for a simulator session");
  $("progress").max = progress?.limit || 1;
  $("progress").value = progress?.step || 0;
  text("rollout-steps", progress ? `${progress.step} / ${progress.limit}` : "—");
  stats("rollout-stats", [["Client RTT mean", fmt(rollout.end_to_end_ms?.mean, " ms")],
    ["Client RTT p95", fmt(rollout.end_to_end_ms?.p95, " ms")],
    ["Transport residual p95", fmt(rollout.transport_residual_ms?.p95, " ms")]]);
  stats("service-stats", [["Predictions attempted", fmt(gateway.request_count, "", 0)],
    ["Error rate · 60 s", fmt(gateway.error_rate_pct, "%")], ["Chunks/s · 60 s", fmt(gateway.chunks_per_second, "", 2)],
    ["Triton pending", fmt(triton.pending, "", 0)], ["Gateway waiting", fmt(gateway.admission_queue_depth, "", 0)],
    ["Inference slot", gateway.busy == null ? "—" : gateway.busy ? "Busy" : "Idle"],
    ["CUDA free", fmt(gib(board.cuda_free_bytes), " GiB")], ["Power mode", board.power_mode ?? "—"],
    ["Last load", fmt(last?.load_ms, " ms")], ["Last unload", fmt(last?.unload_ms, " ms")]]);
  if (sample.time > (history.at(-1)?.time ?? 0)) history.push(sample);
  history = history.filter(row => row.time >= sample.time - Number($("range").value) * 60).slice(-650);
  graphs();
}

async function request(path, options) {
  const response = await fetch(path, {signal: AbortSignal.timeout(5000), ...options});
  if (!response.ok) throw new Error((await response.json()).error ?? response.statusText);
  return response.json();
}

async function snapshot() {
  if (pending) return;
  pending = true;
  try {
    render(await request("/api/snapshot"));
  } catch {
    text("freshness", "Dashboard connection interrupted");
    for (const button of document.querySelectorAll("[data-profile]")) button.disabled = true;
  } finally {
    pending = false;
  }
}

async function loadHistory() {
  try {
    const window = $("range").value;
    const rows = await request("/api/history?minutes=" + window);
    if ($("range").value !== window) return;
    history = rows;
    if (latest && latest.time > (history.at(-1)?.time ?? 0)) history.push(latest);
    graphs();
  } catch {
    text("freshness", "History unavailable");
  }
}

for (const button of document.querySelectorAll("[data-profile]")) {
  button.addEventListener("click", async () => {
    for (const choice of document.querySelectorAll("[data-profile]")) choice.disabled = true;
    try {
      await request("/api/profile", {method: "POST",
        headers: {"Content-Type": "application/json", "X-Edge-Request": "1"},
        body: JSON.stringify({profile: button.dataset.profile})});
      await snapshot();
    } catch (error) {
      text("profile-state", error.message);
    }
  });
}
$("range").addEventListener("change", loadHistory);
window.addEventListener("resize", graphs);
loadHistory();
snapshot();
setInterval(snapshot, 2000);
setInterval(loadHistory, 60_000);
