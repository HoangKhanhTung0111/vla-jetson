"use strict";

(() => {
  const el = id => document.getElementById(id);
  const task = el("pg-task"), profile = el("pg-profile"), frame = el("pg-frame");
  const instruction = el("pg-instruction");
  const active = new Set(["queued", "loading", "running", "resetting", "stopping"]);
  const names = {speed: "Speed-first", memory: "Memory-first"};
  const stages = {queued: "Queued", loading: "Loading model", running: "Running", resetting: "Resetting", ready: "Scene ready",
    completed: "Finished", stopping: "Stopping", stopped: "Stopped", failed: "Failed", instruction_too_long: "Shorten instruction"};
  let state, revision, submitting = false, lastError = "";
  const number = (value, digits, unit) => Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : "—";
  const text = (id, value) => { el(id).textContent = value; };

  function comparison() {
    if (!state) return;
    const rows = state.results[task.value] ?? {};
    const matched = rows.speed && rows.memory && rows.speed.initial_observation_sha256 === rows.memory.initial_observation_sha256;
    text("pg-match", matched ? "Matched initial state" : rows.speed && rows.memory ? "Initial states differ" : "Awaiting both profiles");
    el("pg-match").classList.toggle("ok", Boolean(matched));
    text("pg-comparison-note", matched ? "Same scene, seed and action horizon. Each row is one completed episode."
      : rows.speed && rows.memory ? "The initial observations differ. These runs cannot be treated as matched."
      : "Complete an episode with each profile on the selected task to compare them.");
    el("pg-results").replaceChildren(...Object.entries(names).map(([key, name]) => {
      const row = rows[key], tr = document.createElement("tr");
      const head = document.createElement("th");
      head.scope = "row";
      head.textContent = name;
      tr.append(head);
      for (const value of row ? [row.success ? "Success" : "Ended without success", row.steps, number(row.wall_seconds, 2, "s"),
        number(row.model_ms, 2, "ms"), number(row.rtt_ms, 2, "ms")] : ["—", "—", "—", "—", "—"]) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }));
    const selected = state.tasks[task.value];
    if (selected) {
      text("pg-protocol", `Seed ${selected.seed} · Initial state ${selected.init_state} · Horizon ${selected.horizon}`);
      text("pg-canonical", selected.instruction ?? "Uses the selected scene’s original LIBERO instruction.");
    }
  }

  function render() {
    if (!state) return;
    const {connected, job, gateway, board} = state;
    const busy = active.has(job?.state);
    const waitingForModel = gateway?.switch_target || gateway?.episode_active;
    el("playground").hidden = false;
    text("pg-runner", connected ? "WSL · Connected" : "WSL · Offline");
    el("pg-runner").classList.toggle("ok", connected);
    text("pg-stage", stages[job?.state] ?? "Idle");
    el("pg-stage").classList.toggle("ok", job?.state === "running" || job?.state === "ready");
    for (const selector of [task, profile, instruction]) selector.disabled = busy || submitting;
    el("pg-start").disabled = !connected || busy || submitting || !gateway?.live || Boolean(waitingForModel);
    el("pg-reset").disabled = !connected || busy || submitting || Boolean(waitingForModel);
    el("pg-stop").disabled = !busy || submitting || job.state === "stopping";
    const limit = state.tasks[job?.task]?.limit ?? 1;
    el("pg-progress").max = limit;
    el("pg-progress").value = job?.step ?? 0;
    text("pg-steps", job ? `${job.step} / ${limit}` : "—");
    const result = job?.result;
    const goal = job?.instruction ? "Original task" : "Task";
    const outcome = job?.state === "completed" ? (result?.success ? `${goal} succeeded` : `${goal} goal not reached`)
      : job?.state === "stopped" ? "Stopped by operator or runner safety timeout" : job?.state === "failed" ? "Simulation failed. Check the WSL runner log." : "";
    const caption = job?.instruction ? `Custom instruction · ${job.instruction}` : (job ? state.tasks[job.task].label : "");
    const customTiming = job?.instruction && result ? `Mean model latency ${number(result.model_ms, 2, "ms")}` : "";
    text("pg-outcome", [outcome || (job?.command === "start" ? names[job.profile] : ""), caption, customTiming].filter(Boolean).join(" · "));
    text("pg-details", lastError || (!connected ? "Connect the private WSL runner to enable simulation controls."
      : job?.state === "stopping" ? "Releasing the current simulation. Model loading may finish first."
      : job?.state === "instruction_too_long" ? "The instruction exceeds the model's 48-token limit. Try a shorter command." : ""));
    el("pg-details").classList.toggle("error", Boolean(lastError) || job?.state === "instruction_too_long");
    text("pg-latency", number(job?.model_ms, 1, "ms"));
    text("pg-rtt", number(job?.rtt_ms, 1, "ms"));
    text("pg-gpu", number(board?.gpu_pct, 0, "%"));
    text("pg-ram", number(board?.ram_used_mib == null ? null : board.ram_used_mib / 1024, 1, "GiB"));
    text("pg-power", number(board?.vdd_in_mw == null ? null : board.vdd_in_mw / 1000, 1, "W"));
    text("pg-temp", number(board?.gpu_temperature_c, 1, "°C"));
    if (state.frame_revision !== revision) {
      revision = state.frame_revision;
      if (revision == null) {
        frame.hidden = true;
        frame.removeAttribute("src");
        el("pg-empty").hidden = false;
      } else {
        frame.src = `/api/playground/frame?v=${revision}`;
      }
    }
    comparison();
  }

  frame.addEventListener("load", () => {
    frame.hidden = false;
    el("pg-empty").hidden = true;
  });
  frame.addEventListener("error", () => { revision = undefined; });
  task.addEventListener("change", comparison);

  async function poll() {
    try {
      const reply = await fetch("/api/playground", {signal: AbortSignal.timeout(4000)});
      if (reply.status === 404) return;
      if (!reply.ok) throw new Error("Dashboard connection interrupted");
      state = await reply.json();
      if (!task.options.length) {
        const objects = document.createElement("optgroup");
        objects.label = "LIBERO-Object · Put in the basket";
        for (const [key, value] of Object.entries(state.tasks)) {
          const option = new Option(value.label, key);
          if (value.suite === "libero_object") objects.append(option);
          else task.add(option);
        }
        if (objects.children.length) {
          task.prepend(objects);
          task.value = "object";
        }
      }
      render();
    } catch {
      if (state) {
        state.connected = false;
        render();
      }
    }
    setTimeout(poll, active.has(state?.job?.state) ? 450 : 1300);
  }

  async function send(command) {
    submitting = true;
    lastError = "";
    render();
    try {
      const data = command === "stop" ? {command} : {command, task: task.value, profile: profile.value};
      if (command === "start" && instruction.value.trim()) {
        data.instruction = instruction.value.trim();
        if (new TextEncoder().encode(data.instruction).length > 512) throw new Error("Keep your instruction within 512 UTF-8 bytes.");
      }
      const reply = await fetch("/api/playground", {method: "POST", signal: AbortSignal.timeout(5000),
        headers: {"Content-Type": "application/json", "X-Edge-Request": "1"}, body: JSON.stringify(data)});
      if (!reply.ok) throw new Error((await reply.json()).error);
      state = await (await fetch("/api/playground", {signal: AbortSignal.timeout(4000)})).json();
    } catch (error) {
      lastError = error.message;
    } finally {
      submitting = false;
      render();
    }
  }

  for (const command of ["start", "stop", "reset"]) el(`pg-${command}`).addEventListener("click", () => send(command));
  poll();
})();
