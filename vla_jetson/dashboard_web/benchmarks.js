"use strict";

function showRows(id, rows) {
  const body = document.getElementById(id);
  for (const values of rows) {
    const row = body.insertRow();
    for (const [index, value] of values.entries()) {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    }
  }
}

const successRate = (passed, total) => `${passed}/${total} (${Math.round(100 * passed / total)}%)`;

async function loadBenchmarks() {
  try {
    const response = await fetch("benchmark-data.json");
    if (!response.ok) throw new Error("No benchmark receipt");
    const data = await response.json();
    showRows("runtime-results", data.runtime.map(row => [row.label, row.latency_ms.toFixed(2),
      row.board_ram_mib.toLocaleString("en"), (row.gpu_active_bytes / 2 ** 30).toFixed(3),
      (row.deployable_bytes / 10 ** 9).toFixed(2), row.energy_j_per_chunk.toFixed(2),
      successRate(row.task_successes, row.task_episodes)]));
    const objectRow = (label, row) => [label, successRate(row.reference_successes, row.episodes),
      successRate(row.speed_successes, row.episodes)];
    showRows("object-outcomes", data.object_quality.rows.map(row => objectRow(row.task, row)));
    showRows("object-totals", [objectRow("Overall", data.object_quality.totals)]);
  } catch {
    document.getElementById("benchmark-error").hidden = false;
  }
}

loadBenchmarks();
