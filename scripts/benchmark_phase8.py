"""Run an ABBA comparison of the complete monitoring stack on a dedicated Triton instance."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from scripts.summarize_edge import benchmark
from vla_jetson.dashboard import authorization
from vla_jetson.libero_rollout import write_json

ORDER = (False, True, True, False)


def terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start(cleanup, path, module, arguments):
    log = cleanup.enter_context(path.open("wb"))
    process = subprocess.Popen([sys.executable, "-u", "-m", module, *map(str, arguments)],
                               stdout=log, stderr=subprocess.STDOUT)
    cleanup.callback(terminate, process)
    return process


def wait_for(request, process):
    deadline = monotonic() + 20
    while monotonic() < deadline and process.poll() is None:
        try:
            with urlopen(request, timeout=1) as response:
                response.read()
            return
        except OSError:
            sleep(.2)
    raise RuntimeError("Benchmark service did not become live")


def viewer(request, stop, counts):
    while not stop.is_set():
        try:
            with urlopen(request, timeout=1) as response:
                response.read()
            counts["successful_polls"] += 1
        except OSError:
            counts["poll_errors"] += 1
        stop.wait(2)


def cpu_ticks(pid):
    parts = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    return int(parts[11]) + int(parts[12])


def dashboard_resources(process, ticks, elapsed, counts):
    import os

    rss = int(Path(f"/proc/{process.pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return counts | {"rss_bytes": rss, "mean_process_cpu_pct":
                     100 * (cpu_ticks(process.pid) - ticks) / os.sysconf("SC_CLK_TCK") / elapsed}


def trial(args, index, enabled):
    directory = args.output / f"{index}-{'on' if enabled else 'off'}"
    directory.mkdir()
    with ExitStack() as cleanup:
        gateway = start(cleanup, directory / "gateway.log", "vla_jetson.edge_service",
                        ["--port", args.gateway_port, "--metrics-port", args.gateway_metrics_port,
                         "--triton-port", args.triton_port, *(["--telemetry"] if enabled else [])])
        wait_for(f"http://127.0.0.1:{args.gateway_metrics_port}/livez", gateway)
        if enabled:
            dashboard = start(cleanup, directory / "dashboard.log", "vla_jetson.dashboard",
                              ["--port", args.dashboard_port, "--gateway-port", args.gateway_port,
                               "--gateway-metrics-port", args.gateway_metrics_port,
                               "--triton-http-port", args.triton_port, "--triton-metrics-port", args.triton_metrics_port,
                               "--database", directory / "history.sqlite", "--token-file", args.token_file, "--cuda-memory"])
            request = Request(f"http://127.0.0.1:{args.dashboard_port}/api/snapshot",
                              headers={"Authorization": authorization(args.token_file).decode()})
            wait_for(request, dashboard)
            counts = {"successful_polls": 0, "poll_errors": 0}
            stop = Event()
            thread = Thread(target=viewer, args=(request, stop, counts), daemon=True)
            thread.start()
            cleanup.callback(lambda: (stop.set(), thread.join(timeout=2)))
            ticks = cpu_ticks(dashboard.pid)
        began = monotonic()
        subprocess.run([sys.executable, "-u", "-m", "scripts.benchmark_edge", "--port", str(args.gateway_port),
                        "--repeats", str(args.repeats), "--board-sampling", "--probes", "3",
                        "--output", str(directory / "replay")], check=True)
        elapsed = monotonic() - began
        usage = dashboard_resources(dashboard, ticks, elapsed, counts) if enabled else None
    return {"monitoring": enabled, "replay_seconds": elapsed, "dashboard": usage,
            "replay": benchmark(directory / "replay", Path("artifacts/phase65/timing/round-0"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--gateway-port", type=int, default=28746)
    parser.add_argument("--gateway-metrics-port", type=int, default=28747)
    parser.add_argument("--dashboard-port", type=int, default=9750)
    parser.add_argument("--triton-port", type=int, default=18810)
    parser.add_argument("--triton-metrics-port", type=int, default=18812)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    trials = []
    for index, enabled in enumerate(ORDER):
        print(f"Run {index + 1}: {'monitoring on' if enabled else 'monitoring off'}", flush=True)
        trials.append(trial(args, index, enabled))
        write_json(args.output / "summary.json", {"runs": trials})


if __name__ == "__main__":
    main()
