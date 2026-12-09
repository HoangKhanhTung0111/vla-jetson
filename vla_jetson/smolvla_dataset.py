"""Load aligned observation/target windows from pinned LeRobot v2.1 episodes."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

from .smolvla_assets import CAMERAS, DATASET_REPO, DATASET_REVISION, EPISODES, dataset_files, download

REFERENCE_EPISODES = tuple(range(3, 10))


@dataclass
class Observation:
    episode: int
    frame: int
    task: str
    state: list[float]
    frames: dict
    target: list[list[float]]


def measured_starts(length: int, horizon: int, count: int) -> list[int]:
    last_start = length - horizon
    if horizon < 1 or count < 1 or last_start < count + 1:
        raise ValueError("Episode is too short for distinct interior windows")
    return [(index + 1) * last_start // (count + 1) for index in range(count)]


def decode_frames(path: Path, timestamps: dict[int, float], fps: float) -> dict:
    import av

    images = {}
    with av.open(str(path)) as container:
        first_time = None
        for index, frame in enumerate(container.decode(video=0)):
            if frame.time is None:
                raise ValueError(f"Video has no presentation timestamp: {path.name}")
            if first_time is None:
                first_time = frame.time
            if index in timestamps:
                if abs(frame.time - first_time - timestamps[index]) > 0.5 / fps:
                    raise ValueError(f"Video timestamp disagrees with parquet at frame {index}")
                images[index] = frame.to_ndarray(format="rgb24")
                if len(images) == len(timestamps):
                    return images
    raise ValueError(f"Video ended before all requested frames in {path.name}")


def load_observations(root: Path, horizon: int, warmups: int, per_episode: int) -> tuple:
    import pyarrow.parquet as parquet

    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1":
        raise ValueError("Expected LeRobot dataset format v2.1")
    fps = info["fps"]
    feature_names = info["features"]["action"]["names"]
    if len(feature_names) != 6 or feature_names != info["features"]["observation.state"]["names"]:
        raise ValueError("Recorded state and action joints must have the same six dimensions")
    tasks = {}
    for line in (root / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        tasks[record["task_index"]] = record["task"]

    warmup_examples, measured_examples = [], []
    columns = ["episode_index", "frame_index", "timestamp", "task_index", "observation.state", "action"]
    for episode in EPISODES:
        table, videos = dataset_files(episode)
        rows = parquet.read_table(root / table, columns=columns).to_pylist()
        for index, row in enumerate(rows):
            if row["episode_index"] != episode or row["frame_index"] != index:
                raise ValueError(f"Unexpected parquet row order for episode {episode}")
            if not math.isclose(row["timestamp"], index / fps, abs_tol=0.5 / fps):
                raise ValueError(f"Unexpected parquet timestamp for episode {episode}, frame {index}")
        starts = measured_starts(len(rows), horizon, per_episode)
        warm_starts = []
        if episode == EPISODES[0]:
            warm_starts = [index for index in range(len(rows) - horizon + 1) if index not in starts][:warmups]
            if len(warm_starts) < warmups:
                raise ValueError("Episode is too short for the requested warm-up count")
        timestamps = {index: rows[index]["timestamp"] for index in starts + warm_starts}
        frames = {camera: decode_frames(root / videos[camera], timestamps, fps) for camera in CAMERAS}
        for indices, sink in ((warm_starts, warmup_examples), (starts, measured_examples)):
            for index in indices:
                row = rows[index]
                sink.append(Observation(
                    episode, index, tasks[row["task_index"]], row["observation.state"],
                    {key: frames[camera][index] for camera, key in CAMERAS.items()},
                    [future["action"] for future in rows[index:index + horizon]],
                ))
    return info, warmup_examples, measured_examples


def reference_statistics(dataset: Path) -> dict:
    """Measure joint scales on episodes disjoint from all benchmark windows."""
    import pyarrow.parquet as parquet

    keys = ("observation.state", "action")
    columns = {key: [] for key in keys}
    base = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
    for episode in REFERENCE_EPISODES:
        name, _ = dataset_files(episode)
        path = dataset / name
        download(f"{base}/{name}", path, limit=100_000)
        table = parquet.read_table(path, columns=["episode_index", *keys]).to_pydict()
        if set(table["episode_index"]) != {episode}:
            raise ValueError(f"Unexpected reference episode in {name}")
        for key in keys:
            columns[key].extend(table[key])
    stats = {}
    for key, rows in columns.items():
        if not all(len(row) == 6 and all(math.isfinite(value) for value in row) for row in rows):
            raise ValueError(f"Expected six finite values per row in {key}")
        joints = list(zip(*rows, strict=True))
        std = [pstdev(joint) for joint in joints]
        if len(std) != 6 or not all(scale > 0 for scale in std):
            raise ValueError(f"Reference data has insufficient variation in {key}")
        stats[key] = {"mean": [fmean(joint) for joint in joints], "std": std}
    return {"dataset_revision": DATASET_REVISION, "episodes": list(REFERENCE_EPISODES),
            "rows": len(columns["action"]), "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate reference normalization statistics")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(reference_statistics(args.dataset), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
