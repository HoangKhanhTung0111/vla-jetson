#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: bash scripts/run_phase45.sh validation|heldout RUN_ROOT\n' >&2
    exit 2
fi
split=$1
root=$2
python=.venv-phase2/bin/python
assets=artifacts/phase2/assets
statistics=artifacts/phase2/reference-stats.json
export HF_HUB_OFFLINE=1

run_case() {
    local name=$1 bundle=$2 plan=$3
    shift 3
    sleep 3
    "$python" -s -m vla_jetson.smolvla_benchmark --assets "$assets" --dataset-stats "$statistics" \
        --refinement --phase3 --precision fp16 --warmups 4 --per-episode 8 --seed 1729 --telemetry-ms 100 \
        --phase45-split "$split" --factor-bundle "$root/$bundle" --factor-plan "$plan" \
        --output "$root/$split/$name" "$@" > "$root/$split/$name.log" 2>&1
    printf 'Completed %s %s\n' "$split" "$name"
}

case "$split" in
    validation)
        "$python" -s -m scripts.plan_phase45 --fit "$root/fit" --hardware "$root/hardware.json" \
            --sensitivity "$root/sensitivity.json" --output "$root/plans.json"
        OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$python" -s -m scripts.fit_phase45 \
            --assets "$assets" --statistics "$statistics" --source "$root/fit" --output "$root/sequential"
        mkdir "$root/validation"
        run_case fp16-start fit/weighted fp16
        run_case weighted-target10 fit/weighted target10
        run_case vanilla-target10 fit/vanilla target10
        run_case weighted-hardware fit/weighted hardware
        run_case vanilla-hardware fit/vanilla hardware
        run_case sequential sequential/weighted sequential
        run_case fp16-end fit/weighted fp16
        ;;
    heldout)
        test -f "$root/freeze.json"
        python3 -s -m vla_jetson.phase45_data --dataset "$assets/dataset" --split heldout
        mkdir "$root/heldout"
        cases=$(python3 - "$root/freeze.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    for name, row in json.load(stream)["heldout_runs"].items():
        print(name, row["bundle"], row["plan"])
PY
)
        while read -r name bundle plan; do
            run_case "$name" "$bundle" "$plan" --phase45-freeze "$root/freeze.json"
        done <<< "$cases"
        ;;
    *)
        exit 2
        ;;
esac
python3 -s -m scripts.compare_phase45 --root "$root" --split "$split"
