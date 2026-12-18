"""Modal CLI wrapper. Local and remote jobs call the same main(argv) functions."""

import importlib
import os
import sys
from pathlib import Path

import modal

app = modal.App("kepler-lightcurve")
volume = modal.Volume.from_name("kepler-lightcurve", create_if_missing=True)
locks = modal.Dict.from_name("kepler-lightcurve-running", create_if_missing=True)
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
WORK = "/vol"
CATALOG = ["--catalog", "/vol/TCE_DR24.csv", "--work-dir", WORK]
NPZ = ["--npz", "/vol/astronet_features.npz"]
SPLIT = ["--split", "/vol/data/splits/lightcurve_split.json"]
OUT = ["--results-dir", "/vol/results/lightcurve"]
CPU = int(os.getenv("KEPLER_CPU", "8"))
LIMIT = int(os.getenv("KEPLER_MAX_CONTAINERS", "16"))
image = (
    modal.Image.debian_slim(python_version="3.11")
    .workdir("/root")
    .apt_install("libgomp1")
    .pip_install_from_requirements(str(ROOT / "requirements-lightcurve.txt"))
    .env({"MLFLOW_DISABLE_AGENT_HINT": "1", "KEPLER_CPU": str(CPU), "KEPLER_MAX_CONTAINERS": str(LIMIT)})
    .add_local_dir(ROOT / "src", "/root/src", ignore=["**/__pycache__/**", "**/*.pyc"])
)
for name in (
    "data/splits/cv_folds.json",
    "data/raw/koi_cumulative_2026-11-25.csv",
    "results/kepler_test_predictions.csv",
):
    image = image.add_local_file(ROOT / name, "/root/" + name)
RESOURCES = dict(image=image, volumes={WORK: volume}, retries=0)


def execute(step, args):
    # Separate modal run invocations have separate autoscalers. Serialize writers
    # to the same result files even if two clients start a job simultaneously.
    if step == "preprocess":
        return invoke(step, args)
    if not locks.put(step, True, skip_if_exists=True):
        raise RuntimeError(f"Another {step} job holds the Modal lock")
    try:
        invoke(step, args)
    finally:
        locks.pop(step)


def invoke(step, args):
    # A reused container may have an older view of another worker's commits.
    volume.reload()
    sys.path.insert(0, str(ROOT / "src/lightcurve"))
    try:
        module = importlib.import_module(step)
        if step in ("preprocess", "evaluate_test"):
            module.main(args, checkpoint=volume.commit)
        else:
            module.main(args)
    finally:
        sys.path.pop(0)
        volume.commit()


@app.function(**RESOURCES, cpu=2, memory=4096, max_containers=LIMIT, timeout=10800)
def shard_worker(shard: int, num_shards: int):
    execute(
        "preprocess", [*CATALOG, "--shard", str(shard), "--num-shards", str(num_shards), "--workers", "2"]
    )
    return shard


@app.local_entrypoint()
def preprocess(num_shards: int = 64):
    if num_shards < 1:
        raise ValueError("num_shards must be positive")
    errors = []
    for result in shard_worker.map(
        range(num_shards), kwargs={"num_shards": num_shards}, order_outputs=False, return_exceptions=True
    ):
        if isinstance(result, Exception):
            errors.append(str(result))
        else:
            print("Completed shard", result)
    if errors:
        raise RuntimeError("\n".join(errors))


@app.function(**RESOURCES, cpu=2, memory=8192, timeout=7200, max_containers=1)
def prepare(step: str, allow_missing: bool = False):
    if step == "merge":
        execute(step, [*CATALOG, *NPZ, *OUT, *(["--allow-missing"] if allow_missing else [])])
    elif step == "make_split":
        execute(step, [*NPZ, *SPLIT])
    elif step == "compare_part1":
        execute(step, [*NPZ, *SPLIT, *OUT])
    else:
        raise ValueError(step)


@app.function(**RESOURCES, cpu=CPU, memory=32768, timeout=86400, max_containers=1)
def train(time_budget: int):
    execute("select_model", [*NPZ, *SPLIT, *OUT, "--n-jobs", str(CPU), "--time-budget", str(time_budget)])


@app.function(**RESOURCES, cpu=CPU, memory=16384, timeout=10800, max_containers=1)
def score():
    execute("evaluate_test", [*NPZ, *SPLIT, *OUT])


@app.local_entrypoint()
def merge(allow_missing: bool = False):
    prepare.remote("merge", allow_missing)


@app.local_entrypoint()
def make_split():
    prepare.remote("make_split")


@app.local_entrypoint()
def select_model(time_budget: int = 10800):
    train.remote(time_budget)


@app.local_entrypoint()
def evaluate_test():
    score.remote()


@app.local_entrypoint()
def compare_part1():
    prepare.remote("compare_part1")


@app.function(**RESOURCES, cpu=CPU, memory=16384, timeout=3600, max_containers=1)
def build_report(run_name: str):
    args = [*NPZ, *SPLIT, *OUT]
    if run_name:
        if Path(run_name).name != run_name or run_name == "..":
            raise ValueError("Expected a single report directory name")
        args += ["--report-dir", f"{OUT[1]}/report/{run_name}"]
    if not locks.put("report", True, skip_if_exists=True):
        raise RuntimeError("Report already running")
    try:
        for step in ("explain", "error_cases", "figures"):
            invoke(step, args)
    finally:
        locks.pop("report")


@app.local_entrypoint()
def report(run_name: str = ""):
    build_report.remote(run_name)
