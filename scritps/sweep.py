"""Sweep five IAM experiment settings using htr.all_writers."""

import argparse
import csv
import itertools
import json
import math
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRID = {
    "support_size": (5,),
    "lr": (0.003, 0.005, 0.01),
    "batch_size": (2,),
    "prompt_length": (16,),
    "epochs": (20, 40, 60, 80, 100),
}
CONDITIONS = ("base", "untrained_prompt", "optimized_prompt")
METRICS = ("corpus_cer", "corpus_wer", "mean_writer_cer", "mean_writer_wer")
COUNT_FIELDS = ("writer_count", "support_line_count", "query_line_count")
CSV_FIELDS = [
    "run", *DEFAULT_GRID, "eval_batch_size", *COUNT_FIELDS,
    *(f"{condition}_{metric}" for condition in CONDITIONS for metric in METRICS),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Changing support size can change the query set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/lines.jsonl"),
                        help="Input manifest")
    parser.add_argument("--output", type=Path, default=Path("runs/sweep"),
                        help="Directory for per-combination results and sweep_metrics.csv")
    for name, defaults in DEFAULT_GRID.items():
        parser.add_argument("--" + name.replace("_", "-"), nargs="+",
                            type=type(defaults[0]), default=defaults,
                            help=f"Values to try for {name.replace('_', ' ')}")
    parser.add_argument("--gpus", type=int, nargs="+",
                        help="GPU IDs to use, with one writer shard per GPU")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Batch size for query evaluation")
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse frozen encoder outputs")
    args = parser.parse_args()
    for name in DEFAULT_GRID:
        if any(value <= 0 or (isinstance(value, float) and not math.isfinite(value))
               for value in getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} requires positive finite values")
    if args.gpus and (min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus)):
        parser.error("--gpus requires distinct non-negative GPU IDs")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size requires a positive value")
    return args


def run_experiment(workers, settings):
    payload = json.dumps(settings)
    for worker in workers:
        print(payload, file=worker.stdin, flush=True)
    for worker in workers:
        if worker.stdout.readline() != "done\n":
            raise RuntimeError(f"Sweep worker did not finish: {worker.args}")


def save_sweep_row(csv_path, run_dir, settings):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    result = summary["all_writers"]
    row = {
        "run": run_dir.name,
        **settings,
        "eval_batch_size": summary["settings"]["eval_batch_size"],
        **{field: result[field] for field in COUNT_FIELDS},
        **{f"{condition}_{metric}": result["metrics"][condition][metric]
           for condition in CONDITIONS for metric in METRICS},
    }
    existing_rows = {}
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            existing_rows = {saved["run"]: saved for saved in csv.DictReader(handle)}
    existing_rows[row["run"]] = row

    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(existing_rows.values())
    temporary.replace(csv_path)


def sweep_combinations(args, output, workers):
    value_lists = [list(dict.fromkeys(getattr(args, name))) for name in DEFAULT_GRID]
    total_combinations = math.prod(map(len, value_lists))
    for index, values in enumerate(itertools.product(*value_lists), start=1):
        settings = dict(zip(DEFAULT_GRID, values, strict=True))
        run_name = "_".join(f"{name}={value}" for name, value in settings.items())
        run_dir = output / run_name
        request = {**settings, "output": str(run_dir)}
        request["shots"] = request.pop("support_size")
        print(f"[{index}/{total_combinations}] {run_name}", flush=True)
        run_experiment(workers, request)
        run_experiment(workers[:1], {**request, "summary_only": True})
        save_sweep_row(output / "sweep_metrics.csv", run_dir, settings)


def main():
    args = parse_args()
    manifest = (PROJECT_ROOT / args.manifest).resolve()
    if not manifest.is_file():
        raise SystemExit(f"Manifest does not exist: {manifest}")
    output = (PROJECT_ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    gpus = args.gpus or [None]
    workers = []
    with TemporaryDirectory(prefix=".sweep-evaluations-", dir=output) as shared_evaluations:
        command = [sys.executable, "-m", "htr.all_writers", "--manifest", str(manifest),
                   "--sweep-evaluations", shared_evaluations, "--shards", str(len(gpus)),
                   "--eval-batch-size", str(args.eval_batch_size)]
        if not args.use_cache:
            command.append("--no-use-cache")
        try:
            for shard, gpu in enumerate(gpus):
                worker_command = [*command, "--shard", str(shard)]
                env = None
                if gpu is not None:
                    worker_command.extend(("--device", "cuda"))
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
                workers.append(subprocess.Popen(
                    worker_command, cwd=PROJECT_ROOT, env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, text=True,
                ))
            sweep_combinations(args, output, workers)
        except BaseException:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            raise
        finally:
            for worker in workers:
                with suppress(BrokenPipeError):
                    worker.stdin.close()
                worker.stdout.close()
            for worker in workers:
                worker.wait()


if __name__ == "__main__":
    main()
