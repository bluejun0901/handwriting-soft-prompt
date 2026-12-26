"""Run the README experiment for every IAM author in a manifest."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

import jiwer
import torch
from transformers import set_seed

from .data import read_manifest, split_rows
from .encoder_cache import EncoderCache
from .experiment import (
    PROMPT_ARTIFACTS, add_experiment_arguments, load_backbone, run_writer, validate_settings,
    writer_artifact_lock,
)

CONDITIONS = ("base", "untrained_prompt", "optimized_prompt")


def writer_rows(manifest):
    grouped = defaultdict(list)
    for row in read_manifest(manifest):
        writer_id = str(row["writer_id"])
        if not writer_id or writer_id in {".", ".."} or Path(writer_id).name != writer_id:
            raise ValueError(f"Writer ID must be a valid output directory name: {writer_id!r}")
        grouped[writer_id].append(row)
    return dict(sorted(grouped.items()))


def experiment_settings(args):
    settings = dict(vars(args))
    for key in ("output", "shard", "shards", "summary_only"):
        settings.pop(key)
    return settings


def writer_jobs(args):
    settings = experiment_settings(args)
    for writer_id, rows in writer_rows(args.manifest).items():
        minimum = min(args.min_query_size, len(rows) - 1)
        shots = min(args.shots, len(rows) - minimum)
        support, query = split_rows(rows, args.manifest, writer_id, shots, args.seed, minimum)
        config = argparse.Namespace(**{
            **settings,
            "requested_shots": args.shots,
            "requested_min_query_size": args.min_query_size,
            "writer_id": writer_id,
            "shots": shots,
            "min_query_size": minimum,
            "output": str(Path(args.output) / writer_id),
            "load_prompt": None,
        })
        yield config, support, query


def balance_shards(jobs, shard_count):
    if shard_count == 1:
        return [jobs]
    shards = [[] for _ in range(shard_count)]
    loads = [0] * shard_count
    for job in sorted(jobs, key=lambda job: len(job[2]), reverse=True):
        _, _, query = job
        shard = min(range(shard_count), key=loads.__getitem__)
        shards[shard].append(job)
        loads[shard] += len(query)
    return shards


def read_completed(config, support, query):
    output = Path(config.output)
    path = output / "results.json"
    if not output.is_dir():
        return None
    with writer_artifact_lock(output):
        if not path.is_file():
            return None
        result = json.loads(path.read_text(encoding="utf-8"))
        saved_config = result["config"].copy()
        used_form_mapping = saved_config.pop("forms", None) is not None
        saved_support, saved_query = result["support"], result["test"]
        if used_form_mapping:
            saved_support = without_inferred_form_ids(saved_support, support)
            saved_query = without_inferred_form_ids(saved_query, query)
        if saved_config != vars(config) or saved_support != support or saved_query != query:
            raise ValueError(f"Existing settings or input data differ in {path}")
        if not all((output / name).is_file() for name in PROMPT_ARTIFACTS):
            raise ValueError(f"Missing prompt checkpoint in {output}")
    return result


def without_inferred_form_ids(saved_rows, current_rows):
    """Ignore form IDs added by the old runner when absent from the manifest."""
    if len(saved_rows) != len(current_rows):
        return saved_rows
    return [saved if "form_id" in current else {k: v for k, v in saved.items() if k != "form_id"}
            for saved, current in zip(saved_rows, current_rows)]


def aggregate(results, *, conditions=CONDITIONS):
    metrics = {}
    for condition in conditions:
        scores = [result[condition] for result in results]
        references = [text for score in scores for text in score["references"]]
        predictions = [text for score in scores for text in score["predictions"]]
        metrics[condition] = {
            "corpus_cer": jiwer.cer(references, predictions),
            "corpus_wer": jiwer.wer(references, predictions),
            "mean_writer_cer": mean(score["cer"] for score in scores),
            "mean_writer_wer": mean(score["wer"] for score in scores),
        }
    return {
        "writer_count": len(results),
        "support_line_count": sum(len(result["support"]) for result in results),
        "query_line_count": sum(len(result["test"]) for result in results),
        "metrics": metrics,
    }


def summarize(args, jobs):
    results = [read_completed(*job) for job in jobs]
    missing = [job[0].writer_id for job, result in zip(jobs, results) if result is None]
    if missing:
        raise ValueError(f"{len(missing)} of {len(jobs)} writers are unfinished: {', '.join(missing)}")
    defaults, exceptions = [], []
    for result in results:
        if len(result["support"]) == args.shots and len(result["test"]) >= args.min_query_size:
            defaults.append(result)
        else:
            exceptions.append(result)
    summary = {
        "settings": experiment_settings(args),
        "all_writers": aggregate(results),
        "default_split": aggregate(defaults) if defaults else None,
        "adjusted_split": aggregate(exceptions) if exceptions else None,
        "adjusted_writer_ids": [r["config"]["writer_id"] for r in exceptions],
    }
    output = Path(args.output)
    with (output / "writer_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["writer_id", "support_count", "query_count", *(
            f"{condition}_{metric}" for condition in CONDITIONS for metric in ("cer", "wer")
        )])
        for result in results:
            writer.writerow([result["config"]["writer_id"], len(result["support"]), len(result["test"]),
                             *(result[c][m] for c in CONDITIONS for m in ("cer", "wer"))])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def run_jobs(args, jobs, resources=None, *, shared_evaluations=None):
    assigned = balance_shards(jobs, args.shards)[args.shard]
    pending = [job for job in assigned if read_completed(*job) is None]
    if not pending:
        return resources

    if resources is None:
        set_seed(args.seed)
        processor, backbone = load_backbone(args)
        cache = None
        if args.use_cache:
            cache = EncoderCache(backbone.encoder, processor.image_processor, args.device,
                                 "runs/encoder-cache", verify_once=True)
        resources = processor, backbone, torch.get_rng_state(), cache

    processor, backbone, initial_rng, cache = resources
    for index, (config, support, query) in enumerate(pending, start=1):
        set_seed(args.seed)
        torch.set_rng_state(initial_rng)
        run_writer(config, support, query, processor, backbone, cache=cache,
                   shared_evaluations=shared_evaluations)
        print(f"[{index}/{len(pending)}] Writer {config.writer_id} complete", flush=True)
    return resources


def validated_jobs(parser, args):
    validate_settings(parser, args)
    if not 0 <= args.shard < args.shards or min(args.shots, args.min_query_size) < 1:
        parser.error("Use positive split sizes and a shard index in [0, shards)")
    jobs = list(writer_jobs(args))
    if not jobs:
        parser.error("The manifest has no writers")
    return jobs


def sweep_worker(parser, args, shared_evaluations):
    response_stream = sys.stdout
    resources = None
    with redirect_stdout(sys.stderr):
        for line in sys.stdin:
            settings = json.loads(line)
            run_args = argparse.Namespace(**{**vars(args), **settings})
            jobs = validated_jobs(parser, run_args)
            if run_args.summary_only:
                summarize(run_args, jobs)
            else:
                resources = run_jobs(run_args, jobs, resources, shared_evaluations=shared_evaluations)
            print("done", file=response_stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/lines.jsonl")
    parser.add_argument("--output", default="runs/all-writers")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--sweep-evaluations", type=Path, help=argparse.SUPPRESS)
    add_experiment_arguments(parser)
    parser.set_defaults(min_query_size=2)
    args = parser.parse_args()
    shared_evaluations = args.sweep_evaluations
    del args.sweep_evaluations
    if shared_evaluations is not None:
        sweep_worker(parser, args, shared_evaluations)
        return

    jobs = validated_jobs(parser, args)
    if not args.summary_only:
        run_jobs(args, jobs)

    if args.summary_only or args.shards == 1:
        summarize(args, jobs)


if __name__ == "__main__":
    main()
