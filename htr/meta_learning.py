"""Learn a shared TrOCR backbone and soft-prompt initialization across writers."""

import argparse
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader
from transformers import set_seed

from .all_writers import aggregate, writer_rows
from .data import Collator, Lines, normalize_rows, split_rows
from .experiment import DEFAULT_EVAL_BATCH_SIZE, evaluate, load_backbone
from .model import DEFAULT_MODEL_ID, WriterPrompt


CONDITIONS = ("initial_prompt", "adapted_prompt")
TRAIN_DEFAULTS = {"manifest": "data/lines.jsonl", "shots": 5, "inner_steps": 5, "inner_lr": 0.05,
                  "batch_size": 2, "max_length": 128, "seed": 42}


def read_writers(manifest):
    writers = {writer: normalize_rows(rows, manifest)
               for writer, rows in writer_rows(manifest).items()}
    owners = {}
    for writer, rows in writers.items():
        for row in rows:
            owner = owners.setdefault(row["image"], writer)
            if owner != writer:
                raise ValueError(f"Image belongs to writers {owner!r} and {writer!r}: {row['image']}")
    return writers


def partition_writers(writers, fraction, seed):
    if len(writers) < 2:
        raise ValueError("Meta-learning requires at least two distinct writers")
    writer_ids = sorted(writers)
    random.Random(seed).shuffle(writer_ids)
    held_out_count = max(1, int(fraction * len(writer_ids)))
    return sorted(writer_ids[held_out_count:]), sorted(writer_ids[:held_out_count])


def weighted_batches(loader):
    batches = [(pixels, labels, labels.ne(-100).sum().item()) for pixels, labels, _ in loader]
    total_tokens = sum(count for _, _, count in batches)
    return [(pixels, labels, count / total_tokens) for pixels, labels, count in batches]


@torch.enable_grad()
def adapt_prompt(model, support_loader, args):
    """Take SGD steps on the writer's support tokens using a private prompt copy."""
    with torch.no_grad():
        support = [(model.encode_images(pixels.to(args.device)), labels.to(args.device), weight)
                   for pixels, labels, weight in weighted_batches(support_loader)]
    prompt = model.prompt.detach().clone().requires_grad_()
    for _ in range(args.inner_steps):
        gradient = torch.zeros_like(prompt)
        for hidden, labels, weight in support:
            loss = model(None, labels, encoder_hidden=hidden, prompt=prompt).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite support loss")
            (batch_gradient,) = torch.autograd.grad(loss, prompt)
            gradient.add_(batch_gradient, alpha=weight)
        if not torch.isfinite(gradient).all():
            raise RuntimeError("Non-finite support gradient")
        with torch.no_grad():
            prompt.sub_(gradient, alpha=args.inner_lr)
    return prompt.detach()


def backpropagate_query(model, query_loader, adapted, args, writer_count):
    total_loss = 0.0
    for pixels, labels, weight in weighted_batches(query_loader):
        # First-order MAML uses the adapted prompt's value and the initial prompt's gradient.
        prompt = adapted + (model.prompt - model.prompt.detach())
        loss = model(pixels.to(args.device), labels.to(args.device), prompt=prompt).loss
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError("Non-finite query loss")
        (loss * (weight / writer_count)).backward()
        total_loss += weight * value
    return total_loss


def meta_train(model, writers, training_ids, collate, args):
    model.train()
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": [model.prompt], "lr": args.prompt_lr},
    ], weight_decay=0)
    rng = random.Random(args.seed)
    history = []
    for epoch in range(1, args.meta_epochs + 1):
        order = rng.sample(training_ids, len(training_ids))
        epoch_loss = 0.0
        for start in range(0, len(order), args.meta_batch_size):
            batch = order[start:start + args.meta_batch_size]
            optimizer.zero_grad(set_to_none=True)
            for writer in batch:
                episode = rng.sample(writers[writer], args.shots + args.query_size)
                support = DataLoader(Lines(episode[:args.shots]), batch_size=args.batch_size,
                                     collate_fn=collate)
                query = DataLoader(Lines(episode[args.shots:]), batch_size=args.batch_size,
                                   collate_fn=collate)
                adapted = adapt_prompt(model, support, args)
                epoch_loss += backpropagate_query(model, query, adapted, args, len(batch))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        mean_loss = epoch_loss / len(training_ids)
        history.append(mean_loss)
        print(f"Meta-epoch {epoch}/{args.meta_epochs} | query loss {mean_loss:.6f}", flush=True)
    return history


def evaluate_writers(model, writers, held_out_ids, processor, collate, args):
    eligible = [writer for writer in held_out_ids if len(writers[writer]) > args.shots]
    model.eval()
    results = []
    for writer in eligible:
        support_rows, query_rows = split_rows(writers[writer], args.manifest, writer, args.shots,
                                             args.seed, min_query_size=1)
        support = DataLoader(Lines(support_rows), batch_size=args.batch_size, collate_fn=collate)
        query = DataLoader(Lines(query_rows), batch_size=args.eval_batch_size, collate_fn=collate)
        adapted = adapt_prompt(model, support, args)
        scoring_args = (model, query, processor, args.device, True, args.max_length, args.beams)
        results.append({"writer_id": writer, "support": support_rows, "test": query_rows,
                        "initial_prompt": evaluate(*scoring_args),
                        "adapted_prompt": evaluate(*scoring_args, prompt=adapted)})
        print(f"Evaluated writer {writer} ({len(results)}/{len(eligible)})", flush=True)
    return {"writers": results, "summary": aggregate(results, conditions=CONDITIONS),
            "skipped_writer_ids": sorted(set(held_out_ids) - set(eligible))}


def write_artifact(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        write(temporary)
        temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--manifest")
    common.add_argument("--support-size", "--shots", dest="shots", type=int)
    common.add_argument("--inner-steps", type=int, help="Prompt SGD steps per support set")
    common.add_argument("--inner-lr", type=float)
    common.add_argument("--batch-size", type=int, help="Images per forward pass for adaptation/training")
    common.add_argument("--max-length", type=int)
    common.add_argument("--seed", type=int)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", parents=[common], help="Train on a writer-level split")
    train.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    train.add_argument("--prompt-length", type=int, default=16)
    train.add_argument("--meta-epochs", type=int, default=3)
    train.add_argument("--meta-batch-size", type=int, default=2, help="Writers per outer update")
    train.add_argument("--query-size", type=int, default=5, help="Query rows sampled per episode")
    train.add_argument("--backbone-lr", type=float, default=1e-5)
    train.add_argument("--prompt-lr", type=float, default=0.003)
    train.add_argument("--eval-fraction", type=float, default=0.2, help="Fraction of writers held out")
    train.add_argument("--output", default="runs/meta-learning")

    score = commands.add_parser("evaluate", parents=[common], help="Evaluate on checkpoint's held-out writers")
    score.add_argument("--checkpoint", required=True)
    score.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    score.add_argument("--beams", type=int, default=1)
    score.add_argument("--output", default="runs/meta-eval")
    args = parser.parse_args(argv)
    if args.command == "train":
        args = argparse.Namespace(**{**TRAIN_DEFAULTS, **vars(args)})
    return parser, args


def validate_settings(args):
    sizes = ("shots", "inner_steps", "batch_size", "max_length", "prompt_length",
             "meta_epochs", "meta_batch_size", "query_size", "eval_batch_size", "beams")
    for name in sizes:
        if getattr(args, name, 1) < 1:
            raise ValueError(f"{name} must be positive")
    for name in ("inner_lr", "backbone_lr", "prompt_lr"):
        value = getattr(args, name, 1.0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 < getattr(args, "eval_fraction", 0.2) < 1:
        raise ValueError("eval_fraction must be between zero and one")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")


def run(args):
    checkpoint = None
    if args.command == "evaluate":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        args = argparse.Namespace(**{**checkpoint["config"], **vars(args)})
    validate_settings(args)
    set_seed(args.seed)
    writers = read_writers(args.manifest)
    output = Path(args.output)
    if checkpoint is None:
        candidates, held_out = partition_writers(writers, args.eval_fraction, args.seed)
        training_ids = [writer for writer in candidates
                        if len(writers[writer]) >= args.shots + args.query_size]
        if not training_ids:
            raise ValueError("No training writer has enough rows for the requested episode size")
        path = output / "meta_init.pt"
        if path.exists():
            raise ValueError(f"A checkpoint already exists at {path}. Use a different output directory.")
    else:
        held_out = checkpoint["held_out_writer_ids"]
        missing = sorted(set(held_out) - writers.keys())
        if missing:
            raise ValueError(f"Manifest is missing held-out writers: {', '.join(missing)}")

    if not any(len(writers[writer]) > args.shots for writer in held_out):
        raise ValueError("No held-out writer has enough rows for the requested support and a query")

    processor, backbone = load_backbone(args)
    model = WriterPrompt(backbone, args.prompt_length, args.model_id,
                         freeze_backbone=checkpoint is not None).to(args.device)
    collate = Collator(processor, args.max_length)
    if checkpoint is None:
        print(f"Training writers {len(training_ids)}/{len(candidates)} | held-out writers {len(held_out)}",
              flush=True)
        losses = meta_train(model, writers, training_ids, collate, args)
        state = {"config": vars(args), "model_state_dict": model.state_dict(), "query_losses": losses,
                 "training_writer_ids": training_ids, "held_out_writer_ids": held_out,
                 "skipped_training_writer_ids": sorted(set(candidates) - set(training_ids))}
        write_artifact(path, lambda temporary: torch.save(state, temporary))
        print(f"Saved {path}", flush=True)
        return
    model.load_state_dict(checkpoint["model_state_dict"])
    results = evaluate_writers(model, writers, held_out, processor, collate, args)
    results["config"] = vars(args)
    results["held_out_writer_ids"] = held_out
    write_artifact(output / "results.json", lambda path: path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))
    print(json.dumps(results["summary"], indent=2), flush=True)


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
