import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jiwer
import torch
from filelock import FileLock
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, ViTModel, VisionEncoderDecoderModel, set_seed

from .data import Collator, Lines, read_split
from .encoder_cache import EncoderCache
from .model import DEFAULT_MODEL_ID, WriterPrompt


DEFAULT_EVAL_BATCH_SIZE = 8
DEFAULT_PROMPT_EPOCHS = 40
DEFAULT_PROMPT_LR = 0.003
PROMPT_ARTIFACTS = ("initial_prompt.pt", "prompt.pt")


def writer_artifact_lock(output):
    return FileLock(output / ".writer-results.lock")


def _encoder_inputs(batch, device, cache):
    if cache is None:
        return batch.to(device), {}
    return None, {"encoder_hidden": cache.encode(batch)}


def train(model, loader, device, epochs, lr, *, cache=None, prompt=None):
    """Tune a prompt in place, using the caller's model mode for a supplied prompt."""
    encode_without_grad = prompt is not None and cache is None
    if prompt is None:
        model.train()
        prompt = model.prompt
    if cache is not None:
        cache.refresh()
    optimizer = torch.optim.AdamW([prompt], lr=lr, weight_decay=0)
    losses = []
    for _ in range(epochs):
        total_loss = 0.0
        total_tokens = 0
        for batch, labels, _ in loader:
            valid_tokens = labels.ne(-100).sum().item()
            optimizer.zero_grad(set_to_none=True)
            pixels, encoder_kwargs = _encoder_inputs(batch, device, cache)
            if encode_without_grad:
                with torch.no_grad():
                    encoder_kwargs["encoder_hidden"] = model.encode_images(pixels)
                pixels = None
            loss = model(pixels, labels.to(device), prompt=prompt, **encoder_kwargs).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward(inputs=(prompt,))
            if prompt.grad is None or not torch.isfinite(prompt.grad).all():
                raise RuntimeError("Missing/non-finite prompt gradient")
            optimizer.step()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens
        losses.append(total_loss / total_tokens)
    return losses


@torch.no_grad()
def evaluate(model, loader, processor, device, use_prompt, max_length, beams, *, cache=None,
             prompt=None):
    model.eval()
    if cache is not None:
        cache.refresh()
    references, predictions = [], []
    for batch, _, texts in loader:
        pixels, encoder_kwargs = _encoder_inputs(batch, device, cache)
        ids = model.generate(pixels, use_prompt=use_prompt, max_new_tokens=max_length,
                             num_beams=beams, do_sample=False, prompt=prompt, **encoder_kwargs)
        predictions.extend(processor.batch_decode(ids, skip_special_tokens=True))
        references.extend(texts)
    return {"cer": jiwer.cer(references, predictions), "wer": jiwer.wer(references, predictions),
            "references": references, "predictions": predictions}


def add_experiment_arguments(parser):
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--support-size", "--shots", dest="shots", type=int, default=5,
                        help="Number of support rows to sample (default: 5)")
    parser.add_argument("--min-query-size", type=int, default=1,
                        help="Minimum number of query rows after sampling support (default: 1)")
    for name, default in [("prompt-length", 16), ("epochs", DEFAULT_PROMPT_EPOCHS),
                          ("batch-size", 2), ("eval-batch-size", DEFAULT_EVAL_BATCH_SIZE),
                          ("seed", 42), ("max-length", 128), ("beams", 1)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse frozen encoder outputs (default: enabled)")
    parser.add_argument("--lr", type=float, default=DEFAULT_PROMPT_LR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def validate_settings(parser, args):
    sizes = (args.epochs, args.batch_size, args.eval_batch_size, args.max_length, args.beams)
    if min(sizes) < 1 or args.lr <= 0:
        parser.error("Training and generation settings must be positive")


def load_backbone(args):
    processor = TrOCRProcessor.from_pretrained(args.model_id, use_fast=False)
    backbone = VisionEncoderDecoderModel.from_pretrained(args.model_id)
    if isinstance(backbone.encoder, ViTModel):
        # TrOCR consumes the last hidden state. Its checkpoint omits the ViT pooler,
        # so keeping the freshly initialized pooler would change cache keys on every load.
        backbone.encoder.pooler = None
    backbone.config.decoder_start_token_id = processor.tokenizer.eos_token_id
    backbone.config.pad_token_id = processor.tokenizer.pad_token_id
    return processor, backbone.to(args.device)


def run_writer(args, support, query, processor, backbone, *, cache=None, shared_evaluations=None):
    model = WriterPrompt(backbone, args.prompt_length, args.model_id).to(args.device)
    collate = Collator(processor, args.max_length)
    if args.use_cache:
        if cache is None:
            cache = EncoderCache(backbone.encoder, processor.image_processor, args.device,
                                 "runs/encoder-cache", verify_once=True)
        train_data, query_data, collate_fn = support, query, collate.paths
    else:
        cache = None
        train_data, query_data, collate_fn = Lines(support), Lines(query), collate
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    query_loader = DataLoader(query_data, batch_size=args.eval_batch_size, collate_fn=collate_fn)

    def score(enabled):
        return evaluate(model, query_loader, processor, args.device, enabled, args.max_length,
                        args.beams, cache=cache)

    if shared_evaluations is not None:
        query_json = json.dumps([args.writer_id, query], sort_keys=True)
        query_key = hashlib.sha256(query_json.encode()).hexdigest()

    def shared_score(enabled):
        if shared_evaluations is None:
            return score(enabled)
        condition = f"untrained-{args.prompt_length}" if enabled else "base"
        path = shared_evaluations / f"{condition}-{query_key}.json"
        try:
            saved = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            result = score(enabled)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
            return result
        # A DataLoader iterator draws a CPU seed even for deterministic evaluation.
        # Advance it on a hit so training sees the same shuffle as on a miss.
        iter(query_loader)
        return json.loads(saved)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = {"config": vars(args), "support": support, "test": query}

    with TemporaryDirectory(prefix=".writer-", dir=output) as directory:
        staging = Path(directory)
        results["base"] = shared_score(False)
        results["untrained_prompt"] = shared_score(True)
        model.save_prompt(staging / "initial_prompt.pt", args.writer_id)

        if args.load_prompt:
            model.load_prompt(args.load_prompt, args.writer_id)
        else:
            results["losses"] = train(model, train_loader, args.device, args.epochs, args.lr, cache=cache)
        model.save_prompt(staging / "prompt.pt", args.writer_id)
        results["optimized_prompt"] = score(True)
        if cache is not None:
            cache.outputs.clear()

        staged_results = staging / "results.json"
        staged_results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        result_path = output / staged_results.name
        with writer_artifact_lock(output):
            # Publish the completion record last so an interrupted replacement is retried.
            result_path.unlink(missing_ok=True)
            for name in PROMPT_ARTIFACTS:
                (staging / name).replace(output / name)
            staged_results.replace(result_path)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--writer-id", required=True)
    parser.add_argument("--output", default="runs/writer")
    parser.add_argument("--load-prompt", help="Evaluate saved prompt without training")
    add_experiment_arguments(parser)
    args = parser.parse_args()
    validate_settings(parser, args)
    set_seed(args.seed)
    try:
        support, query = read_split(args.manifest, args.writer_id, args.shots, args.seed,
                                    min_query_size=args.min_query_size)
    except ValueError as error:
        parser.error(str(error))

    processor, backbone = load_backbone(args)
    results = run_writer(args, support, query, processor, backbone)
    print(json.dumps({k: {m: results[k][m] for m in ("cer", "wer")}
                      for k in ("base", "untrained_prompt", "optimized_prompt")}, indent=2))


if __name__ == "__main__":
    main()
