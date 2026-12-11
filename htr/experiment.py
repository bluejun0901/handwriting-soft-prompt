import argparse
import json
from pathlib import Path

import jiwer
import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, ViTModel, VisionEncoderDecoderModel, set_seed

from .data import Collator, read_split
from .encoder_cache import EncoderCache
from .model import WriterPrompt


def _encoder_inputs(batch, device, cache):
    if cache is None:
        return batch.to(device), {}
    return None, {"encoder_hidden": cache.encode(batch)}


def train(model, loader, device, epochs, lr, *, cache=None):
    model.train()
    if cache is not None:
        cache.refresh()
    optimizer = torch.optim.AdamW([model.prompt], lr=lr, weight_decay=0)
    losses = []
    for _ in range(epochs):
        total_loss = 0.0
        total_tokens = 0
        for batch, labels, _ in loader:
            valid_tokens = labels.ne(-100).sum().item()
            optimizer.zero_grad(set_to_none=True)
            pixels, encoder_kwargs = _encoder_inputs(batch, device, cache)
            loss = model(pixels, labels.to(device), **encoder_kwargs).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            if model.prompt.grad is None or not torch.isfinite(model.prompt.grad).all():
                raise RuntimeError("Missing/non-finite prompt gradient")
            optimizer.step()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens
        losses.append(total_loss / total_tokens)
    return losses


@torch.no_grad()
def evaluate(model, loader, processor, device, use_prompt, max_length, beams, *, cache=None):
    model.eval()
    if cache is not None:
        cache.refresh()
    references, predictions = [], []
    for batch, _, texts in loader:
        pixels, encoder_kwargs = _encoder_inputs(batch, device, cache)
        ids = model.generate(pixels, use_prompt=use_prompt, max_new_tokens=max_length,
                             num_beams=beams, do_sample=False, **encoder_kwargs)
        predictions.extend(processor.batch_decode(ids, skip_special_tokens=True))
        references.extend(texts)
    return {"cer": jiwer.cer(references, predictions), "wer": jiwer.wer(references, predictions),
            "references": references, "predictions": predictions}


def add_experiment_arguments(parser):
    parser.add_argument("--model-id", default="microsoft/trocr-base-handwritten")
    parser.add_argument("--support-size", "--shots", dest="shots", type=int, default=5,
                        help="Number of support rows to sample (default: 5)")
    parser.add_argument("--min-query-size", type=int, default=1,
                        help="Minimum number of query rows after sampling support (default: 1)")
    for name, default in [("prompt-length", 16), ("epochs", 20),
                          ("batch-size", 2), ("seed", 42), ("max-length", 128), ("beams", 1)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def validate_settings(parser, args):
    if min(args.epochs, args.batch_size, args.max_length, args.beams) < 1 or args.lr <= 0:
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


def run_writer(args, support, query, processor, backbone):
    model = WriterPrompt(backbone, args.prompt_length, args.model_id).to(args.device)
    cache = EncoderCache(model, processor.image_processor, args.device, "runs/encoder-cache")
    collate = Collator(processor, args.max_length)
    train_loader = DataLoader(support, batch_size=args.batch_size, shuffle=True, collate_fn=collate.paths)
    query_loader = DataLoader(query, batch_size=args.batch_size, collate_fn=collate.paths)

    def score(enabled):
        return evaluate(model, query_loader, processor, args.device, enabled, args.max_length,
                        args.beams, cache=cache)

    # Setup
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = {"config": vars(args), "support": support, "test": query}

    # Get results
    results["base"] = score(False)

    results["untrained_prompt"] = score(True)
    model.save_prompt(output / "initial_prompt.pt", args.writer_id)

    if args.load_prompt:
        model.load_prompt(args.load_prompt, args.writer_id)
    else:
        results["losses"] = train(model, train_loader, args.device, args.epochs, args.lr, cache=cache)
    model.save_prompt(output / "prompt.pt", args.writer_id)
    results["optimized_prompt"] = score(True)

    temporary = output / "results.json.tmp"
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output / "results.json")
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
