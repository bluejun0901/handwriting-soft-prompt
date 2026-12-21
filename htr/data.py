import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def read_manifest(manifest):
    manifest = Path(manifest).resolve()
    contents = manifest.read_text(encoding="utf-8").strip()
    if contents.startswith("["):
        return json.loads(contents)
    return [json.loads(line) for line in contents.splitlines() if line.strip()]


def read_split(manifest, writer_id, shots, seed, min_query_size=1):
    """Sample support for one writer and use the remaining rows as query."""
    rows = [row for row in read_manifest(manifest) if str(row["writer_id"]) == str(writer_id)]
    return split_rows(rows, manifest, writer_id, shots, seed, min_query_size)


def split_rows(rows, manifest, writer_id, shots, seed, min_query_size):
    if shots < 1 or min_query_size < 1:
        raise ValueError("Support size and minimum query size must be positive")
    selected = normalize_rows(rows, manifest)
    if len(selected) < shots + min_query_size:
        raise ValueError(
            f"Writer {writer_id!r} has {len(selected)} rows, but needs at least "
            f"{shots + min_query_size} ({shots} support + {min_query_size} query)"
        )
    support_indices = random.Random(seed).sample(range(len(selected)), shots)
    support = [selected[index] for index in support_indices]
    sampled = set(support_indices)
    query = [row for index, row in enumerate(selected) if index not in sampled]
    return support, query


def normalize_rows(rows, manifest):
    manifest = Path(manifest).resolve()
    selected, seen = [], set()
    for row in rows:
        image = Path(row["image"])
        manifest_image = manifest.parent / image
        if not image.is_absolute() and not manifest_image.is_file() and image.is_file():
            manifest_image = image  # Older manifests may use project-root-relative paths.
        row = {**row, "image": str(manifest_image.resolve())}
        row.pop("split", None)
        if row["image"] in seen:
            raise ValueError("Duplicate image in writer data (possible split leakage)")
        seen.add(row["image"])
        if not isinstance(row["text"], str):
            raise ValueError("Expected text string")
        selected.append(row)
    return selected


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class Lines(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return load_image(row["image"]), row["text"]


class Collator:
    def __init__(self, processor, max_length):
        self.processor, self.max_length = processor, max_length

    def __call__(self, batch):
        images, texts = zip(*batch)
        pixels = self.processor(images=list(images), return_tensors="pt").pixel_values
        return pixels, self._labels(texts), list(texts)

    def paths(self, rows):
        paths = [row["image"] for row in rows]
        texts = [row["text"] for row in rows]
        return paths, self._labels(texts), texts

    def _labels(self, texts):
        tokenizer = self.processor.tokenizer
        # The decoder supplies the start token. Its first target is text (or EOS for an empty line).
        tokens = tokenizer(list(texts), add_special_tokens=False).input_ids
        if any(len(ids) + 1 > self.max_length for ids in tokens):
            raise ValueError("Label too long; increase max_length (labels are never truncated)")
        targets = [torch.tensor([*ids, tokenizer.eos_token_id], dtype=torch.long) for ids in tokens]
        return pad_sequence(targets, batch_first=True, padding_value=-100)
