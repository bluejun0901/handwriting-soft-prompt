import json
from argparse import Namespace

import pytest
import torch
from PIL import Image
from transformers import (
    RobertaTokenizer,
    TrOCRConfig,
    TrOCRForCausalLM,
    TrOCRProcessor,
    ViTConfig,
    ViTImageProcessor,
    ViTModel,
    VisionEncoderDecoderModel,
)

from htr import experiment, meta_learning
from htr.all_writers import balance_shards, read_completed
from htr.data import Collator, read_split
from htr.encoder_cache import EncoderCache
from htr.experiment import run_writer
from htr.model import WriterPrompt


def tiny():
    torch.manual_seed(2)
    encoder = ViTModel(ViTConfig(image_size=16, patch_size=8, hidden_size=16,
                               num_hidden_layers=1, num_attention_heads=2, intermediate_size=32))
    decoder = TrOCRForCausalLM(TrOCRConfig(vocab_size=12, d_model=16,
        decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32,
        max_position_embeddings=32, is_decoder=True, add_cross_attention=True,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=2))
    base = VisionEncoderDecoderModel(encoder=encoder, decoder=decoder)
    base.config.pad_token_id = 0
    base.config.decoder_start_token_id = 2
    return WriterPrompt(base, 3, "tiny")


def test_gradient_freeze_generation_and_roundtrip(tmp_path):
    model = tiny().train()
    assert not model.backbone.training
    pixels = torch.randn(2, 3, 16, 16)
    labels = torch.tensor([[3, 4, 2], [5, 2, -100]])
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    initial = model.prompt.detach().clone()
    optimizer = torch.optim.AdamW([model.prompt], lr=0.01)
    outputs = model(pixels, labels)
    loss = outputs.loss
    with torch.no_grad():
        decoder_inputs = torch.tensor([[2, 3, 4], [2, 5, 2]])
        logits = model.backbone(encoder_outputs=model.encode(pixels),
                                decoder_input_ids=decoder_inputs, use_cache=False).logits
        torch.testing.assert_close(outputs.logits, logits)
        valid = labels != -100
        expected_loss = -logits[valid].log_softmax(dim=-1).gather(1, labels[valid, None]).mean()
        torch.testing.assert_close(loss, expected_loss)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.prompt.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.backbone.parameters())
    optimizer.step()
    assert not torch.equal(initial, model.prompt)
    assert all(torch.equal(v, before[k]) for k, v in model.backbone.state_dict().items())
    assert model.encode(pixels).last_hidden_state.shape == (2, 8, 16)
    for enabled in (False, True):
        ids = model.generate(pixels, use_prompt=enabled, max_new_tokens=3, num_beams=2)
        assert ids.shape[0] == 2
    path = tmp_path / "writer.pt"
    expected = model(pixels, labels).logits.detach()
    model.save_prompt(path, "alice")
    restored = tiny()
    restored.load_prompt(path, "alice")
    torch.testing.assert_close(restored(pixels, labels).logits, expected)
    with pytest.raises(ValueError):
        restored.load_prompt(path, "bob")


@pytest.fixture
def processor(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4,
                                "<unk>": 5, "<mask>": 6}), encoding="utf-8")
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = RobertaTokenizer(vocab_file=str(vocab), merges_file=str(merges))
    image_processor = ViTImageProcessor(size={"height": 16, "width": 16})
    return TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)


def test_collator_aligns_targets_with_trocr_generation(processor):
    image = Image.new("RGB", (16, 16))

    collate = Collator(processor, max_length=3)
    _, labels, texts = collate([(image, "ab"), (image, "a"), (image, "")])
    assert texts == ["ab", "a", ""]
    assert labels.tolist() == [[3, 4, 2], [3, 2, -100], [2, -100, -100]]
    decoder_inputs = tiny().backbone.prepare_decoder_input_ids_from_labels(labels)
    assert decoder_inputs.tolist() == [[2, 3, 4], [2, 3, 2], [2, 2, 0]]

    with pytest.raises(ValueError, match="Label too long"):
        collate([(image, "aba")])


@pytest.mark.parametrize("raw_storage_edit,verify_once", [(False, False), (True, False), (False, True)])
def test_encoder_cache_invalidates_changed_weights(tmp_path, processor, raw_storage_edit, verify_once):
    images = [tmp_path / f"{index}.png" for index in range(2)]
    for path, color in zip(images, ("black", "red"), strict=True):
        Image.new("RGB", (16, 16), color).save(path)

    model = tiny()
    encoder = model.backbone.encoder
    cache = EncoderCache(encoder, processor.image_processor, "cpu", tmp_path / "cache",
                         verify_once=verify_once)
    batches = []
    encoder.register_forward_hook(lambda _, __, output: batches.append(len(output.last_hidden_state)))

    first = cache.encode(images[:1])
    with torch.no_grad():
        model.prompt.add_(1)
    reordered = cache.encode(images[::-1])
    torch.testing.assert_close(first[0], reordered[1])
    assert batches == [1, 1]

    weight = encoder.embeddings.cls_token
    if raw_storage_edit:
        # Raw storage edits bypass version counters and are detected at the next phase.
        weight.data[0, 0, 0].add_(1)
        cache.refresh()
    else:
        with torch.no_grad():
            weight[0, 0, 0].add_(1)
    changed = cache.encode(images[:1])
    assert not torch.allclose(first, changed)
    assert batches == [1, 1, 1]

    with torch.no_grad():
        weight[0, 0, 0].add_(1)
    assert not torch.allclose(cache.encode(images[:1]), changed)
    assert batches == [1, 1, 1, 1]
    assert len(list((tmp_path / "cache").rglob("*.pt"))) == 2


def test_encoder_cache_bypasses_trainable_encoder(tmp_path, processor):
    path = tmp_path / "image.png"
    Image.new("RGB", (16, 16)).save(path)
    model = tiny()
    model.backbone.encoder.embeddings.cls_token.requires_grad_(True)
    directory = tmp_path / "cache"
    cache = EncoderCache(model.backbone.encoder, processor.image_processor, "cpu", directory)
    assert cache.encode([path]).requires_grad
    assert not directory.exists()


def test_writer_run_reuses_encoder_outputs(tmp_path, processor, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (16, 16), (index, 0, 0)).save(path)
        rows.append({"image": str(path), "text": "a"})

    args = Namespace(prompt_length=3, model_id="tiny", device="cpu", batch_size=2,
                     eval_batch_size=8, use_cache=True,
                     max_length=3, beams=1, output="runs/first", writer_id="test",
                     load_prompt=None, epochs=2, lr=0.01)
    backbone = tiny().backbone
    cache = EncoderCache(backbone.encoder, processor.image_processor, "cpu",
                         tmp_path / "cache", verify_once=True)
    fingerprint = cache._fingerprint
    fingerprints = []

    def record_fingerprint(*args):
        fingerprints.append(fingerprint(*args))
        return fingerprints[-1]

    monkeypatch.setattr(cache, "_fingerprint", record_fingerprint)
    batches = []
    backbone.encoder.register_forward_hook(
        lambda _, __, output: batches.append(len(output.last_hidden_state))
    )
    first = run_writer(args, rows[:2], rows[2:], processor, backbone, cache=cache)
    assert len(first["losses"]) == 2
    assert batches == [1, 2]

    args.output = "runs/second"
    args.batch_size = 1
    run_writer(args, rows[1:], rows[:1], processor, backbone, cache=cache)
    assert batches == [1, 2]
    assert len(fingerprints) == 1

    args.output = "runs/third"
    args.use_cache = False
    run_writer(args, rows[:2], rows[2:], processor, backbone, cache=cache)
    assert batches == [1] + [2] + [1] * 7
    assert len(fingerprints) == 1


@pytest.mark.parametrize("failure_stage", ["evaluation", "publication"])
def test_failed_rerun_does_not_leave_mixed_completed_results(tmp_path, processor, monkeypatch,
                                                            failure_stage):
    rows = []
    for index, color in enumerate(("black", "red")):
        image = tmp_path / f"{index}.png"
        Image.new("RGB", (16, 16), color).save(image)
        rows.append({"image": str(image), "text": "a"})
    support, query = rows[:1], rows[1:]
    output = tmp_path / "writer"
    args = Namespace(output=str(output), writer_id="test", model_id="tiny", device="cpu",
                     batch_size=1, eval_batch_size=1, use_cache=False, max_length=3,
                     beams=1, prompt_length=3, load_prompt=None, epochs=1, lr=0.01)
    backbone = tiny().backbone
    first = run_writer(args, support, query, processor, backbone)
    artifacts = [output / name for name in ("results.json", "initial_prompt.pt", "prompt.pt")]
    original_files = [path.read_bytes() for path in artifacts]

    with monkeypatch.context() as patches:
        if failure_stage == "evaluation":
            evaluate = experiment.evaluate
            call_count = 0

            def fail_last_evaluation(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 3:
                    raise RuntimeError("interrupted evaluation")
                return evaluate(*args, **kwargs)

            patches.setattr(experiment, "evaluate", fail_last_evaluation)
        else:
            replace = type(output).replace

            def fail_second_checkpoint(path, target):
                if target == output / "prompt.pt":
                    raise OSError("interrupted publication")
                return replace(path, target)

            patches.setattr(type(output), "replace", fail_second_checkpoint)

        torch.manual_seed(812)
        with pytest.raises((RuntimeError, OSError), match=f"interrupted {failure_stage}"):
            run_writer(args, support, query, processor, backbone)

    if failure_stage == "evaluation":
        assert [path.read_bytes() for path in artifacts] == original_files
        assert read_completed(args, support, query) == first
    else:
        assert not artifacts[0].exists()
        assert read_completed(args, support, query) is None

    recovered = run_writer(args, support, query, processor, backbone)
    assert read_completed(args, support, query) == recovered
    assert all(path.is_file() for path in artifacts)


def test_shared_sweep_evaluations_follow_query_and_prompt_length(tmp_path, processor, monkeypatch):
    evaluations = []
    training_rng = []

    def evaluate(model, loader, processor, device, use_prompt, max_length, beams, *, cache):
        assert loader.batch_size == 8
        iter(loader)
        evaluations.append(len(model.prompt) if use_prompt else None)
        texts = [row["text"] for row in loader.dataset.rows]
        return {"references": texts, "predictions": texts, "cer": 0, "wer": 0}

    def train(model, loader, device, epochs, lr, *, cache):
        assert loader.batch_size == 2
        training_rng.append(torch.get_rng_state())
        return [0.0]

    monkeypatch.setattr(experiment, "evaluate", evaluate)
    monkeypatch.setattr(experiment, "train", train)
    backbone = tiny().backbone
    shared = tmp_path / "shared"
    shared.mkdir()
    args = Namespace(model_id="tiny", device="cpu", batch_size=2, eval_batch_size=8, use_cache=False,
                     max_length=3, beams=1, writer_id="test", load_prompt=None, epochs=1, lr=0.01)
    row = {"image": "unused.png", "text": "a"}
    for index, (length, text) in enumerate([(3, "a"), (3, "a"), (4, "a"), (3, "b")]):
        torch.manual_seed(42)
        args.output = str(tmp_path / str(index))
        args.prompt_length = length
        result = run_writer(args, [row], [{**row, "text": text}], processor, backbone,
                            shared_evaluations=shared)
        assert result["base"]["predictions"] == result["untrained_prompt"]["predictions"] == [text]
    assert evaluations == [None, 3, 3, 3, 4, 4, None, 3, 3]
    assert torch.equal(training_rng[0], training_rng[1])


def test_balanced_writer_shards_cover_all_jobs():
    jobs = [(index, [], list(range(count))) for index, count in enumerate([9, 1, 8, 2, 7, 3])]
    shards = balance_shards(jobs, 2)
    assert sorted(job for shard in shards for job in shard) == jobs
    assert [sum(len(query) for _, _, query in shard) for shard in shards] == [15, 15]


@pytest.mark.parametrize("mode", ["joint", "frozen", "legacy"])
def test_meta_learning_trains_and_reloads_checkpoint(tmp_path, processor, monkeypatch, mode):
    manifest = tmp_path / "lines.json"
    rows = []
    for writer, color in (("alice", "black"), ("bob", "red"), ("carol", "blue")):
        for index, text in enumerate(("a", "b", "ab")):
            image = f"{writer}-{index}.png"
            Image.new("RGB", (16, 16), color).save(tmp_path / image)
            rows.append({"writer_id": writer, "image": image, "text": text})
    manifest.write_text(json.dumps(rows))

    base_checkpoints = []

    def load_tiny(_):
        model = tiny()
        base_checkpoints.append(model)
        return processor, model.backbone

    monkeypatch.setattr(meta_learning, "load_backbone", load_tiny)
    out = tmp_path / "train"
    freeze_backbone = mode == "frozen"
    flags = ["--freeze-backbone"] if freeze_backbone else []
    meta_learning.main(["train", "--manifest", str(manifest), "--output", str(out),
                        "--model-id", "tiny", "--device", "cpu", "--meta-epochs", "1",
                        "--prompt-length", "3", "--inner-steps", "2", "--inner-lr", "0.01", "--shots", "1",
                        "--query-size", "2", "--batch-size", "1", "--max-length", "3", *flags])
    path = out / "meta_init.pt"
    checkpoint = torch.load(path, weights_only=True)
    log = json.loads((out / "training_log.json").read_text())
    initial = WriterPrompt(tiny().backbone, 3, "tiny").state_dict()
    trained = checkpoint["model_state_dict"]
    assert checkpoint.keys() == {"model_state_dict"}
    assert len(log["query_losses"]) == 1
    assert log["config"]["freeze_backbone"] is freeze_backbone
    assert log["config"]["adaptation_optimizer"] == "adamw"
    assert len(log["held_out_writer_ids"]) == 1
    assert set(log["training_writer_ids"]).isdisjoint(log["held_out_writer_ids"])
    assert not torch.equal(initial["prompt"], trained["prompt"])
    if freeze_backbone:
        assert trained.keys() == {"prompt"}
        for name, value in base_checkpoints[0].backbone.state_dict().items():
            assert torch.equal(value, initial[f"backbone.{name}"])
        assert all(parameter.grad is None for parameter in base_checkpoints[0].backbone.parameters())
    else:
        for prefix in ("backbone.encoder.", "backbone.decoder."):
            assert any(not torch.equal(initial[name], trained[name])
                       for name in initial if name.startswith(prefix))

    if mode == "legacy":
        path = tmp_path / "legacy.pt"
        log["config"].pop("freeze_backbone")
        log["config"].pop("adaptation_optimizer")
        torch.save({**log, **checkpoint}, path)

    score = tmp_path / "score"
    original_evaluate = meta_learning.evaluate_writers
    original_tune = meta_learning.tune_prompt
    tuning_starts = []
    eval_flags = ["--epochs", "3", "--lr", "0.004"] if freeze_backbone else []
    expected_tuning = {"joint": (2, 0.01), "frozen": (3, 0.004), "legacy": (40, 0.003)}[mode]

    def check_prompt(model, *args):
        torch.testing.assert_close(model.prompt, trained["prompt"])
        return original_evaluate(model, *args)

    def track_tuning(model, loader, device, epochs, lr, *, cache):
        assert (epochs, lr) == expected_tuning
        tuning_starts.append((model.prompt.detach().clone(), loader.generator.get_state()))
        return original_tune(model, loader, device, epochs, lr, cache=cache)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(meta_learning, "evaluate_writers", check_prompt)
    monkeypatch.setattr(meta_learning, "tune_prompt", track_tuning)
    meta_learning.main(["evaluate", "--checkpoint", str(path), "--output", str(score),
                        "--device", "cpu", *eval_flags])
    results = json.loads((score / "results.json").read_text())
    [writer] = results["writers"]
    assert [writer["writer_id"]] == log["held_out_writer_ids"]
    assert results["config"]["inner_steps"] == 2
    assert results["config"]["adaptation_optimizer"] == "adamw"
    (meta_start, meta_shuffle), (random_start, random_shuffle) = tuning_starts
    torch.testing.assert_close(meta_start, trained["prompt"])
    torch.testing.assert_close(random_start, initial["prompt"])
    assert torch.equal(meta_shuffle, random_shuffle)
    assert len(writer["support"]) == 1 and len(writer["test"]) == 2
    assert writer["support"][0]["image"] not in {row["image"] for row in writer["test"]}
    for condition in meta_learning.CONDITIONS:
        assert len(writer[condition]["predictions"]) == 2
        assert writer[condition]["references"] == writer["initial_prompt"]["references"]
    expected = initial if freeze_backbone else trained
    for name, value in base_checkpoints[-1].backbone.state_dict().items():
        torch.testing.assert_close(value, expected[f"backbone.{name}"])


def test_meta_support_adaptation_matches_writer_tuning(processor):
    model = WriterPrompt(tiny().backbone, 3, "tiny", freeze_backbone=False).train()
    tuned = tiny()
    tuned.load_state_dict(model.state_dict())
    collate = Collator(processor, 3)
    support = torch.utils.data.DataLoader(
        [(Image.new("RGB", (16, 16), color), text)
         for color, text in [("black", "a"), ("white", "ab"), ("red", "b")]],
        batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42), collate_fn=collate,
    )
    before = {name: value.clone() for name, value in model.state_dict().items()}
    args = Namespace(device="cpu", inner_steps=2, inner_lr=0.003)
    model.prompt.grad = torch.ones_like(model.prompt)
    adapted = meta_learning.adapt_prompt(model, support, args)
    support.generator.manual_seed(42)
    experiment.train(tuned, support, args.device, args.inner_steps, args.inner_lr)
    torch.testing.assert_close(adapted, tuned.prompt)
    assert not torch.equal(before["prompt"], adapted)
    assert not adapted.requires_grad
    assert model.training and model.backbone.training
    torch.testing.assert_close(model.prompt.grad, torch.ones_like(model.prompt))
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("json_array", [False, True])
def test_split(tmp_path, json_array):
    rows = [{"image": f"{i}.png", "text": "hello", "writer_id": "a"} for i in range(6)]
    rows.append({"image": "other.png", "text": "hello", "writer_id": "b"})
    if not json_array:
        for row in rows:
            row["split"] = "test"
    path = tmp_path / "data.jsonl"

    def write_manifest():
        contents = json.dumps(rows, indent=2) if json_array else "\n".join(map(json.dumps, rows))
        path.write_text(contents)

    write_manifest()
    support, query = read_split(path, "a", 2, 42, min_query_size=3)
    assert len(support) == 2
    assert len(query) == 4
    assert (support, query) == read_split(path, "a", 2, 42, min_query_size=4)
    assert {row["image"] for row in support + query} == {str(tmp_path / f"{i}.png") for i in range(6)}
    assert all("split" not in row for row in support + query)
    with pytest.raises(ValueError, match=r"2 support \+ 5 query"):
        read_split(path, "a", 2, 42, min_query_size=5)
    with pytest.raises(ValueError, match="positive"):
        read_split(path, "a", 2, 42, min_query_size=0)

    rows[-2]["image"] = rows[0]["image"]
    write_manifest()
    with pytest.raises(ValueError, match="Duplicate"):
        read_split(path, "a", 2, 42)
