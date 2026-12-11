import json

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

from htr.data import Collator, read_split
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


def test_collator_aligns_targets_with_trocr_generation(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4,
                                "<unk>": 5, "<mask>": 6}), encoding="utf-8")
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = RobertaTokenizer(vocab_file=str(vocab), merges_file=str(merges))
    image_processor = ViTImageProcessor(size={"height": 16, "width": 16})
    processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)
    image = Image.new("RGB", (16, 16))

    collate = Collator(processor, max_length=3)
    _, labels, texts = collate([(image, "ab"), (image, "a"), (image, "")])
    assert texts == ["ab", "a", ""]
    assert labels.tolist() == [[3, 4, 2], [3, 2, -100], [2, -100, -100]]
    decoder_inputs = tiny().backbone.prepare_decoder_input_ids_from_labels(labels)
    assert decoder_inputs.tolist() == [[2, 3, 4], [2, 3, 2], [2, 2, 0]]

    with pytest.raises(ValueError, match="Label too long"):
        collate([(image, "aba")])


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
