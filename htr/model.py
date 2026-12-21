from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput


DEFAULT_MODEL_ID = "microsoft/trocr-base-handwritten"


def encode_images(encoder, pixels):
    track_grad = torch.is_grad_enabled() and any(p.requires_grad for p in encoder.parameters())
    with torch.set_grad_enabled(track_grad):
        return encoder(pixel_values=pixels, return_dict=True).last_hidden_state


class WriterPrompt(nn.Module):
    """Prefix in encoder hidden space, before any encoder-to-decoder projection."""

    def __init__(self, backbone, length=16, model_id=DEFAULT_MODEL_ID, *, freeze_backbone=True):
        super().__init__()
        if length < 1:
            raise ValueError("Prompt length must be positive")
        self.backbone = backbone.requires_grad_(not freeze_backbone)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.eval()
        self.model_id = model_id
        self.prompt = nn.Parameter(torch.empty(length, backbone.encoder.config.hidden_size))
        nn.init.normal_(self.prompt, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()  # Frozen dropout must stay deterministic.
        return self

    def encode_images(self, pixels):
        return encode_images(self.backbone.encoder, pixels)

    def encode(self, pixels, use_prompt=True, *, encoder_hidden=None, prompt=None):
        hidden = self.encode_images(pixels) if encoder_hidden is None else encoder_hidden
        if use_prompt:
            prompt = self.prompt if prompt is None else prompt
            prefix = prompt.to(hidden.dtype).unsqueeze(0).expand(hidden.size(0), -1, -1)
            hidden = torch.cat((prefix, hidden), dim=1)
        return BaseModelOutput(last_hidden_state=hidden)

    def forward(self, pixels, labels, *, encoder_hidden=None, prompt=None):
        decoder_inputs = self.backbone.prepare_decoder_input_ids_from_labels(labels)
        outputs = self.backbone(
            encoder_outputs=self.encode(pixels, encoder_hidden=encoder_hidden, prompt=prompt),
            decoder_input_ids=decoder_inputs,
            use_cache=False,
            return_dict=True,
        )
        # The decoder input is already shifted. Score each logit against its label.
        logits = outputs.logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                               ignore_index=-100)
        return Seq2SeqLMOutput(loss=loss, **outputs)

    @torch.no_grad()
    def generate(self, pixels, use_prompt=True, *, encoder_hidden=None, prompt=None, **kwargs):
        outputs = self.encode(pixels, use_prompt, encoder_hidden=encoder_hidden, prompt=prompt)
        return self.backbone.generate(encoder_outputs=outputs, **kwargs)

    def save_prompt(self, path, writer_id):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt": self.prompt.detach().cpu(), "writer_id": str(writer_id),
                    "model_id": self.model_id}, path)

    def load_prompt(self, path, writer_id):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["writer_id"] != str(writer_id) or state["model_id"] != self.model_id:
            raise ValueError("Writer or backbone mismatch")
        if state["prompt"].shape != self.prompt.shape:
            raise ValueError("Prompt shape mismatch")
        with torch.no_grad():
            self.prompt.copy_(state["prompt"])
