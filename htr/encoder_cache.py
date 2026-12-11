import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import transformers

from .data import load_image


class EncoderCache:
    def __init__(self, model, image_processor, device, directory):
        self.model = model
        self.image_processor = image_processor
        self.device = torch.device(device)
        self.directory = Path(directory)
        self.namespace = None
        self.state = None
        self.invalidated = False
        self.outputs = {}

    def refresh(self):
        # Verify the actual weight bytes at the start of each train/eval phase.
        self.state = None

    def _cache_directory(self):
        if self.invalidated:
            return None

        encoder = self.model.backbone.encoder
        tensors = [*encoder.named_parameters(), *encoder.named_buffers()]
        if any(module.training for module in encoder.modules()) or any(
            tensor.requires_grad or tensor.is_inference() for _, tensor in tensors
        ):
            self.refresh()
            return None

        device_type = self.device.type
        autocast_dtype = (torch.get_autocast_dtype(device_type)
                          if torch.is_autocast_enabled(device_type) else None)
        context = (device_type, str(autocast_dtype), torch.get_float32_matmul_precision())
        # PyTorch updates the version on optimizer steps and in-place tensor updates.
        # Tensor identity and storage also detect parameter replacement and model moves.
        state = (id(encoder), context, tuple(
            (name, id(tensor), tensor.data_ptr(), tensor._version, tensor.dtype, tensor.device,
             tensor.shape, tensor.stride()) for name, tensor in tensors
        ))
        if state != self.state:
            metadata = ("encoder-cache-v1", str(torch.__version__), transformers.__version__,
                        type(encoder).__module__, type(encoder).__qualname__, encoder.config.to_dict(),
                        type(self.image_processor).__name__, self.image_processor.to_dict(), context)
            digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, default=str).encode())
            for name, tensor in tensors:
                digest.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode())
                raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                digest.update(raw.numpy())
            namespace = self.directory / digest.hexdigest()
            if self.namespace is not None and namespace != self.namespace:
                self.outputs.clear()
                self.invalidated = True
                return None
            self.namespace = namespace
            self.state = state
        return self.namespace

    def _encode_images(self, paths):
        pixels = self.image_processor(images=[load_image(path) for path in paths],
                                      return_tensors="pt").pixel_values
        return self.model.encode_images(pixels.to(self.device))

    def encode(self, image_paths):
        directory = self._cache_directory()
        if directory is None:
            return self._encode_images(image_paths)

        paths = [str(Path(path).resolve()) for path in image_paths]
        missing = {}
        for path in dict.fromkeys(paths):
            if path in self.outputs:
                continue
            file = directory / (hashlib.sha256(path.encode()).hexdigest() + ".pt")
            try:
                self.outputs[path] = torch.load(file, map_location="cpu", weights_only=True)
            except FileNotFoundError:
                missing[path] = file

        if missing:
            hidden = self._encode_images(missing)
            directory.mkdir(parents=True, exist_ok=True)
            for (path, file), output in zip(missing.items(), hidden.detach().cpu(), strict=True):
                output = output.clone()
                # Publish complete files so other sweep workers can read them safely.
                with NamedTemporaryFile(dir=directory, delete=False) as handle:
                    temporary = Path(handle.name)
                try:
                    torch.save(output, temporary)
                    temporary.replace(file)
                finally:
                    temporary.unlink(missing_ok=True)
                self.outputs[path] = output
            if len(missing) == len(paths):
                return hidden

        return torch.stack([self.outputs[path] for path in paths]).to(self.device)
