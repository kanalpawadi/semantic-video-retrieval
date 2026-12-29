"""Image and text encoder around pretrained CLIP-style models."""
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import cached_file

# Weights are pinned to exact commits so results can be reproduced.
MODELS = {
    "clip-b32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "siglip2-b16": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
    "siglip2-b16-512": ("google/siglip2-base-patch16-512", "a89f5c5093f902bf39d3cd4d81d2c09867f0724b"),
}


class Encoder:
    def __init__(self, model_key, device=None):
        self.model_key = model_key
        self.model_id, self.revision = MODELS[model_key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            self.model_id, revision=self.revision, dtype=self.dtype
        ).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        # Read directly: the image processor classes would also need torchvision.
        with open(cached_file(self.model_id, "preprocessor_config.json",
                              revision=self.revision), encoding="utf-8") as file:
            processor = json.load(file)
        self.size = self.model.config.vision_config.image_size
        shape = (1, 3, 1, 1)
        self.mean = torch.tensor(processor["image_mean"], device=self.device).view(shape)
        self.std = torch.tensor(processor["image_std"], device=self.device).view(shape)
        self.is_siglip = "siglip" in self.model_id

    @property
    def device_name(self):
        return torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"

    @staticmethod
    def _unit(features):
        if not torch.is_tensor(features):  # transformers 5 returns an output object
            features = features.pooler_output
        return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_images(self, images):
        """Encode a list of size x size RGB uint8 arrays to unit vectors."""
        pixels = torch.from_numpy(np.stack(images)).to(self.device)
        pixels = pixels.permute(0, 3, 1, 2).float().div_(255).sub_(self.mean).div_(self.std)
        return self._unit(self.model.get_image_features(pixel_values=pixels.to(self.dtype)))

    @torch.inference_mode()
    def encode_texts(self, texts):
        """Encode a list of strings to unit vectors."""
        if self.is_siglip:  # trained on lowercase text padded to 64 tokens
            tokens = self.tokenizer([t.lower() for t in texts], padding="max_length",
                                    max_length=64, truncation=True, return_tensors="pt")
            inputs = {"input_ids": tokens["input_ids"].to(self.device)}
        else:
            tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=77,
                                    return_tensors="pt")
            inputs = {k: tokens[k].to(self.device) for k in ("input_ids", "attention_mask")}
        return self._unit(self.model.get_text_features(**inputs))
