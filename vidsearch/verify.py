"""Third pass: decide whether anything in the videos matches the question at all.

Rule: the question is rejected only when none of the first-pass candidates passes. The answer
that is returned otherwise is unchanged, so this pass can only remove answers, not move them.
"""
from itertools import islice

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
QUESTION = 'Does this image show the following? "{}" Answer Yes or No.'
THRESHOLD = -1.5     # lowest accepted log-odds of "Yes"; see NOTES.md for how it was chosen
PATCH, MERGE = 16, 2  # the model reads 16-pixel patches and merges them 2 x 2


def prompt(query, image_tokens):
    """The model's chat format for one image and a question, with thinking switched off."""
    return ("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * image_tokens
            + f"<|vision_end|>{QUESTION.format(query)}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def to_patches(images):
    """Cut RGB uint8 images (batch, side, side, 3) into the flat patches the model expects."""
    count, side = images.shape[0], images.shape[1]
    blocks = side // (PATCH * MERGE)
    pixels = images.permute(0, 3, 1, 2).float() / 127.5 - 1
    pixels = pixels.reshape(count, 3, blocks, MERGE, PATCH, blocks, MERGE, PATCH)
    pixels = pixels.permute(0, 2, 5, 3, 6, 1, 4, 7)  # merged blocks stay together
    pixels = pixels.reshape(-1, 3, 1, PATCH, PATCH)
    return pixels.expand(-1, -1, 2, -1, -1).reshape(len(pixels), -1)  # a still is 2 equal frames


def any_match(ask, query, images, chunk):
    """True as soon as one image passes; ask(query, images) returns the log-odds of "Yes"."""
    images = iter(images)
    while batch := list(islice(images, chunk)):
        if (ask(query, batch) >= THRESHOLD).any():
            return True
    return False


class PatchLinear(torch.nn.Module):
    """A 3D convolution that never overlaps, written as a matrix product.

    The result is the same. In PyTorch 2.9 the 16-bit convolution takes minutes on this model.
    """

    def __init__(self, convolution):
        super().__init__()
        self.weight, self.bias = convolution.weight, convolution.bias

    def forward(self, x):
        out = torch.nn.functional.linear(x.flatten(1), self.weight.flatten(1), self.bias)
        return out[:, :, None, None, None]


class Verifier:
    def __init__(self, device):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=self.dtype).to(device).eval()
        for module in list(self.model.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, torch.nn.Conv3d) and child.kernel_size == child.stride:
                    setattr(module, name, PatchLinear(child))
        self.yes, self.no = ([self.tokenizer.encode(w, add_special_tokens=False)[0]
                              for w in words] for words in (("Yes", " Yes", "yes"),
                                                            ("No", " No", "no")))
        self.image_token = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    @torch.inference_mode()
    def ask(self, query, images):
        """Return log-odds of "Yes" over "No" for each square RGB image."""
        images = torch.from_numpy(np.stack(images)).to(self.device)
        side = images.shape[1] // PATCH
        ids = self.tokenizer(prompt(query, (side // MERGE) ** 2), return_tensors="pt",
                             add_special_tokens=False)["input_ids"].to(self.device)
        ids = ids.expand(len(images), -1)
        logits = self.model(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            mm_token_type_ids=(ids == self.image_token).int(),
            pixel_values=to_patches(images).to(self.dtype),
            image_grid_thw=torch.tensor([[1, side, side]] * len(images), device=self.device),
            logits_to_keep=1).logits[:, -1].float()
        odds = logits[:, self.yes].logsumexp(1) - logits[:, self.no].logsumexp(1)
        return odds.cpu().numpy()

    def matches(self, query, images):
        """Check the images in ranked order; genuine matches usually stop early."""
        return any_match(self.ask, query, images, chunk=2 if self.device == "cuda" else 1)
