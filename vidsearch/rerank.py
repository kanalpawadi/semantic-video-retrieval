"""Second pass: ask a small vision-language model whether each top candidate matches."""
import cv2
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
SIZE = 512           # the model's input size
IMAGE_TOKENS = 64    # tokens the model uses for one such image
CANDIDATES = 10
GAP_S = 0.9          # candidates from one video are at least this far apart
WEIGHT = 1.0         # weight of the second pass, chosen on the Q and D questions
QUESTION = ('Search request: "{}" Does this image show exactly what is requested, '
            "including the action? Answer Yes or No.")


def prompt(query):
    """The model's chat format for one single-tile image and a question."""
    image = ("<fake_token_around_image><global-img>" + "<image>" * IMAGE_TOKENS
             + "<fake_token_around_image>")
    return f"<|im_start|>User:{image}{QUESTION.format(query)}<end_of_utterance>\nAssistant:"


def candidate_image(frame, box):
    """Crop around the best motion crop with extra surroundings, or use the whole frame."""
    if box is not None:
        height, width = frame.shape[:2]
        left, top, side = box
        wide = int(min(height, width, max(448, side * 1.6)))
        left = int(np.clip(left + side / 2 - wide / 2, 0, width - wide))
        top = int(np.clip(top + side / 2 - wide / 2, 0, height - wide))
        frame = frame[top:top + wide, left:left + wide]
    frame = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def combine(similarities, answers):
    """Add both signals after giving each the same spread over the candidates."""
    def standard(values):
        values = np.asarray(values, np.float64)
        return (values - values.mean()) / (values.std() + 1e-6)
    return standard(similarities) + WEIGHT * standard(answers)


class Reranker:
    def __init__(self, device):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=self.dtype).to(device).eval()
        self.yes, self.no = ([self.tokenizer.encode(w, add_special_tokens=False)[0]
                              for w in words] for words in ((" Yes", "Yes"), (" No", "No")))

    @torch.inference_mode()
    def ask(self, query, images, batch_size=10):
        """Return log-odds of "Yes" over "No" for each image."""
        tokens = self.tokenizer(prompt(query), return_tensors="pt", add_special_tokens=False)
        tokens = tokens["input_ids"].to(self.device)
        answers = []
        for i in range(0, len(images), batch_size):
            pixels = torch.from_numpy(np.stack(images[i:i + batch_size])).to(self.device)
            pixels = pixels.permute(0, 3, 1, 2).to(self.dtype) / 127.5 - 1
            ids = tokens.expand(len(pixels), -1)
            logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                pixel_values=pixels[:, None], logits_to_keep=1).logits[:, -1]
            logits = logits.float()
            answers.append(logits[:, self.yes].logsumexp(1) - logits[:, self.no].logsumexp(1))
        return torch.cat(answers).cpu().numpy()

    def ranked(self, index, query, query_vector, count):
        """Return the top candidates reordered by the combined score."""
        candidates = index.ranked(query_vector, CANDIDATES, GAP_S)
        images = [candidate_image(index.frame_image(c["frame"]), c["best_crop"])
                  for c in candidates]
        scores = combine([c["score"] for c in candidates], self.ask(query, images))
        return [{**candidates[i], "score": float(scores[i])} for i in np.argsort(-scores)[:count]]

    def best(self, index, query, query_vector):
        """Return (video_id, time_s, score) after checking the top candidates."""
        top = self.ranked(index, query, query_vector, 1)[0]
        return top["video_id"], top["time_s"], top["score"]
