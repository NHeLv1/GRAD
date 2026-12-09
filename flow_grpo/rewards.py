"""Paper reward adapters, derived from the original AWM implementation.

Release changes: only the three paper rewards are exposed, and GenEval uses
JSON with base64-encoded JPEGs rather than Python object serialization.
"""
import base64
import io
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image


def to_uint8(images):
    if isinstance(images, torch.Tensor):
        images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        images = images.transpose(0, 2, 3, 1)
    return images


def pickscore_score(device):
    url = os.getenv("PICKSCORE_SERVER_URL")
    if url:
        from flow_grpo.pickscore_remote import remote_score
        return remote_score(url)
    from flow_grpo.pickscore_scorer import PickScoreScorer
    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def score(images, prompts, metadata):
        return scorer(prompts, [Image.fromarray(i) for i in to_uint8(images)]), {}

    return score


def ocr_score(device):
    url = os.getenv("OCR_SERVER_URL")
    if url:
        from flow_grpo.ocr_remote import remote_score
        return remote_score(url)
    from flow_grpo.ocr import OcrScorer
    scorer = OcrScorer(model_dir=os.getenv("OCR_MODEL_DIR"))

    def score(images, prompts, metadata):
        return scorer(to_uint8(images), prompts), {}

    return score


def geneval_score(device):
    import requests
    url = os.getenv("GENEVAL_SERVER_URL", "http://127.0.0.1:18085")

    def score(images, prompts, metadata, only_strict):
        images = to_uint8(images)
        if len(images) != len(metadata) or not len(images):
            raise ValueError("GenEval requires one metadata record per image")
        batch_count = (len(images) + 63) // 64
        all_scores, all_rewards, all_strict = [], [], []
        grouped, grouped_strict = defaultdict(list), defaultdict(list)
        # Retain the original equal-sized partition and default JPEG encoding.
        for imgs, metas in zip(np.array_split(images, batch_count),
                               np.array_split(metadata, batch_count)):
            encoded = []
            for image in imgs:
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, format="JPEG")
                encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
            response = requests.post(url, json={"images": encoded,
                "meta_datas": list(metas), "only_strict": bool(only_strict)}, timeout=600)
            response.raise_for_status()
            data = response.json()
            for key, target in (("scores", all_scores), ("rewards", all_rewards),
                                ("strict_rewards", all_strict)):
                if len(data[key]) != len(imgs):
                    raise ValueError(f"Unexpected GenEval {key} length")
                target.extend(data[key])
            for key, value in data["group_rewards"].items():
                grouped[key].extend(value)
            for key, value in data["group_strict_rewards"].items():
                grouped_strict[key].extend(value)
        return all_scores, all_rewards, all_strict, dict(grouped), dict(grouped_strict)

    return score


def multi_score(device, score_dict):
    factories = {"geneval": geneval_score, "ocr": ocr_score, "pickscore": pickscore_score}
    score_fns = {name: factories[name](device) for name in score_dict}

    def score(images, prompts, metadata, only_strict=True):
        total_scores, details = [], {}
        for name, weight in score_dict.items():
            if name == "geneval":
                scores, rewards, strict, groups, strict_groups = score_fns[name](
                    images, prompts, metadata, only_strict)
                details["accuracy"] = rewards
                details["strict_accuracy"] = strict
                details.update({f"{k}_accuracy": v for k, v in groups.items()})
                details.update({f"{k}_strict_accuracy": v for k, v in strict_groups.items()})
            else:
                scores, _ = score_fns[name](images, prompts, metadata)
            details[name] = scores
            weighted = [weight * s for s in scores]
            total_scores = [a + b for a, b in zip(total_scores, weighted)] if total_scores else weighted
        details["avg"] = total_scores
        return details, {}

    return score
