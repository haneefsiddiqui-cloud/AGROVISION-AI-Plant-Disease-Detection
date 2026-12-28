"""Safety gate and crop-to-model routing, with lazy loading."""
from functools import lru_cache

import numpy as np

from .config import BLUR_THRESHOLD, DISEASE_THRESHOLD, MODELS, PLANT_THRESHOLD


def is_blurry(image) -> bool:
    g = np.asarray(image.convert("L").resize((224, 224)), dtype=float)
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    return lap.var() < BLUR_THRESHOLD


@lru_cache(maxsize=2)  # plant model plus one crop model
def load(name):
    import torch

    from .models import build
    ck = torch.load(MODELS / f"{name}.pt", map_location="cpu")
    model = build(ck["arch"], len(ck["classes"]), pretrained=False)[0]
    model.load_state_dict(ck["state"])
    return model.eval(), ck["classes"]


def predict(name, image):
    import torch

    from .models import EVAL_TF
    model, classes = load(name)
    with torch.no_grad():
        probs = model(EVAL_TF(image.convert("RGB")).unsqueeze(0)).softmax(1)[0]
    top = probs.topk(min(3, len(classes)))
    return [(classes[i], float(p)) for p, i in zip(top.values, top.indices)]


def diagnose(image, predict_fn=predict, blurry_fn=is_blurry):
    if blurry_fn(image):
        return dict(status="retake", message="The photo is blurred. Please take another one.")
    plant, conf = predict_fn("plant", image)[0]
    result = dict(plant=plant, plant_confidence=conf)
    if conf < PLANT_THRESHOLD:
        return {**result, "status": "unknown",
                "message": "Unknown or unsupported plant. Retake the photo or ask an expert."}
    try:
        top = predict_fn(f"disease_{plant}", image)
    except FileNotFoundError:
        return {**result, "status": "unsupported",
                "message": f"No disease model for {plant}. Please consult an expert."}
    label, dconf = top[0]
    result.update(disease=label.split("___")[-1].replace("_", " ").strip(),
                  confidence=dconf, alternatives=top[1:])
    if dconf < DISEASE_THRESHOLD:
        return {**result, "status": "uncertain",
                "message": "Uncertain result. Retake the photo or ask an expert."}
    return {**result, "status": "healthy" if label.endswith("healthy") else "diseased"}
