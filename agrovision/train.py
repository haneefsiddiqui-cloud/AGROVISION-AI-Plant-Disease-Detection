"""Train the plant model, crop models or the 38-class benchmark.
python -m agrovision.train --task plant
python -m agrovision.train --task crops
python -m agrovision.train --task benchmark --arch resnet50
"""
import argparse
import json
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import ARCHS, MODELS, REPORTS, SPLITS
from .models import EVAL_TF, TRAIN_TF, build

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Leaves(Dataset):
    def __init__(self, df, target, classes, tf):
        self.paths = df.path.tolist()
        self.y = [classes.index(v) for v in df[target]]
        self.tf = tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.y[i]


def run_epoch(model, loader, opt=None):
    model.train(opt is not None)
    if opt:  # keep frozen BatchNorm statistics unchanged
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                m.eval()
    loss_sum, truth, preds = 0.0, [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(opt is not None):
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
        if opt:
            opt.zero_grad()
            loss.backward()
            opt.step()
        loss_sum += loss.item() * len(y)
        truth += y.tolist()
        preds += out.argmax(1).tolist()
    return loss_sum / len(truth), accuracy_score(truth, preds), truth, preds


def train(name, df, target, arch, epochs):
    classes = sorted(df[target].unique())
    loaders = {s: DataLoader(Leaves(df[df.split == s], target, classes,
                                    TRAIN_TF if s == "train" else EVAL_TF),
                             batch_size=32, shuffle=s == "train", num_workers=2)
               for s in ("train", "val", "test")}
    model, head, tail = build(arch, len(classes))
    model.to(DEVICE).requires_grad_(False)
    head.requires_grad_(True)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    ckpt = MODELS / f"{name}.pt"
    history, best, start = [], -1.0, time.time()

    for stage, lr in (("frozen", 1e-3), ("finetune", 1e-4)):
        if stage == "finetune":
            for block in tail:
                block.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        for _ in range(epochs):
            tl, ta, _, _ = run_epoch(model, loaders["train"], opt)
            vl, va, truth, preds = run_epoch(model, loaders["val"])
            f1 = precision_recall_fscore_support(truth, preds, average="macro", zero_division=0)[2]
            history.append(dict(stage=stage, train_loss=tl, val_loss=vl, train_acc=ta, val_acc=va))
            print(name, stage, f"val_acc={va:.4f} val_f1={f1:.4f}")
            if f1 > best:
                best = f1
                torch.save(dict(arch=arch, classes=classes, state=model.state_dict(),
                                version=time.strftime("%Y%m%d-%H%M")), ckpt)
    seconds = time.time() - start

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["state"])
    _, acc, truth, preds = run_epoch(model, loaders["test"])
    p, r, f1, _ = precision_recall_fscore_support(truth, preds, average="macro", zero_division=0)
    model.eval().cpu()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        t = time.time()
        for _ in range(20):
            model(dummy)
    metrics = dict(name=name, arch=arch, accuracy=acc, precision=p, recall=r, f1=f1,
                   train_seconds=seconds, size_mb=ckpt.stat().st_size / 1e6,
                   cpu_inference_ms=(time.time() - t) / 20 * 1000, history=history)
    (REPORTS / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    ids = list(range(len(classes)))
    (REPORTS / f"{name}_report.txt").write_text(classification_report(
        truth, preds, labels=ids, target_names=classes, zero_division=0))
    fig, ax = plt.subplots(figsize=(14, 14))
    ConfusionMatrixDisplay.from_predictions(truth, preds, labels=ids, display_labels=classes,
                                            xticks_rotation=90, ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(REPORTS / f"{name}_confusion.png")
    hist = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    hist[["train_acc", "val_acc"]].plot(ax=axes[0])
    hist[["train_loss", "val_loss"]].plot(ax=axes[1])
    fig.savefig(REPORTS / f"{name}_curves.png")
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["plant", "crops", "benchmark"], required=True)
    ap.add_argument("--arch", choices=ARCHS, default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=3, help="per stage")
    a = ap.parse_args()
    df = pd.read_csv(SPLITS, dtype={"group": str})
    if a.task == "plant":
        train("plant", df, "plant", a.arch, a.epochs)
    elif a.task == "benchmark":
        train(f"benchmark_{a.arch}", df, "label", a.arch, a.epochs)
    else:
        for plant, part in df.groupby("plant"):
            if part.label.nunique() > 1:  # one-class crops cannot be classified
                train(f"disease_{plant}", part, "label", a.arch, a.epochs)


if __name__ == "__main__":
    main()
