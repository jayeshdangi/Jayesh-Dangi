"""Sports Action Image Classification (CNN) training, evaluation, and inference."""

from __future__ import annotations

import json
import os
import random
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision
    from torchvision.transforms import v2 as T

    HAS_TORCHVISION = True
except ImportError:
    torchvision = None
    T = None
    HAS_TORCHVISION = False

CLASSES = ["Running", "Riding Bike", "Riding Horse"]
REPO_URL = "https://github.com/GenevieveMasioni/human-action-recognition.git"
IMG = 128
PRE = 144
MEAN_LIST = [0.485, 0.456, 0.406]
STD_LIST = [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _handle_remove_readonly(func: Any, path: str, _exc_info: Any) -> None:
    """Clear read-only attribute before deleting files (fixes Windows .git rmtree)."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def ensure_dataset(data_dir: Path) -> dict[str, dict[str, int]]:
    """Clone the sports action dataset if not already present and return split counts."""
    train_ok = all((data_dir / "TrainSet" / c).is_dir() for c in CLASSES)
    test_ok = all((data_dir / "TestSet" / c).is_dir() for c in CLASSES)

    if not (train_ok and test_ok):
        tmp_repo = data_dir.parent / "_repo_tmp"
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo, onerror=_handle_remove_readonly)

        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", REPO_URL, str(tmp_repo)],
            check=True,
        )
        try:
            for split in ("TrainSet", "TestSet"):
                for cls_name in CLASSES:
                    src = tmp_repo / "dataset" / split / cls_name
                    dst = data_dir / split / cls_name
                    if dst.exists():
                        shutil.rmtree(dst, onerror=_handle_remove_readonly)
                    shutil.copytree(src, dst)
        finally:
            if tmp_repo.exists():
                shutil.rmtree(tmp_repo, onerror=_handle_remove_readonly)

    return dataset_counts(data_dir)


def dataset_counts(data_dir: Path) -> dict[str, dict[str, int]]:
    """Return image counts per class for TrainSet and TestSet."""
    counts: dict[str, dict[str, int]] = {}
    for split in ("TrainSet", "TestSet"):
        split_counts: dict[str, int] = {}
        for cls_name in CLASSES:
            cls_dir = data_dir / split / cls_name
            if cls_dir.is_dir():
                split_counts[cls_name] = sum(
                    1
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                )
            else:
                split_counts[cls_name] = 0
        counts[split] = split_counts
    return counts


def load_split(root: Path, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load RGB images resized to (PRE, PRE) as uint8 CHW tensors."""
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    paths: list[str] = []
    for ci, cls_name in enumerate(classes):
        cls_dir = root / cls_name
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for p in files:
            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((PRE, PRE), Image.BILINEAR)
                arr = np.asarray(rgb, dtype=np.uint8).copy()
            xs.append(torch.from_numpy(arr).permute(2, 0, 1))
            ys.append(ci)
            paths.append(str(p))
    if not xs:
        raise ValueError(f"No images found under {root}")
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), paths


def balance(
    X: torch.Tensor, y: torch.Tensor, paths: list[str], n: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Subsample each class to `n` samples deterministically."""
    rng = random.Random(seed)
    keep: list[int] = []
    y_list = y.tolist()
    for c in sorted(set(y_list)):
        idx = [i for i, v in enumerate(y_list) if v == c]
        rng.shuffle(idx)
        keep.extend(idx[:n])
    keep.sort()
    return X[keep], y[keep], [paths[i] for i in keep]


def stratified_split(y: torch.Tensor, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Return stratified train and validation index lists."""
    rng = random.Random(seed)
    tr: list[int] = []
    va: list[int] = []
    y_list = y.tolist()
    for c in sorted(set(y_list)):
        idx = [i for i, v in enumerate(y_list) if v == c]
        rng.shuffle(idx)
        k = max(1, round(len(idx) * val_frac))
        va.extend(idx[:k])
        tr.extend(idx[k:])
    return tr, va


def norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize uint8/float CHW or NCHW tensor using ImageNet mean and std."""
    mean = torch.tensor(MEAN_LIST, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD_LIST, device=x.device).view(1, 3, 1, 1)
    return ((x.float() / 255.0) - mean) / std


def center_crop_tensor(x: torch.Tensor) -> torch.Tensor:
    """Center-crop a (C, H, W) or (N, C, H, W) tensor to (IMG, IMG)."""
    if HAS_TORCHVISION:
        return T.CenterCrop(IMG)(x)
    h, w = x.shape[-2], x.shape[-1]
    top = max(0, (h - IMG) // 2)
    left = max(0, (w - IMG) // 2)
    return x[..., top : top + IMG, left : left + IMG]


def _augment_pil_fallback(img_tensor: torch.Tensor) -> torch.Tensor:
    """Apply lightweight augmentation using PIL when torchvision is unavailable."""
    arr = img_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    im = Image.fromarray(arr)
    w, h = im.size
    scale = random.uniform(0.55, 1.0)
    crop_size = max(32, int(min(w, h) * (scale ** 0.5)))
    left = random.randint(0, max(0, w - crop_size))
    top = random.randint(0, max(0, h - crop_size))
    im = im.crop((left, top, left + crop_size, top + crop_size)).resize(
        (IMG, IMG), Image.BILINEAR
    )
    if random.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    im = im.rotate(random.uniform(-12, 12), resample=Image.BILINEAR)
    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.7, 1.3))
    im = ImageEnhance.Contrast(im).enhance(random.uniform(0.7, 1.3))
    im = ImageEnhance.Color(im).enhance(random.uniform(0.7, 1.3))
    out = np.asarray(im, dtype=np.uint8).copy()
    return torch.from_numpy(out).permute(2, 0, 1)


if HAS_TORCHVISION:
    _TRAIN_TF = T.Compose(
        [
            T.RandomResizedCrop(IMG, scale=(0.55, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(12),
            T.ColorJitter(0.3, 0.3, 0.3, 0.05),
        ]
    )
else:
    _TRAIN_TF = _augment_pil_fallback


class Net(nn.Module):
    """4-block CNN matching the notebook architecture."""

    def __init__(self, n_classes: int = len(CLASSES), p_drop: float = 0.4) -> None:
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 192),
        )
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(192, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)
        return self.head(pooled)


def build_model(model_type: str = "cnn", n_classes: int = len(CLASSES)) -> nn.Module:
    """Instantiate either the from-scratch Net or pretrained ResNet-18."""
    if model_type == "resnet18":
        if not HAS_TORCHVISION:
            raise RuntimeError("torchvision is required for ResNet-18 transfer learning.")
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
        return m
    return Net(n_classes=n_classes)


@torch.no_grad()
def predict_probs(model: nn.Module, X: torch.Tensor, bs: int = 64) -> torch.Tensor:
    """Predict softmax class probabilities for a tensor of PRE-sized images."""
    model.eval()
    out: list[torch.Tensor] = []
    for i in range(0, len(X), bs):
        batch = center_crop_tensor(X[i : i + bs]).to(DEVICE)
        out.append(F.softmax(model(norm(batch)), dim=1).cpu())
    return torch.cat(out, dim=0)


def _run_seed(
    seed: int,
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xva: torch.Tensor,
    yva: torch.Tensor,
    model_type: str,
    epochs: int,
    lr: float,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train one seed with OneCycleLR and return best-validation checkpoint."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = build_model(model_type, len(CLASSES)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    bs = 16
    batches_per_epoch = sum(1 for i in range(0, len(Xtr), bs) if min(bs, len(Xtr) - i) >= 2)
    steps = max(1, epochs * batches_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    hist: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl = 0.0
        tc = 0
        seen = 0
        for i in range(0, len(Xtr), bs):
            b = perm[i : i + bs]
            if len(b) < 2:
                continue
            xb = torch.stack([_TRAIN_TF(Xtr[j]) for j in b]).to(DEVICE)
            yb = ytr[b].to(DEVICE)
            out = model(norm(xb))
            loss = F.cross_entropy(out, yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
            tc += (out.argmax(1) == yb).sum().item()
            seen += len(b)

        p = predict_probs(model, Xva)
        vl = F.nll_loss(p.clamp_min(1e-8).log(), yva).item()
        va = (p.argmax(1) == yva).float().mean().item()

        hist["train_loss"].append(round(tl / max(1, seen), 4))
        hist["train_acc"].append(round(tc / max(1, seen), 4))
        hist["val_loss"].append(round(vl, 4))
        hist["val_acc"].append(round(va, 4))

        if va >= best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_val


def train_and_evaluate(
    data_dir: Path,
    artifacts_dir: Path,
    model_type: str = "cnn",
    epochs: int = 25,
    seeds: list[int] | None = None,
    lr: float = 3e-3,
) -> dict[str, Any]:
    """Ensure dataset, train across seeds, evaluate best validation run, and save artifacts."""
    if seeds is None or not seeds:
        seeds = [0, 1, 2]

    counts = ensure_dataset(data_dir)
    k = len(CLASSES)
    Xall, yall, pall = load_split(data_dir / "TrainSet", CLASSES)
    Xte, yte, pte = load_split(data_dir / "TestSet", CLASSES)

    Xall, yall, pall = balance(Xall, yall, pall, int(np.bincount(yall.numpy()).min()))
    Xte, yte, pte = balance(Xte, yte, pte, int(np.bincount(yte.numpy()).min()))

    runs: list[dict[str, Any]] = []
    t_start = time.time()
    for s in seeds:
        tr, va = stratified_split(yall, 0.2, s)
        t0 = time.time()
        model, hist, bva = _run_seed(s, Xall[tr], yall[tr], Xall[va], yall[va], model_type, epochs, lr)
        probs = predict_probs(model, Xte)
        acc = (probs.argmax(1) == yte).float().mean().item()
        runs.append(
            {
                "seed": s,
                "val_acc": round(bva, 4),
                "test_acc": round(acc, 4),
                "elapsed_sec": round(time.time() - t0, 2),
                "model": model,
                "hist": hist,
                "probs": probs,
            }
        )

    best_run = max(runs, key=lambda r: r["val_acc"])
    accs = np.array([r["test_acc"] for r in runs], dtype=float)
    mean_acc = float(accs.mean())
    std_acc = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0

    best_probs = best_run["probs"]
    pred = best_probs.argmax(1)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(yte.tolist(), pred.tolist()):
        cm[t, p] += 1

    per_class: list[dict[str, Any]] = []
    for i, cls_name in enumerate(CLASSES):
        prec = float(cm[i, i] / max(1, cm[:, i].sum()))
        rec = float(cm[i, i] / max(1, cm[i].sum()))
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class.append(
            {
                "class_name": cls_name,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": int(cm[i].sum()),
            }
        )

    rng = random.Random(7)
    sample_indices: list[int] = []
    yte_list = yte.tolist()
    for c in range(k):
        cls_indices = [i for i in range(len(yte_list)) if yte_list[i] == c]
        sample_indices.extend(rng.sample(cls_indices, min(4, len(cls_indices))))

    samples: list[dict[str, Any]] = []
    test_root = (data_dir / "TestSet").resolve()
    for i in sample_indices:
        rel_path = Path(pte[i]).resolve().relative_to(test_root).as_posix()
        pred_idx = int(pred[i].item())
        true_idx = int(yte_list[i])
        samples.append(
            {
                "image_path": rel_path,
                "predicted": CLASSES[pred_idx],
                "true": CLASSES[true_idx],
                "confidence": round(float(best_probs[i, pred_idx].item()) * 100, 1),
                "correct": pred_idx == true_idx,
            }
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = artifacts_dir / "sports_cnn.pt"
    torch.save(
        {
            "model_type": model_type,
            "classes": CLASSES,
            "state_dict": {k_: v.cpu() for k_, v in best_run["model"].state_dict().items()},
        },
        ckpt_path,
    )

    summary: dict[str, Any] = {
        "model_type": model_type,
        "device": DEVICE,
        "epochs": epochs,
        "lr": lr,
        "classes": CLASSES,
        "dataset_counts": counts,
        "balanced_train_val_total": int(len(Xall)),
        "balanced_test_total": int(len(Xte)),
        "best_seed": best_run["seed"],
        "best_val_acc": best_run["val_acc"],
        "best_test_acc": best_run["test_acc"],
        "mean_test_acc": round(mean_acc, 4),
        "std_test_acc": round(std_acc, 4),
        "chance_acc": round(1.0 / k, 4),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "seed_runs": [
            {
                "seed": r["seed"],
                "val_acc": r["val_acc"],
                "test_acc": r["test_acc"],
                "elapsed_sec": r["elapsed_sec"],
            }
            for r in runs
        ],
        "history": best_run["hist"],
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class,
        "sample_predictions": samples,
    }

    (artifacts_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_saved_model(ckpt_path: Path) -> tuple[nn.Module, str, list[str]]:
    """Load a trained checkpoint from disk."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = payload.get("model_type", "cnn")
    classes = payload.get("classes", CLASSES)
    if model_type == "resnet18":
        if not HAS_TORCHVISION:
            raise RuntimeError("torchvision is required to load ResNet-18 checkpoint.")
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(classes)))
    else:
        model = Net(n_classes=len(classes))
    model.load_state_dict(payload["state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, model_type, classes


@torch.no_grad()
def classify_image_bytes(model: nn.Module, classes: list[str], file_stream: Any) -> dict[str, Any]:
    """Run inference on an uploaded image stream."""
    with Image.open(file_stream) as im:
        rgb = im.convert("RGB").resize((PRE, PRE), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    x_crop = center_crop_tensor(x).to(DEVICE)
    logits = model(norm(x_crop))
    probs = F.softmax(logits, dim=1)[0].cpu()
    ranked = sorted(
        [
            {
                "class_name": classes[i],
                "probability": round(float(probs[i].item()), 4),
                "percent": round(float(probs[i].item()) * 100, 1),
            }
            for i in range(len(classes))
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    return {
        "prediction": ranked[0]["class_name"],
        "confidence_percent": ranked[0]["percent"],
        "probabilities": ranked,
    }
