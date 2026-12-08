import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_loader import AAMI_CLASSES, CLASS_TO_IDX
from model import ECGCnn1D, build_model


def load_split_npz(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    record_ids = data["record_ids"]
    return X, y, record_ids


def compute_class_weights(y: np.ndarray, num_classes: int = 5, power: float = 0.5) -> torch.Tensor:
    """Smoothed inverse-frequency class weights to avoid over-penalizing majority class N."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    inv_freq = (counts.sum() / counts) ** power
    weights = inv_freq / inv_freq.mean()
    return torch.tensor(weights, dtype=torch.float32)


def estimate_false_alerts_per_patient_day(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    record_ids: np.ndarray,
    fs: float = 360.0,
    window_beats: int = 10,
    min_v_in_window: int = 3,
    cooldown_beats: int = 50,
) -> float:
    """
    Estimate false alerts per patient-day on test records.
    An alert triggers when >= min_v_in_window beats in a rolling window of `window_beats`
    are predicted as Ventricular ('V', index 2), with a cooldown to avoid duplicate triggers.
    A triggered alert is counted as 'false' if fewer than min_v_in_window beats in that
    window are actually 'V'.
    """
    v_idx = CLASS_TO_IDX["V"]
    unique_recs = np.unique(record_ids)
    if len(unique_recs) == 0:
        return 0.0

    total_false_alerts = 0
    total_patient_days = 0.0

    for rec in unique_recs:
        mask = record_ids == rec
        yt = y_true[mask]
        yp = y_pred[mask]
        n_beats = len(yp)
        if n_beats == 0:
            continue

        # Each MIT-BIH record is ~30 min (0.5 / 24 day); scale gently if beat count differs
        rec_days = (n_beats / 2200.0) * (0.5 / 24.0)
        total_patient_days += max(rec_days, 1e-4)

        cooldown = 0
        for i in range(n_beats):
            if cooldown > 0:
                cooldown -= 1
                continue
            start = max(0, i - window_beats + 1)
            pred_v = int(np.sum(yp[start : i + 1] == v_idx))
            if pred_v >= min_v_in_window:
                true_v = int(np.sum(yt[start : i + 1] == v_idx))
                if true_v < min_v_in_window:
                    total_false_alerts += 1
                cooldown = cooldown_beats

    return float(total_false_alerts / max(total_patient_days, 1e-6))


@torch.no_grad()
def evaluate_predictions(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, object]:
    model.eval()
    preds_list: List[np.ndarray] = []
    probs_list: List[np.ndarray] = []

    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(xb)
            probs = torch.softmax(logits.float(), dim=1)
        preds_list.append(torch.argmax(probs, dim=1).cpu().numpy())
        probs_list.append(probs.cpu().numpy())

    y_pred = np.concatenate(preds_list, axis=0) if preds_list else np.empty((0,), dtype=np.int64)
    y_probs = np.concatenate(probs_list, axis=0) if probs_list else np.empty((0, len(AAMI_CLASSES)), dtype=np.float32)

    macro_f1 = float(f1_score(y, y_pred, labels=list(range(len(AAMI_CLASSES))), average="macro", zero_division=0))
    per_class_recalls = recall_score(y, y_pred, labels=list(range(len(AAMI_CLASSES))), average=None, zero_division=0)
    v_sensitivity = float(per_class_recalls[CLASS_TO_IDX["V"]])
    false_alerts_day = estimate_false_alerts_per_patient_day(y, y_pred, record_ids)

    return {
        "macro_f1": macro_f1,
        "v_sensitivity": v_sensitivity,
        "false_alerts_per_patient_day": false_alerts_day,
        "y_pred": y_pred,
        "y_probs": y_probs,
    }


@torch.no_grad()
def benchmark_cpu_inference_1h(
    checkpoint_path: str | Path,
    X_sample: np.ndarray,
    beats_per_hour: int = 4400,
    batch_size: int = 256,
) -> float:
    """Measure CPU inference latency for ~1 hour of ECG beats (target: < 60s)."""
    cpu_model, _ = build_model(num_classes=len(AAMI_CLASSES), seq_len=X_sample.shape[-1], device="cpu")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cpu_model.load_state_dict(state["model_state_dict"])
    cpu_model.eval()

    if len(X_sample) == 0:
        return 0.0

    # Tile sample beats up to ~1 hour (~4,400 beats at ~73 bpm)
    repeats = max(1, int(np.ceil(beats_per_hour / len(X_sample))))
    X_1h = np.tile(X_sample, (repeats, 1, 1))[:beats_per_hour]

    # Warmup
    warm = torch.from_numpy(X_1h[: min(batch_size, len(X_1h))])
    _ = cpu_model(warm)

    t0 = time.perf_counter()
    for start in range(0, len(X_1h), batch_size):
        xb = torch.from_numpy(X_1h[start : start + batch_size])
        _ = cpu_model(xb)
    elapsed = time.perf_counter() - t0
    return float(elapsed)


def train_model(
    data_dir: str | Path = "data/processed",
    ckpt_dir: str | Path = "checkpoints",
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, _ = load_split_npz(Path(data_dir) / "train.npz")
    X_val, y_val, rec_val = load_split_npz(Path(data_dir) / "val.npz")
    X_test, y_test, rec_test = load_split_npz(Path(data_dir) / "test.npz")

    model, device = build_model(num_classes=len(AAMI_CLASSES), seq_len=X_train.shape[-1])
    print(f"Training on device: {device} | Train beats: {len(y_train)} | Val beats: {len(y_val)} | Test beats: {len(y_test)}")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        num_workers=0,
    )

    class_weights = compute_class_weights(y_train, num_classes=len(AAMI_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_path / "best_ecg_cnn.pt"

    best_score = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.perf_counter()

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(yb)

        scheduler.step()
        train_loss = running_loss / max(len(y_train), 1)

        val_metrics = evaluate_predictions(model, X_val, y_val, rec_val, device=device)
        val_macro_f1 = float(val_metrics["macro_f1"])
        val_v_sens = float(val_metrics["v_sensitivity"])

        # Selection score balances overall Macro-F1 and Ventricular ('V') sensitivity
        combined_score = 0.6 * val_macro_f1 + 0.4 * val_v_sens
        ep_time = time.perf_counter() - t_ep

        saved_tag = ""
        if combined_score > best_score:
            best_score = combined_score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "seq_len": X_train.shape[-1],
                    "num_classes": len(AAMI_CLASSES),
                    "val_macro_f1": val_macro_f1,
                    "val_v_sensitivity": val_v_sens,
                },
                best_ckpt,
            )
            saved_tag = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_time:.2f}s) | "
            f"loss={train_loss:.4f} | val_macro_f1={val_macro_f1:.4f} | "
            f"val_V_sens={val_v_sens:.4f}{saved_tag}"
        )

    # Load best checkpoint for held-out test evaluation
    best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    test_metrics = evaluate_predictions(model, X_test, y_test, rec_test, device=device)
    cpu_1h_sec = benchmark_cpu_inference_1h(best_ckpt, X_test[:512])

    y_pred_test = test_metrics["y_pred"]
    print("\n=== Held-Out Test Set (DS2 Inter-Patient) Results ===")
    print(f"Macro-F1:                    {test_metrics['macro_f1']:.4f}")
    print(f"Ventricular ('V') Sensitivity: {test_metrics['v_sensitivity']:.4f}")
    print(f"False Alerts / Patient-Day:  {test_metrics['false_alerts_per_patient_day']:.2f}")
    print(f"CPU Inference (1h ECG est.): {cpu_1h_sec:.2f}s (target: < 60.0s)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_test, labels=list(range(len(AAMI_CLASSES))), target_names=AAMI_CLASSES, digits=4, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test, y_pred_test, labels=list(range(len(AAMI_CLASSES)))))

    summary = {
        "best_checkpoint": str(best_ckpt),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_v_sensitivity": float(test_metrics["v_sensitivity"]),
        "false_alerts_per_patient_day": float(test_metrics["false_alerts_per_patient_day"]),
        "cpu_1h_inference_sec": float(cpu_1h_sec),
    }
    with open(ckpt_path / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    train_model(epochs=25, batch_size=256, lr=1e-3)