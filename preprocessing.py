import time
from pathlib import Path
from typing import Dict, List, Tuple
import neurokit2 as nk
import numpy as np
from scipy.signal import butter, filtfilt

from data_loader import CLASS_TO_IDX, get_inter_patient_splits, load_record


def _scipy_fallback_clean(signal: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase highpass (0.5 Hz) + lowpass (40 Hz) fallback filter."""
    nyq = 0.5 * fs
    low_cut = min(0.5 / nyq, 0.4)
    high_cut = min(40.0 / nyq, 0.95)
    b_hp, a_hp = butter(3, low_cut, btype="high")
    hp = filtfilt(b_hp, a_hp, signal)
    b_lp, a_lp = butter(4, high_cut, btype="low")
    return filtfilt(b_lp, a_lp, hp).astype(np.float32)


def clean_ecg_signal(signal: np.ndarray, fs: float) -> np.ndarray:
    """Remove baseline wander and high-frequency noise from a 1D ECG signal."""
    sig = np.asarray(signal, dtype=np.float32)
    try:
        cleaned = nk.ecg_clean(sig, sampling_rate=int(round(fs)), method="neurokit")
        cleaned = np.asarray(cleaned, dtype=np.float32)
        if np.isnan(cleaned).any() or np.isinf(cleaned).any():
            return _scipy_fallback_clean(sig, fs)
        return cleaned
    except Exception:
        return _scipy_fallback_clean(sig, fs)


def extract_beat_windows(
    cleaned_signal: np.ndarray,
    fs: float,
    beat_indices: np.ndarray,
    beat_classes: List[str],
    pre_sec: float = 0.25,
    post_sec: float = 0.45,
    normalize_per_beat: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slice fixed-length beat windows around beat_indices and map labels to 0..4.
    Returns X of shape (N_beats, 1, win_len) and y of shape (N_beats,).
    """
    pre_samples = int(round(pre_sec * fs))
    post_samples = int(round(post_sec * fs))
    win_len = pre_samples + post_samples
    n_samples = len(cleaned_signal)

    windows: List[np.ndarray] = []
    labels: List[int] = []

    for idx, cls in zip(beat_indices, beat_classes):
        if cls not in CLASS_TO_IDX:
            continue
        start = int(idx) - pre_samples
        end = int(idx) + post_samples
        if start < 0 or end > n_samples:
            continue

        seg = cleaned_signal[start:end].astype(np.float32)
        if normalize_per_beat:
            mean = float(np.mean(seg))
            std = float(np.std(seg))
            seg = (seg - mean) / (std + 1e-6)

        windows.append(seg)
        labels.append(CLASS_TO_IDX[cls])

    if not windows:
        return np.empty((0, 1, win_len), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X = np.stack(windows, axis=0)[:, np.newaxis, :].astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def process_records(
    record_ids: List[str],
    data_dir: str | Path = "data/mitdb",
    pre_sec: float = 0.25,
    post_sec: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Process a list of records and return stacked X, y, and per-beat record_ids."""
    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_rec: List[str] = []

    for rec_id in record_ids:
        signal, fs, beat_indices, beat_classes = load_record(rec_id, data_dir=data_dir)
        cleaned = clean_ecg_signal(signal, fs)
        X_rec, y_rec = extract_beat_windows(
            cleaned, fs, beat_indices, beat_classes, pre_sec=pre_sec, post_sec=post_sec
        )
        if len(y_rec) > 0:
            all_X.append(X_rec)
            all_y.append(y_rec)
            all_rec.extend([rec_id] * len(y_rec))

    if not all_X:
        win_len = int(round((pre_sec + post_sec) * 360))
        return (
            np.empty((0, 1, win_len), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype="<U16"),
        )

    return (
        np.concatenate(all_X, axis=0),
        np.concatenate(all_y, axis=0),
        np.asarray(all_rec),
    )


def preprocess_and_cache(
    data_dir: str | Path = "data/mitdb",
    out_dir: str | Path = "data/processed",
    pre_sec: float = 0.25,
    post_sec: float = 0.45,
) -> Dict[str, Path]:
    """Preprocess train/val/test splits and save compressed .npz caches."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits = get_inter_patient_splits(data_dir=data_dir)
    saved_files: Dict[str, Path] = {}

    for split_name, rec_ids in splits.items():
        t0 = time.perf_counter()
        X, y, recs = process_records(rec_ids, data_dir=data_dir, pre_sec=pre_sec, post_sec=post_sec)
        elapsed = time.perf_counter() - t0
        file_path = out_path / f"{split_name}.npz"
        np.savez_compressed(file_path, X=X, y=y, record_ids=recs)
        saved_files[split_name] = file_path
        print(f"[{split_name:5s}] beats={len(y):6d} | shape={X.shape} | time={elapsed:.2f}s -> {file_path}")

    return saved_files


def benchmark_one_hour_cpu(
    record_ids: List[str],
    data_dir: str | Path = "data/mitdb",
    pre_sec: float = 0.25,
    post_sec: float = 0.45,
) -> float:
    """
    Estimate total wall-clock time to clean and segment 1 hour (3600s) of ECG on CPU.
    Each MIT-BIH record is ~30 minutes (1800s), so two records equal ~1 hour.
    """
    pairs = record_ids[:2] if len(record_ids) >= 2 else record_ids
    total_sec_processed = 0.0
    t0 = time.perf_counter()

    for rec_id in pairs:
        signal, fs, beat_indices, beat_classes = load_record(rec_id, data_dir=data_dir)
        cleaned = clean_ecg_signal(signal, fs)
        extract_beat_windows(cleaned, fs, beat_indices, beat_classes, pre_sec=pre_sec, post_sec=post_sec)
        total_sec_processed += len(signal) / fs

    elapsed = time.perf_counter() - t0
    est_1h_sec = elapsed * (3600.0 / max(total_sec_processed, 1e-6))
    print(f"Processed {total_sec_processed:.1f}s of ECG in {elapsed:.2f}s -> Estimated 1h ECG time: {est_1h_sec:.2f}s (target: < 60.0s)")
    return est_1h_sec


if __name__ == "__main__":
    splits = get_inter_patient_splits("data/mitdb")
    benchmark_one_hour_cpu(splits["test"], data_dir="data/mitdb")
    preprocess_and_cache(data_dir="data/mitdb", out_dir="data/processed")