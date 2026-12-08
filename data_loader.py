from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import wfdb

AAMI_CLASSES: List[str] = ["N", "S", "V", "F", "Q"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(AAMI_CLASSES)}

# Standard inter-patient MIT-BIH split (DS1 for training/validation, DS2 for testing)
DS1_RECORDS: List[str] = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_RECORDS: List[str] = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

# Standard AAMI EC57 annotation mapping
ANNOTATION_TO_AAMI: Dict[str, str] = {
    # N: Normal, Left/Right bundle branch block, Nodal/Atrial escape
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    # S: Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    # V: Ventricular ectopic beats
    "V": "V",
    "E": "V",
    # F: Fusion of ventricular and normal beat
    "F": "F",
    # Q: Unclassifiable / paced beats
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}


def get_available_records(data_dir: str | Path = "data/mitdb") -> List[str]:
    """Return sorted record IDs that have .hea, .dat, and .atr files locally."""
    mitdb_path = Path(data_dir)
    if not mitdb_path.exists():
        raise FileNotFoundError(f"MIT-BIH directory not found: {mitdb_path.resolve()}")

    records: List[str] = []
    for hea_file in sorted(mitdb_path.glob("*.hea")):
        rec_id = hea_file.stem
        if (mitdb_path / f"{rec_id}.dat").exists() and (mitdb_path / f"{rec_id}.atr").exists():
            records.append(rec_id)
    return records


def get_inter_patient_splits(
    data_dir: str | Path = "data/mitdb",
    val_size: int = 4,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Split available records strictly by record/patient ID with zero leakage.
    DS2 is held out as the test set; remaining records are split into train and val.
    """
    available = set(get_available_records(data_dir))
    test_records = [r for r in DS2_RECORDS if r in available]

    remaining = sorted(r for r in available if r not in set(test_records))
    rng = np.random.default_rng(seed)
    shuffled = list(remaining)
    rng.shuffle(shuffled)

    val_count = min(val_size, max(1, len(shuffled) // 5)) if len(shuffled) > 1 else 0
    val_records = sorted(shuffled[:val_count])
    train_records = sorted(shuffled[val_count:])

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def load_record(record_id: str, data_dir: str | Path = "data/mitdb") -> Tuple[np.ndarray, float, np.ndarray, List[str]]:
    """
    Load a single MIT-BIH record's first ECG channel, sampling rate,
    beat sample indices, and mapped AAMI class labels.
    """
    rec_prefix = str(Path(data_dir) / record_id)
    record = wfdb.rdrecord(rec_prefix)
    ann = wfdb.rdann(rec_prefix, "atr")

    # Use primary channel (typically MLII) as 1D signal
    signal = record.p_signal[:, 0].astype(np.float32)
    fs = float(record.fs)

    beat_indices: List[int] = []
    beat_classes: List[str] = []

    for sample_idx, symbol in zip(ann.sample, ann.symbol):
        aami_cls = ANNOTATION_TO_AAMI.get(symbol)
        if aami_cls is not None:
            beat_indices.append(int(sample_idx))
            beat_classes.append(aami_cls)

    return signal, fs, np.asarray(beat_indices, dtype=np.int64), beat_classes


def summarize_dataset(data_dir: str | Path = "data/mitdb") -> pd.DataFrame:
    """Build a per-record summary table of beat counts across AAMI classes."""
    rows = []
    for rec_id in get_available_records(data_dir):
        _, fs, _, classes = load_record(rec_id, data_dir=data_dir)
        counts = {c: classes.count(c) for c in AAMI_CLASSES}
        rows.append({
            "record_id": rec_id,
            "fs": fs,
            "total_beats": len(classes),
            **counts,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    splits = get_inter_patient_splits("data/mitdb")
    print("Train records:", len(splits["train"]), splits["train"])
    print("Val records:  ", len(splits["val"]), splits["val"])
    print("Test records: ", len(splits["test"]), splits["test"])

    df = summarize_dataset("data/mitdb")
    print("\nTotal available records:", len(df))
    print("Class totals across dataset:")
    print(df[AAMI_CLASSES].sum())