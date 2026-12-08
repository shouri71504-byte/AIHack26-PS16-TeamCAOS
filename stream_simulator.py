import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np
import torch

from data_loader import AAMI_CLASSES, load_record
from early_warning import ECGAlert, EarlyWarningEngine
from model import ECGCnn1D, build_model
from preprocessing import clean_ecg_signal, extract_beat_windows


@dataclass
class StreamTick:
    patient_id: str
    step: int
    beat_index: int
    timestamp_sec: float
    predicted_class: str
    true_class: str
    class_probs: Dict[str, float]
    early_warning_score: float
    risk_level: str
    new_alerts: List[ECGAlert]


def load_trained_model(
    checkpoint_path: str | Path = "checkpoints/best_ecg_cnn.pt",
    seq_len: int = 252,
    device: str | torch.device = "cpu",
) -> Tuple[ECGCnn1D, torch.device]:
    """Load the trained 1D-CNN checkpoint onto the requested device (default 'cpu' for low-latency monitoring)."""
    model, dev = build_model(num_classes=len(AAMI_CLASSES), seq_len=seq_len, device=device)
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.exists():
        state = torch.load(ckpt_file, map_location=dev, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, dev


class ECGStreamSimulator:
    """
    Replays a recorded MIT-BIH ECG signal as a live stream, classifies beats,
    updates the rolling early-warning score, and emits alerts in real time.
    """

    def __init__(
        self,
        patient_id: str,
        data_dir: str | Path = "data/mitdb",
        checkpoint_path: str | Path = "checkpoints/best_ecg_cnn.pt",
        pre_sec: float = 0.25,
        post_sec: float = 0.45,
        window_beats: int = 20,
        alert_threshold: float = 55.0,
        cooldown_beats: int = 25,
        device: str = "cpu",
    ) -> None:
        self.patient_id = patient_id
        self.data_dir = Path(data_dir)
        self.pre_sec = pre_sec
        self.post_sec = post_sec

        self.raw_signal, self.fs, beat_indices, beat_classes = load_record(patient_id, data_dir=self.data_dir)
        self.cleaned_signal = clean_ecg_signal(self.raw_signal, self.fs)

        # Keep beat indices and true classes that form valid windows inside the signal
        pre_samples = int(round(self.pre_sec * self.fs))
        post_samples = int(round(self.post_sec * self.fs))
        valid_mask = (beat_indices - pre_samples >= 0) & (beat_indices + post_samples <= len(self.cleaned_signal))
        self.beat_indices = beat_indices[valid_mask]
        self.true_classes = [c for c, keep in zip(beat_classes, valid_mask) if keep]

        self.X_beats, self.y_true = extract_beat_windows(
            self.cleaned_signal,
            self.fs,
            self.beat_indices,
            self.true_classes,
            pre_sec=self.pre_sec,
            post_sec=self.post_sec,
        )

        seq_len = self.X_beats.shape[-1] if len(self.X_beats) > 0 else int(round((pre_sec + post_sec) * self.fs))
        self.model, self.device = load_trained_model(
            checkpoint_path=checkpoint_path,
            seq_len=seq_len,
            device=device,
        )
        self.ew_engine = EarlyWarningEngine(
            window_beats=window_beats,
            alert_threshold=alert_threshold,
            cooldown_beats=cooldown_beats,
        )

    @torch.no_grad()
    def predict_all_beats(self, batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference across all valid beats in the recording and return (probs, y_pred)."""
        if len(self.X_beats) == 0:
            return np.empty((0, len(AAMI_CLASSES)), dtype=np.float32), np.empty((0,), dtype=np.int64)

        probs_list: List[np.ndarray] = []
        for start in range(0, len(self.X_beats), batch_size):
            xb = torch.from_numpy(self.X_beats[start : start + batch_size]).to(self.device)
            logits = self.model(xb)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            probs_list.append(probs)

        all_probs = np.concatenate(probs_list, axis=0)
        all_preds = np.argmax(all_probs, axis=1)
        return all_probs, all_preds

    def stream_beats(
        self,
        speed_multiplier: float = 20.0,
        max_beats: Optional[int] = None,
        sleep_fn: Any = time.sleep,
    ) -> Iterator[StreamTick]:
        """
        Yield StreamTick events sequentially as beats arrive, sleeping according to
        inter-beat interval divided by speed_multiplier (e.g., 20.0 = 20x faster than real time).
        """
        probs, preds = self.predict_all_beats()
        n_total = len(preds) if max_beats is None else min(len(preds), int(max_beats))
        if n_total == 0:
            return

        rolling = self.ew_engine.compute_rolling_scores(probs[:n_total])
        scores = rolling["scores"]
        v_counts = rolling["v_counts"]
        s_counts = rolling["s_counts"]

        cooldown = 0
        prev_sample = int(self.beat_indices[0])

        for i in range(n_total):
            curr_sample = int(self.beat_indices[i])
            if i > 0 and speed_multiplier > 0 and sleep_fn is not None:
                dt_real = max(0.0, (curr_sample - prev_sample) / self.fs)
                dt_sim = dt_real / speed_multiplier
                if dt_sim > 0.001:
                    sleep_fn(min(dt_sim, 1.0))
            prev_sample = curr_sample

            pred_idx = int(preds[i])
            pred_cls = AAMI_CLASSES[pred_idx]
            true_cls = AAMI_CLASSES[int(self.y_true[i])]
            ts_sec = float(curr_sample) / self.fs
            score = float(scores[i])
            risk = self.ew_engine.score_to_risk_level(score)

            new_alerts: List[ECGAlert] = []
            if cooldown > 0:
                cooldown -= 1
            elif score >= self.ew_engine.alert_threshold:
                snippet = self.ew_engine.extract_snippet(
                    cleaned_signal=self.cleaned_signal,
                    beat_sample_indices=self.beat_indices[: n_total],
                    pred_classes=[AAMI_CLASSES[int(c)] for c in preds[:n_total]],
                    center_beat_idx=i,
                    fs=self.fs,
                    context_sec=3.0,
                )
                reason = (
                    f"[LIVE STREAM] EWS={score:.1f} over last {self.ew_engine.window_beats} beats "
                    f"(V={int(v_counts[i])}, S={int(s_counts[i])}, beat={pred_cls})"
                )
                new_alerts.append(
                    ECGAlert(
                        patient_id=self.patient_id,
                        beat_index=i,
                        timestamp_sec=ts_sec,
                        early_warning_score=round(score, 2),
                        risk_level=risk,
                        trigger_reason=reason,
                        predicted_class=pred_cls,
                        true_class=true_cls,
                        recent_v_count=int(v_counts[i]),
                        recent_s_count=int(s_counts[i]),
                        snippet_time_sec=snippet["time_sec"],
                        snippet_signal=snippet["signal"],
                        snippet_beat_offsets_sec=snippet["beat_offsets_sec"],
                        snippet_beat_classes=snippet["beat_classes"],
                    )
                )
                cooldown = self.ew_engine.cooldown_beats

            prob_map = {cls: round(float(probs[i, c_idx]), 4) for c_idx, cls in enumerate(AAMI_CLASSES)}
            yield StreamTick(
                patient_id=self.patient_id,
                step=i + 1,
                beat_index=i,
                timestamp_sec=ts_sec,
                predicted_class=pred_cls,
                true_class=true_cls,
                class_probs=prob_map,
                early_warning_score=round(score, 2),
                risk_level=risk,
                new_alerts=new_alerts,
            )


if __name__ == "__main__":
    from data_loader import get_available_records

    recs = get_available_records("data/mitdb")
    if recs:
        # Pick record 200 or first available (200 has rich ventricular activity in MIT-BIH)
        sample_rec = "200" if "200" in recs else recs[0]
        sim = ECGStreamSimulator(patient_id=sample_rec, device="cpu")
        t0 = time.perf_counter()
        emitted_alerts: List[ECGAlert] = []
        last_tick: Optional[StreamTick] = None

        for tick in sim.stream_beats(speed_multiplier=500.0, max_beats=600):
            last_tick = tick
            emitted_alerts.extend(tick.new_alerts)

        elapsed = time.perf_counter() - t0
        print(f"Streamed 600 beats of record {sample_rec} in {elapsed:.2f}s | Alerts emitted: {len(emitted_alerts)}")
        if last_tick:
            print(f"Final tick @ {last_tick.timestamp_sec:.1f}s: class={last_tick.predicted_class}, EWS={last_tick.early_warning_score}, risk={last_tick.risk_level}")