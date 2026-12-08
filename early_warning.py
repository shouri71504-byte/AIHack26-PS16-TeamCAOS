from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from data_loader import AAMI_CLASSES, CLASS_TO_IDX


@dataclass
class ECGAlert:
    patient_id: str
    beat_index: int
    timestamp_sec: float
    early_warning_score: float
    risk_level: str
    trigger_reason: str
    predicted_class: str
    true_class: Optional[str]
    recent_v_count: int
    recent_s_count: int
    snippet_time_sec: List[float]
    snippet_signal: List[float]
    snippet_beat_offsets_sec: List[float]
    snippet_beat_classes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EarlyWarningEngine:
    """
    Computes a rolling patient-level early-warning score from recent beat probabilities
    and generates structured alerts bundled with ECG waveform snippets.
    """

    def __init__(
        self,
        window_beats: int = 20,
        alert_threshold: float = 55.0,
        cooldown_beats: int = 25,
        v_prob_threshold: float = 0.50,
        s_prob_threshold: float = 0.50,
        f_prob_threshold: float = 0.50,
    ) -> None:
        self.window_beats = max(1, int(window_beats))
        self.alert_threshold = float(alert_threshold)
        self.cooldown_beats = max(0, int(cooldown_beats))
        self.v_prob_threshold = float(v_prob_threshold)
        self.s_prob_threshold = float(s_prob_threshold)
        self.f_prob_threshold = float(f_prob_threshold)

    @staticmethod
    def score_to_risk_level(score: float) -> str:
        if score >= 75.0:
            return "HIGH"
        if score >= 45.0:
            return "MODERATE"
        return "LOW"

    def compute_rolling_scores(self, probs: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Given beat probability array of shape (N_beats, 5) for [N, S, V, F, Q],
        return rolling early-warning scores (0..100) and recent abnormal beat counts.
        """
        n_beats = len(probs)
        scores = np.zeros(n_beats, dtype=np.float32)
        v_counts = np.zeros(n_beats, dtype=np.int32)
        s_counts = np.zeros(n_beats, dtype=np.int32)

        if n_beats == 0:
            return {"scores": scores, "v_counts": v_counts, "s_counts": s_counts}

        idx_s = CLASS_TO_IDX["S"]
        idx_v = CLASS_TO_IDX["V"]
        idx_f = CLASS_TO_IDX["F"]

        p_s = probs[:, idx_s]
        p_v = probs[:, idx_v]
        p_f = probs[:, idx_f]

        # Weighted abnormal burden per beat (V carries highest clinical weight)
        beat_burden = np.clip(1.0 * p_v + 0.65 * p_f + 0.45 * p_s, 0.0, 1.0)
        is_v = (p_v >= self.v_prob_threshold).astype(np.int32)
        is_s = (p_s >= self.s_prob_threshold).astype(np.int32)

        csum_burden = np.concatenate([[0.0], np.cumsum(beat_burden, dtype=np.float64)])
        csum_v = np.concatenate([[0], np.cumsum(is_v, dtype=np.int64)])
        csum_s = np.concatenate([[0], np.cumsum(is_s, dtype=np.int64)])

        for i in range(n_beats):
            start = max(0, i - self.window_beats + 1)
            length = i - start + 1
            avg_burden = (csum_burden[i + 1] - csum_burden[start]) / length
            cnt_v = int(csum_v[i + 1] - csum_v[start])
            cnt_s = int(csum_s[i + 1] - csum_s[start])

            # Boost score when multiple ventricular beats cluster in the recent window
            cluster_boost = min(25.0, cnt_v * 6.0)
            raw_score = avg_burden * 80.0 + cluster_boost
            scores[i] = float(np.clip(raw_score, 0.0, 100.0))
            v_counts[i] = cnt_v
            s_counts[i] = cnt_s

        return {"scores": scores, "v_counts": v_counts, "s_counts": s_counts}

    @staticmethod
    def extract_snippet(
        cleaned_signal: Optional[np.ndarray],
        beat_sample_indices: Optional[np.ndarray],
        pred_classes: List[str],
        center_beat_idx: int,
        fs: float = 360.0,
        context_sec: float = 3.0,
    ) -> Dict[str, Any]:
        """
        Extract an ECG waveform snippet (+/- context_sec around center_beat_idx)
        along with relative beat timestamps and predicted labels inside the snippet.
        """
        if cleaned_signal is None or beat_sample_indices is None or len(cleaned_signal) == 0:
            return {
                "time_sec": [],
                "signal": [],
                "beat_offsets_sec": [],
                "beat_classes": [],
            }

        center_sample = int(beat_sample_indices[center_beat_idx])
        half_win = int(round(context_sec * fs))
        start_sample = max(0, center_sample - half_win)
        end_sample = min(len(cleaned_signal), center_sample + half_win)

        seg = cleaned_signal[start_sample:end_sample].astype(np.float32)
        rel_time = (np.arange(start_sample, end_sample, dtype=np.float32) - center_sample) / fs

        offsets_sec: List[float] = []
        beat_lbls: List[str] = []
        for b_idx, b_sample in enumerate(beat_sample_indices):
            if start_sample <= int(b_sample) < end_sample:
                offsets_sec.append(float((int(b_sample) - center_sample) / fs))
                beat_lbls.append(pred_classes[b_idx])

        return {
            "time_sec": rel_time.tolist(),
            "signal": seg.tolist(),
            "beat_offsets_sec": offsets_sec,
            "beat_classes": beat_lbls,
        }

    def generate_alerts(
        self,
        patient_id: str,
        probs: np.ndarray,
        y_pred: np.ndarray,
        fs: float = 360.0,
        beat_sample_indices: Optional[np.ndarray] = None,
        cleaned_signal: Optional[np.ndarray] = None,
        y_true: Optional[np.ndarray] = None,
        context_sec: float = 3.0,
    ) -> List[ECGAlert]:
        """Generate clinician alerts with ECG waveform snippets for a patient recording."""
        rolling = self.compute_rolling_scores(probs)
        scores = rolling["scores"]
        v_counts = rolling["v_counts"]
        s_counts = rolling["s_counts"]

        pred_names = [AAMI_CLASSES[int(c)] for c in y_pred]
        true_names = [AAMI_CLASSES[int(c)] for c in y_true] if y_true is not None else None

        alerts: List[ECGAlert] = []
        cooldown = 0

        for i in range(len(probs)):
            if cooldown > 0:
                cooldown -= 1
                continue

            score = float(scores[i])
            if score >= self.alert_threshold:
                ts_sec = (
                    float(beat_sample_indices[i]) / fs
                    if beat_sample_indices is not None and i < len(beat_sample_indices)
                    else float(i) * 0.8
                )
                snippet = self.extract_snippet(
                    cleaned_signal=cleaned_signal,
                    beat_sample_indices=beat_sample_indices,
                    pred_classes=pred_names,
                    center_beat_idx=i,
                    fs=fs,
                    context_sec=context_sec,
                )
                reason = (
                    f"EWS={score:.1f} across last {self.window_beats} beats "
                    f"(V={int(v_counts[i])}, S={int(s_counts[i])}, beat={pred_names[i]})"
                )
                alerts.append(
                    ECGAlert(
                        patient_id=patient_id,
                        beat_index=i,
                        timestamp_sec=ts_sec,
                        early_warning_score=round(score, 2),
                        risk_level=self.score_to_risk_level(score),
                        trigger_reason=reason,
                        predicted_class=pred_names[i],
                        true_class=true_names[i] if true_names is not None else None,
                        recent_v_count=int(v_counts[i]),
                        recent_s_count=int(s_counts[i]),
                        snippet_time_sec=snippet["time_sec"],
                        snippet_signal=snippet["signal"],
                        snippet_beat_offsets_sec=snippet["beat_offsets_sec"],
                        snippet_beat_classes=snippet["beat_classes"],
                    )
                )
                cooldown = self.cooldown_beats

        return alerts


if __name__ == "__main__":
    # Quick smoke test on synthetic probabilities + a real MIT-BIH record if available
    from data_loader import get_available_records, load_record
    from preprocessing import clean_ecg_signal

    engine = EarlyWarningEngine(window_beats=20, alert_threshold=55.0, cooldown_beats=25)
    recs = get_available_records("data/mitdb")
    if recs:
        rec_id = recs[0]
        sig, fs, beat_idx, beat_cls = load_record(rec_id, "data/mitdb")
        cleaned = clean_ecg_signal(sig, fs)
        rng = np.random.default_rng(42)
        fake_probs = rng.dirichlet([8.0, 1.0, 1.0, 0.5, 0.5], size=len(beat_idx)).astype(np.float32)
        # Inject a simulated ventricular cluster around beat 120
        if len(beat_idx) > 130:
            fake_probs[115:125] = np.array([0.05, 0.05, 0.85, 0.03, 0.02], dtype=np.float32)
        fake_preds = np.argmax(fake_probs, axis=1)
        alerts = engine.generate_alerts(
            patient_id=rec_id,
            probs=fake_probs,
            y_pred=fake_preds,
            fs=fs,
            beat_sample_indices=beat_idx,
            cleaned_signal=cleaned,
        )
        print(f"Record {rec_id}: generated {len(alerts)} alerts.")
        if alerts:
            a0 = alerts[0]
            print("Sample alert:", a0.timestamp_sec, "s | EWS:", a0.early_warning_score, "| Risk:", a0.risk_level, "| Samples in snippet:", len(a0.snippet_signal))