from datetime import datetime
import io
import time
from typing import Dict, List, Optional
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import AAMI_CLASSES, CLASS_TO_IDX, get_available_records
from early_warning import ECGAlert, EarlyWarningEngine
from gradcam import compute_beat_gradcam
from stream_simulator import ECGStreamSimulator, StreamTick


st.set_page_config(
    page_title=" Remote Cardiac Monitoring",
    layout="wide",
)

# Demo patient & family caregiver contact profiles keyed by MIT-BIH record ID
PATIENT_PROFILES: Dict[str, Dict[str, str]] = {
    "200": {
        "patient_name": "Rameshwar Rao (64M)",
        "patient_phone": "+91-98490-11200",
        "caregiver_name": "Anitha Rao (Spouse)",
        "caregiver_phone": "+91-98490-11201",
        "preferred_lang": "English",
    },
    "100": {
        "patient_name": "Meenakshi Devi (58F)",
        "patient_phone": "+91-98490-11100",
        "caregiver_name": "Karthikeya Sharma (Son)",
        "caregiver_phone": "+91-98490-11101",
        "preferred_lang": "Hinglish",
    },
    "105": {
        "patient_name": "Suresh Babu (71M)",
        "patient_phone": "+91-98490-11105",
        "caregiver_name": "Priya Nair (Daughter)",
        "caregiver_phone": "+91-98490-11106",
        "preferred_lang": "English",
    },
    "213": {
        "patient_name": "Lakshmi Narayana (67M)",
        "patient_phone": "+91-98490-11213",
        "caregiver_name": "Vikram Narayana (Son)",
        "caregiver_phone": "+91-98490-11214",
        "preferred_lang": "Hinglish",
    },
    "221": {
        "patient_name": "Padmaja Reddy (62F)",
        "patient_phone": "+91-98490-11221",
        "caregiver_name": "Harsha Reddy (Spouse)",
        "caregiver_phone": "+91-98490-11222",
        "preferred_lang": "English",
    },
}


def get_patient_profile(patient_id: str) -> Dict[str, str]:
    if patient_id in PATIENT_PROFILES:
        return PATIENT_PROFILES[patient_id]
    return {
        "patient_name": f"Outpatient #{patient_id}",
        "patient_phone": f"+91-98000-00{patient_id[-3:].zfill(3)}",
        "caregiver_name": f"Primary Caregiver (#{patient_id})",
        "caregiver_phone": f"+91-98000-10{patient_id[-3:].zfill(3)}",
        "preferred_lang": "English",
    }


def build_plain_language_message(
    alert: ECGAlert,
    profile: Dict[str, str],
    language: str,
    clinician_note: str = "",
) -> str:
    """Translate technical ECG alert metrics into calm, clear patient & family guidance."""
    p_name = profile["patient_name"].split("(")[0].strip()
    c_name = profile["caregiver_name"].split("(")[0].strip()
    ts_str = f"{alert.timestamp_sec:.1f}s into recording"
    note_line_en = f"\nClinician Note: {clinician_note.strip()}" if clinician_note.strip() else ""
    note_line_hi = f"\nDoctor ka Note: {clinician_note.strip()}" if clinician_note.strip() else ""

    if language == "Hinglish":
        if alert.risk_level == "HIGH":
            action = (
                "Kripya turant baith jayein ya let jayein aur koi bhaari kaam na karein. "
                "Hamari cardiac care team abhi aapko aur aapke family contact ko call kar rahi hai. "
                "Agar chakkar, seene mein dard, ya saans phoolne lage toh turant emergency help lein."
            )
        elif alert.risk_level == "MODERATE":
            action = (
                "Kripya 10-15 minute aaram karein, check karein ki ECG patch skin par achhe se laga hai, "
                "aur agar koi lakshan (chakkar ya ghabrahat) ho toh note karein. Nurse jald hi follow-up call karengi."
            )
        else:
            action = "Abhi koi emergency nahi hai. Aap apni regular routine aur dawaiyan jaari rakhein."

        return (
            f"Namaste {p_name} ji aur {c_name} ji,\n"
            f"Aapke remote heart monitor ne {ts_str} par ek irregular heartbeat pattern notice kiya hai "
            f"(Priority: {alert.risk_level}).\n"
            f"{action}{note_line_hi}\n"
            f"- Remote Cardiac Care Team"
        )

    if alert.risk_level == "HIGH":
        action = (
            "Please sit or lie down immediately and avoid any physical exertion. "
            "Our cardiac care team is calling you and your family contact right now. "
            "If you feel chest pain, dizziness, or shortness of breath, seek urgent medical care immediately."
        )
    elif alert.risk_level == "MODERATE":
        action = (
            "Please rest quietly for 10-15 minutes, ensure your wearable ECG patch is securely attached, "
            "and note any symptoms such as palpitations or lightheadedness. A nurse will follow up with you shortly."
        )
    else:
        action = "No urgent action is needed right now. Please continue your normal rest and prescribed medications."

    return (
        f"Hello {p_name} & {c_name},\n"
        f"Your home cardiac monitor detected an irregular heartbeat episode at {ts_str} "
        f"(Priority: {alert.risk_level}).\n"
        f"{action}{note_line_en}\n"
        f"- Remote Cardiac Care Team"
    )


def build_ecg_figure(
    alert: ECGAlert,
    gradcam_weights: Optional[np.ndarray] = None,
    gradcam_start_sec: float = -0.25,
    gradcam_end_sec: float = 0.45,
) -> Optional[plt.Figure]:
    """Create the Matplotlib figure for an ECG waveform snippet with optional 1D Grad-CAM overlay."""
    if not alert.snippet_time_sec or not alert.snippet_signal:
        return None

    fig, ax = plt.subplots(figsize=(9, 3.4))
    t_arr = np.asarray(alert.snippet_time_sec, dtype=np.float32)
    sig_arr = np.asarray(alert.snippet_signal, dtype=np.float32)

    if gradcam_weights is not None and len(gradcam_weights) > 0:
        beat_t = np.linspace(gradcam_start_sec, gradcam_end_sec, num=len(gradcam_weights), dtype=np.float32)
        cam_on_snippet = np.interp(t_arr, beat_t, gradcam_weights, left=0.0, right=0.0)
        y_min = float(np.min(sig_arr))
        y_max = float(np.max(sig_arr))
        pad = 0.1 * max(y_max - y_min, 1e-3)
        ax.set_ylim(y_min - pad, y_max + pad)

        dt = float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else 1.0 / 360.0
        for idx_t, weight_val in enumerate(cam_on_snippet):
            if weight_val >= 0.35:
                alpha = float(np.clip((weight_val - 0.35) / 0.65 * 0.45, 0.05, 0.45))
                t0 = float(t_arr[idx_t]) - 0.5 * dt
                t1 = float(t_arr[idx_t]) + 0.5 * dt
                ax.axvspan(t0, t1, color="crimson", alpha=alpha, linewidth=0)

        ax.plot([], [], color="crimson", alpha=0.35, linewidth=6, label="1D Grad-CAM Focus")

    ax.plot(t_arr, sig_arr, linewidth=1.1, label="Cleaned ECG")
    ax.axvline(0.0, linestyle="--", linewidth=1.0, alpha=0.8, label="Alert Beat (0s)")

    for offset, cls_name in zip(alert.snippet_beat_offsets_sec, alert.snippet_beat_classes):
        nearest_idx = int(np.argmin(np.abs(t_arr - offset)))
        amp = float(sig_arr[nearest_idx]) if len(sig_arr) > 0 else 0.0
        marker = "^" if cls_name == "V" else "o"
        ax.scatter([offset], [amp], marker=marker, s=45, zorder=4)
        ax.text(offset, amp, f" {cls_name}", fontsize=8, va="bottom")

    ax.set_title(
        f"Patient {alert.patient_id} | t = {alert.timestamp_sec:.1f}s | "
        f"EWS = {alert.early_warning_score:.1f} ({alert.risk_level})"
    )
    ax.set_xlabel("Relative Time (seconds)")
    ax.set_ylabel("Normalized Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def render_ecg_snippet(
    alert: ECGAlert,
    gradcam_weights: Optional[np.ndarray] = None,
    gradcam_start_sec: float = -0.25,
    gradcam_end_sec: float = 0.45,
) -> None:
    """Plot the ECG waveform snippet inside Streamlit."""
    fig = build_ecg_figure(
        alert,
        gradcam_weights=gradcam_weights,
        gradcam_start_sec=gradcam_start_sec,
        gradcam_end_sec=gradcam_end_sec,
    )
    if fig is None:
        st.info("No ECG waveform snippet available for this alert.")
        return
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def generate_clinical_pdf_bytes(
    alert: ECGAlert,
    profile: Dict[str, str],
    status: str,
    clinician_note: str,
    patient_message: str,
    gradcam_weights: Optional[np.ndarray] = None,
    gradcam_start_sec: float = -0.25,
    gradcam_end_sec: float = 0.45,
) -> bytes:
    """Build a 1-page PDF clinical alert report containing metadata, guidance, and the ECG snippet."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("white")

        ax_text = fig.add_axes([0.08, 0.46, 0.84, 0.48])
        ax_text.axis("off")

        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report_lines = [
            "REMOTE CARDIAC MONITORING - CLINICIAN ALERT REPORT",
            "=" * 62,
            f"Generated At:        {generated_at}",
            f"Record / Patient ID: {alert.patient_id}  |  {profile['patient_name']}",
            f"Patient Contact:     {profile['patient_phone']}",
            f"Family Caregiver:    {profile['caregiver_name']} ({profile['caregiver_phone']})",
            f"Verification Status: {status}",
            "-" * 62,
            f"Alert Timestamp:     {alert.timestamp_sec:.1f}s (Beat #{alert.beat_index})",
            f"Early-Warning Score: {alert.early_warning_score:.1f} / 100  ({alert.risk_level} RISK)",
            f"Predicted Beat Type: {alert.predicted_class}   |   Recent V / S Beats: {alert.recent_v_count} / {alert.recent_s_count}",
            f"Trigger Summary:     {alert.trigger_reason}",
            f"Clinician Note:      {clinician_note.strip() or 'Reviewed by remote monitoring team.'}",
            "-" * 62,
            "PATIENT & FAMILY GUIDANCE MESSAGE:",
            patient_message,
        ]
        ax_text.text(
            0.0,
            1.0,
            "\n".join(report_lines),
            va="top",
            ha="left",
            fontsize=9.5,
            family="monospace",
            wrap=True,
        )

        ax_ecg = fig.add_axes([0.08, 0.08, 0.84, 0.34])
        if alert.snippet_time_sec and alert.snippet_signal:
            t_arr = np.asarray(alert.snippet_time_sec, dtype=np.float32)
            sig_arr = np.asarray(alert.snippet_signal, dtype=np.float32)
            if gradcam_weights is not None and len(gradcam_weights) > 0:
                beat_t = np.linspace(gradcam_start_sec, gradcam_end_sec, num=len(gradcam_weights), dtype=np.float32)
                cam_on_snippet = np.interp(t_arr, beat_t, gradcam_weights, left=0.0, right=0.0)
                dt = float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else 1.0 / 360.0
                for idx_t, weight_val in enumerate(cam_on_snippet):
                    if weight_val >= 0.35:
                        alpha = float(np.clip((weight_val - 0.35) / 0.65 * 0.45, 0.05, 0.45))
                        ax_ecg.axvspan(
                            float(t_arr[idx_t]) - 0.5 * dt,
                            float(t_arr[idx_t]) + 0.5 * dt,
                            color="crimson",
                            alpha=alpha,
                            linewidth=0,
                        )
            ax_ecg.plot(t_arr, sig_arr, linewidth=1.0, color="#1f77b4", label="Cleaned ECG")
            ax_ecg.axvline(0.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label="Alert Beat (0s)")
            for offset, cls_name in zip(alert.snippet_beat_offsets_sec, alert.snippet_beat_classes):
                nearest_idx = int(np.argmin(np.abs(t_arr - offset)))
                amp = float(sig_arr[nearest_idx])
                ax_ecg.scatter([offset], [amp], marker="^" if cls_name == "V" else "o", s=30, zorder=4)
                ax_ecg.text(offset, amp, f" {cls_name}", fontsize=7, va="bottom")
            ax_ecg.set_title("ECG Waveform Snippet Around Alert Event", fontsize=10)
            ax_ecg.set_xlabel("Relative Time (seconds)", fontsize=8.5)
            ax_ecg.set_ylabel("Normalized Amplitude", fontsize=8.5)
            ax_ecg.grid(True, alpha=0.25)
            ax_ecg.legend(loc="upper right", fontsize=7.5)
        else:
            ax_ecg.text(0.5, 0.5, "No ECG waveform snippet available.", ha="center", va="center")
            ax_ecg.axis("off")

        pdf.savefig(fig)
        plt.close(fig)

    buf.seek(0)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def get_simulator(
    patient_id: str,
    window_beats: int,
    alert_threshold: float,
    cooldown_beats: int,
) -> ECGStreamSimulator:
    return ECGStreamSimulator(
        patient_id=patient_id,
        data_dir="data/mitdb",
        checkpoint_path="checkpoints/best_ecg_cnn.pt",
        window_beats=window_beats,
        alert_threshold=alert_threshold,
        cooldown_beats=cooldown_beats,
        device="cpu",
    )


def evaluate_cohort_summary(
    patient_ids: List[str],
    window_beats: int,
    alert_threshold: float,
    cooldown_beats: int,
) -> tuple[pd.DataFrame, Dict[str, List[ECGAlert]]]:
    """Compute summary EWS and alerts across a cohort of patients."""
    rows: List[Dict[str, object]] = []
    alerts_by_patient: Dict[str, List[ECGAlert]] = {}
    ew_engine = EarlyWarningEngine(
        window_beats=window_beats,
        alert_threshold=alert_threshold,
        cooldown_beats=cooldown_beats,
    )

    for pid in patient_ids:
        sim = get_simulator(pid, window_beats, alert_threshold, cooldown_beats)
        probs, preds = sim.predict_all_beats()
        rolling = ew_engine.compute_rolling_scores(probs)
        latest_score = float(rolling["scores"][-1]) if len(rolling["scores"]) > 0 else 0.0
        max_score = float(np.max(rolling["scores"])) if len(rolling["scores"]) > 0 else 0.0
        risk = ew_engine.score_to_risk_level(latest_score)

        p_alerts = ew_engine.generate_alerts(
            patient_id=pid,
            probs=probs,
            y_pred=preds,
            fs=sim.fs,
            beat_sample_indices=sim.beat_indices,
            cleaned_signal=sim.cleaned_signal,
            y_true=sim.y_true,
        )
        alerts_by_patient[pid] = p_alerts

        class_counts = {c: int(np.sum(preds == i)) for i, c in enumerate(AAMI_CLASSES)}
        rows.append(
            {
                "Patient": pid,
                "Name": get_patient_profile(pid)["patient_name"],
                "Latest EWS": round(latest_score, 1),
                "Peak EWS": round(max_score, 1),
                "Risk": risk,
                "Alerts": len(p_alerts),
                "Beats": len(preds),
                **class_counts,
            }
        )

    return pd.DataFrame(rows), alerts_by_patient


def main() -> None:
    st.title("Remote Cardiac Monitoring & Arrhythmia Early Warning")
    st.caption(
        "Inter-patient 1D-CNN beat classification, rolling early-warning scoring, "
        "clinician verification & family alert delivery, and live stream replay."
    )

    if "alert_decisions" not in st.session_state:
        st.session_state["alert_decisions"] = {}
    if "dispatch_log" not in st.session_state:
        st.session_state["dispatch_log"] = []

    available_records = get_available_records("data/mitdb")
    if not available_records:
        st.error("No MIT-BIH records found in `data/mitdb`. Please verify your dataset path.")
        return

    default_cohort = [r for r in ["200", "100", "105", "213", "221"] if r in available_records]
    if not default_cohort:
        default_cohort = available_records[: min(5, len(available_records))]

    with st.sidebar:
        st.header("Monitoring Controls")
        cohort = st.multiselect(
            "Monitored Patients (Records)",
            options=available_records,
            default=default_cohort,
        )
        window_beats = st.slider("Rolling Window (beats)", min_value=5, max_value=50, value=20, step=5)
        alert_threshold = st.slider("Alert EWS Threshold", min_value=20.0, max_value=90.0, value=55.0, step=5.0)
        cooldown_beats = st.slider("Alert Cooldown (beats)", min_value=5, max_value=100, value=25, step=5)

    if not cohort:
        st.warning("Select at least one patient record in the sidebar.")
        return

    summary_df, alerts_by_patient = evaluate_cohort_summary(
        cohort, window_beats, alert_threshold, cooldown_beats
    )

    tab_overview, tab_alerts, tab_stream = st.tabs(
        ["Multi-Patient Overview", "Alert & ECG Snippet Review", "Live Stream Simulator"]
    )

    with tab_overview:
        high_risk_n = int((summary_df["Risk"] == "HIGH").sum())
        mod_risk_n = int((summary_df["Risk"] == "MODERATE").sum())
        total_alerts_n = int(summary_df["Alerts"].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Monitored Patients", len(summary_df))
        c2.metric("High Risk Patients", high_risk_n)
        c3.metric("Moderate Risk Patients", mod_risk_n)
        c4.metric("Total Alerts", total_alerts_n)

        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with tab_alerts:
        selected_patient = st.selectbox("Select Patient for Alert Review", options=cohort, key="alert_patient")
        patient_alerts = alerts_by_patient.get(selected_patient, [])
        profile = get_patient_profile(selected_patient)

        if not patient_alerts:
            st.success(f"No alerts triggered for patient {selected_patient} at threshold {alert_threshold}.")
        else:
            options = [
                f"#{idx + 1} | t={a.timestamp_sec:.1f}s | EWS={a.early_warning_score:.1f} ({a.risk_level}) | Pred={a.predicted_class}"
                for idx, a in enumerate(patient_alerts)
            ]
            chosen_label = st.selectbox("Select Alert Event", options=options)
            chosen_idx = options.index(chosen_label)
            chosen_alert = patient_alerts[chosen_idx]

            alert_key = f"{selected_patient}_{chosen_alert.beat_index}_{int(chosen_alert.timestamp_sec * 10)}"
            current_status = st.session_state["alert_decisions"].get(alert_key, "PENDING CLINICIAN REVIEW")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Early-Warning Score", f"{chosen_alert.early_warning_score:.1f}")
            m2.metric("Risk Level", chosen_alert.risk_level)
            m3.metric("Predicted Beat", chosen_alert.predicted_class)
            m4.metric("Recent V / S Beats", f"{chosen_alert.recent_v_count} / {chosen_alert.recent_s_count}")

            st.write(f"**Trigger Reason:** {chosen_alert.trigger_reason}")
            if chosen_alert.true_class is not None:
                st.caption(f"Reference MIT-BIH annotation at alert beat: {chosen_alert.true_class}")

            show_gradcam = st.checkbox("Show 1D Grad-CAM Heatmap on Alert Beat", value=False)
            cam_weights: Optional[np.ndarray] = None
            sim_selected = get_simulator(selected_patient, window_beats, alert_threshold, cooldown_beats)

            if show_gradcam and 0 <= chosen_alert.beat_index < len(sim_selected.X_beats):
                target_cls_idx = CLASS_TO_IDX.get(chosen_alert.predicted_class)
                beat_win = sim_selected.X_beats[chosen_alert.beat_index]
                cam_weights = compute_beat_gradcam(sim_selected.model, beat_win, target_class=target_cls_idx)

            render_ecg_snippet(
                chosen_alert,
                gradcam_weights=cam_weights,
                gradcam_start_sec=-sim_selected.pre_sec,
                gradcam_end_sec=sim_selected.post_sec,
            )

            st.divider()
            st.subheader("Clinician Verification & Patient/Family Alert Delivery")

            col_prof, col_msg = st.columns([1, 1.4])
            with col_prof:
                st.markdown("**Patient & Caregiver Contact Profile**")
                st.write(f"**Patient:** {profile['patient_name']}")
                st.write(f"**Patient Phone / WhatsApp:** `{profile['patient_phone']}`")
                st.write(f"**Family Caregiver:** {profile['caregiver_name']}")
                st.write(f"**Caregiver Phone / WhatsApp:** `{profile['caregiver_phone']}`")
                st.write(f"**Verification Status:** `{current_status}`")

                lang_choice = st.radio(
                    "Message Language",
                    options=["English", "Hinglish"],
                    index=0 if profile["preferred_lang"] == "English" else 1,
                    horizontal=True,
                    key=f"lang_{alert_key}",
                )
                clinician_note = st.text_input(
                    "Clinician Note (optional)",
                    placeholder="e.g., Frequent PVCs noted; advise rest and nurse callback.",
                    key=f"note_{alert_key}",
                )

            with col_msg:
                st.markdown("**Plain-Language Patient & Family Notification Preview**")
                default_msg = build_plain_language_message(
                    chosen_alert, profile, language=lang_choice, clinician_note=clinician_note
                )
                edited_msg = st.text_area(
                    "Editable SMS / WhatsApp Message",
                    value=default_msg,
                    height=155,
                    key=f"msg_{alert_key}",
                )

                channel = st.multiselect(
                    "Delivery Channels",
                    options=["Patient SMS/WhatsApp", "Family Caregiver SMS/WhatsApp", "Nurse Callback Queue"],
                    default=["Patient SMS/WhatsApp", "Family Caregiver SMS/WhatsApp"],
                    key=f"chan_{alert_key}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("Approve & Notify Family", type="primary", key=f"approve_{alert_key}"):
                    st.session_state["alert_decisions"][alert_key] = "APPROVED & NOTIFIED"
                    st.session_state["dispatch_log"].append(
                        {
                            "Sent At": datetime.now().strftime("%H:%M:%S"),
                            "Patient ID": selected_patient,
                            "Patient": profile["patient_name"],
                            "Caregiver": profile["caregiver_name"],
                            "Risk": chosen_alert.risk_level,
                            "EWS": chosen_alert.early_warning_score,
                            "Channels": ", ".join(channel) if channel else "Logged Only",
                            "Note": clinician_note.strip() or "-",
                        }
                    )
                    st.success(
                        f"Verified & dispatched alert to {profile['patient_name']} and {profile['caregiver_name']}."
                    )

                if b2.button("Dismiss as Artifact", key=f"dismiss_{alert_key}"):
                    st.session_state["alert_decisions"][alert_key] = "DISMISSED (ARTIFACT)"
                    st.info("Alert marked as artifact/noise. No patient notification sent.")

                if b3.button("Reset Status", key=f"reset_{alert_key}"):
                    st.session_state["alert_decisions"][alert_key] = "PENDING CLINICIAN REVIEW"

                pdf_bytes = generate_clinical_pdf_bytes(
                    alert=chosen_alert,
                    profile=profile,
                    status=st.session_state["alert_decisions"].get(alert_key, "PENDING CLINICIAN REVIEW"),
                    clinician_note=clinician_note,
                    patient_message=edited_msg,
                    gradcam_weights=cam_weights,
                    gradcam_start_sec=-sim_selected.pre_sec,
                    gradcam_end_sec=sim_selected.post_sec,
                )
                txt_summary = (
                    f"Patient: {profile['patient_name']} (Record {selected_patient})\n"
                    f"Caregiver: {profile['caregiver_name']} ({profile['caregiver_phone']})\n"
                    f"Timestamp: {chosen_alert.timestamp_sec:.1f}s | EWS: {chosen_alert.early_warning_score:.1f} ({chosen_alert.risk_level})\n"
                    f"Trigger: {chosen_alert.trigger_reason}\n"
                    f"Status: {st.session_state['alert_decisions'].get(alert_key, 'PENDING CLINICIAN REVIEW')}\n\n"
                    f"{edited_msg}\n"
                )

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    label="Download 1-Page PDF Report (with ECG)",
                    data=pdf_bytes,
                    file_name=f"alert_report_patient_{selected_patient}_t{int(chosen_alert.timestamp_sec)}s.pdf",
                    mime="application/pdf",
                    key=f"pdf_{alert_key}",
                )
                dl2.download_button(
                    label="Download Plain-Text Summary (.txt)",
                    data=txt_summary,
                    file_name=f"alert_summary_patient_{selected_patient}_t{int(chosen_alert.timestamp_sec)}s.txt",
                    mime="text/plain",
                    key=f"txt_{alert_key}",
                )

            if st.session_state["dispatch_log"]:
                st.markdown("**Dispatched Patient & Family Notifications Log**")
                st.dataframe(
                    pd.DataFrame(st.session_state["dispatch_log"]),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_stream:
        col_left, col_right = st.columns([1, 2])
        with col_left:
            stream_pid = st.selectbox("Stream Patient Record", options=cohort, key="stream_patient")
            speed = st.select_slider("Playback Speed", options=[5.0, 10.0, 25.0, 50.0, 100.0, 500.0], value=50.0)
            max_beats = st.slider("Beats to Stream", min_value=100, max_value=1500, value=400, step=100)
            run_stream = st.button("Start Live Stream Simulation", type="primary")

        with col_right:
            status_box = st.empty()
            chart_box = st.empty()
            live_alerts_box = st.container()

        if run_stream:
            sim = get_simulator(stream_pid, window_beats, alert_threshold, cooldown_beats)
            ews_history: List[float] = []
            time_history: List[float] = []
            collected_alerts: List[ECGAlert] = []
            last_tick: StreamTick | None = None

            for tick in sim.stream_beats(speed_multiplier=speed, max_beats=max_beats, sleep_fn=time.sleep):
                last_tick = tick
                ews_history.append(tick.early_warning_score)
                time_history.append(tick.timestamp_sec)
                if tick.new_alerts:
                    collected_alerts.extend(tick.new_alerts)

                status_box.info(
                    f"Patient **{tick.patient_id}** | Beat {tick.step}/{max_beats} "
                    f"(@ {tick.timestamp_sec:.1f}s) | Pred: **{tick.predicted_class}** | "
                    f"EWS: **{tick.early_warning_score:.1f}** ({tick.risk_level}) | "
                    f"Alerts: **{len(collected_alerts)}**"
                )
                chart_df = pd.DataFrame({"Time (s)": time_history, "EWS": ews_history}).set_index("Time (s)")
                chart_box.line_chart(chart_df, height=220)

            with live_alerts_box:
                st.subheader(f"Stream Alerts Emitted ({len(collected_alerts)})")
                if collected_alerts:
                    for al in collected_alerts[-3:]:
                        st.warning(f"t={al.timestamp_sec:.1f}s | EWS={al.early_warning_score:.1f} ({al.risk_level}) | {al.trigger_reason}")
                        render_ecg_snippet(al)
                elif last_tick is not None:
                    st.caption("Stream finished with no new alerts above the current threshold.")


if __name__ == "__main__":
    main()