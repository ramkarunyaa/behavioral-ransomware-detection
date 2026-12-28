"""Interactive Streamlit SOC Dashboard for Behavioral Ransomware Detection & Automated Containment."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psutil
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from ml.predict import score_feature_vector
from monitor.containment import restore_sandbox_permissions, resume_process, terminate_process
from monitor.simulator import PROFILES, seed_sandbox

st.set_page_config(
    page_title="Behavioral Ransomware Detection & Auto-Containment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        border-left: 5px solid #38bdf8;
        margin-bottom: 1rem;
    }
    .hero-card h2 { margin: 0 0 0.2rem 0; font-size: 1.45rem; color: #f8fafc; }
    .hero-card p { margin: 0; font-size: 0.9rem; color: #cbd5e1; }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .pill-ok { background: #14532d; color: #86efac; }
    .pill-bad { background: #7f1d1d; color: #fca5a5; }
    .pill-warn { background: #78350f; color: #fcd34d; }
    </style>
    """,
    unsafe_allow_html=True,
)

MONITOR_PID_FILE = config.LOGS_DIR / ".monitor.pid"


def read_jsonl(path: Path, limit: int = 300) -> List[Dict]:
    if not path.exists():
        return []
    rows: List[Dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return list(reversed(rows))


def fmt_ts(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")


def get_running_monitor_pid() -> Optional[int]:
    if not MONITOR_PID_FILE.exists():
        return None
    try:
        pid = int(MONITOR_PID_FILE.read_text(encoding="utf-8").strip())
        if pid <= 1 or not psutil.pid_exists(pid):
            return None
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        if "watcher.py" in " ".join(proc.cmdline()):
            return pid
    except (OSError, ValueError, psutil.Error):
        return None
    return None


def start_monitor(auto_contain: bool, kill_on_high: bool, lock_files: bool) -> int:
    existing = get_running_monitor_pid()
    if existing:
        return existing
    config.ensure_directories()
    cmd = [sys.executable, str(ROOT_DIR / "monitor" / "watcher.py")]
    if not auto_contain:
        cmd.append("--no-auto-contain")
    if not kill_on_high:
        cmd.append("--suspend-only")
    if not lock_files:
        cmd.append("--no-lock")
    log_fh = (config.LOGS_DIR / "monitor_stdout.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdout=log_fh, stderr=subprocess.STDOUT)
    MONITOR_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(0.4)
    return proc.pid


def stop_monitor() -> bool:
    pid = get_running_monitor_pid()
    if not pid:
        MONITOR_PID_FILE.unlink(missing_ok=True)
        return False
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(15):
            if not psutil.pid_exists(pid):
                break
            time.sleep(0.1)
        if psutil.pid_exists(pid):
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    MONITOR_PID_FILE.unlink(missing_ok=True)
    return True


def launch_simulator(profile_key: str) -> int:
    config.ensure_directories()
    sim_log = (config.LOGS_DIR / "simulator_stdout.log").open("a", encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT_DIR / "monitor" / "simulator.py"),
        "--action",
        "run",
        "--profile",
        profile_key,
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdout=sim_log, stderr=subprocess.STDOUT)
    return proc.pid


def scan_sandbox() -> Dict:
    if not config.SANDBOX_DIR.exists():
        return {"total": 0, "safe": 0, "encrypted": 0, "canary": 0, "canary_touched": 0, "files": []}
    canary_names = {n.lower() for n in config.CANARY_FILENAMES}
    files: List[Dict] = []
    encrypted = 0
    canary_total = 0
    canary_touched = 0
    for p in sorted(config.SANDBOX_DIR.rglob("*")):
        if not p.is_file() or p.name.startswith(".DS_Store"):
            continue
        lower = p.name.lower()
        is_enc = any(lower.endswith(ext) for ext in config.SUSPICIOUS_EXTENSIONS)
        base_name = lower
        for ext in config.SUSPICIOUS_EXTENSIONS:
            if base_name.endswith(ext):
                base_name = base_name[: -len(ext)]
                break
        is_canary = base_name in canary_names
        if is_enc:
            encrypted += 1
        if is_canary:
            canary_total += 1
            if is_enc:
                canary_touched += 1
        mode = p.stat().st_mode & 0o777
        files.append(
            {
                "name": p.name,
                "folder": p.parent.name,
                "status": "ENCRYPTED (SIM)" if is_enc else "CANARY SAFE" if is_canary else "SAFE",
                "read_only": not bool(mode & 0o200),
                "size_bytes": p.stat().st_size,
            }
        )
    total = len(files)
    return {
        "total": total,
        "safe": total - encrypted,
        "encrypted": encrypted,
        "canary": canary_total,
        "canary_touched": canary_touched,
        "files": files,
    }


def load_ml_metrics() -> Optional[Dict]:
    path = config.REPORTS_DIR / "ml_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_test_samples() -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    te = pd.read_csv(config.TEST_CSV)
    meta = pd.read_csv(config.METADATA_CSV)
    with open(config.FEATURE_MAP_JSON, "r", encoding="utf-8") as fh:
        fmap = json.load(fh)
    return te, meta, fmap


def clear_runtime_logs() -> None:
    for p in (config.EVENTS_LOG, config.ALERTS_LOG, config.CONTAINMENT_LOG, config.SIM_HEARTBEAT_LOG):
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Monitor & Demo Controls")
    mon_pid = get_running_monitor_pid()
    if mon_pid:
        st.markdown(
            f'<span class="status-pill pill-ok">● MONITOR RUNNING (PID {mon_pid})</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<span class="status-pill pill-bad">● MONITOR STOPPED</span>', unsafe_allow_html=True)

    st.write("")
    auto_contain = st.toggle("Auto-Containment", value=True, help="Automatically signal detected processes.")
    kill_on_high = st.toggle(
        "Kill on CRITICAL (vs Suspend)",
        value=True,
        help="On CRITICAL (≥75), SIGSTOP+SIGKILL. When off, only SIGSTOP (reversible).",
    )
    lock_files = st.toggle(
        "Lock Remaining Files Read-Only",
        value=True,
        help="Sets chmod 0444 on untouched sandbox files during containment.",
    )

    c1, c2 = st.columns(2)
    if c1.button("▶️ Start", width="stretch", disabled=bool(mon_pid)):
        start_monitor(auto_contain, kill_on_high, lock_files)
        st.rerun()
    if c2.button("⏹️ Stop", width="stretch", disabled=not bool(mon_pid)):
        stop_monitor()
        st.rerun()

    st.divider()
    st.markdown("### 🧪 Safe Sandbox Simulator")
    st.caption("Confined strictly to `./sandbox/` with harmless dummy files. Zero real malware.")

    if st.button("🔄 Seed / Reset Sandbox (36 + 3 Canary)", width="stretch"):
        info = seed_sandbox()
        st.success(f"Seeded {info['dummy_files']} files + {info['canary_files']} canary decoys.")
        st.rerun()

    sim_profile = st.selectbox(
        "Simulation Profile",
        options=list(PROFILES.keys()),
        format_func=lambda k: PROFILES[k]["label"],
    )
    if st.button("🚀 Launch Simulation", type="primary", width="stretch"):
        if not config.SANDBOX_DIR.exists():
            seed_sandbox()
        if not get_running_monitor_pid():
            st.warning("Monitor is stopped — start it first to see live detection & containment.")
        pid = launch_simulator(sim_profile)
        st.info(f"Started safe simulator PID **{pid}** ({PROFILES[sim_profile]['label']}).")

    st.divider()
    live_refresh = st.toggle("Live Auto-Refresh (2s)", value=False)
    if st.button("↻ Refresh Now", width="stretch"):
        st.rerun()

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
      <h2>🛡️ Behavioral Ransomware Detection &amp; Automated Containment</h2>
      <p>MLRan Adaptive ML Risk Scoring (4,880 samples · 483 RFE features) + Real-Time Canary, Burst &amp; Entropy Correlation + Safe Auto-Containment</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_ml, tab_scorer, tab_ctrl, tab_align = st.tabs(
    [
        "Live Monitor",
        "ML Evaluation (MLRan)",
        "Sample Risk Scorer",
        "Containment & Logs",
        "Project & Base Paper",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live Monitor
# ---------------------------------------------------------------------------
with tab_live:
    sb = scan_sandbox()
    alerts = read_jsonl(config.ALERTS_LOG)
    containments = read_jsonl(config.CONTAINMENT_LOG)
    events = read_jsonl(config.EVENTS_LOG, limit=150)

    contained_count = sum(1 for c in containments if c.get("status") in ("CONTAINED", "SUSPENDED"))
    latencies = [
        float(c["containment_latency_ms"])
        for c in containments
        if c.get("status") in ("CONTAINED", "SUSPENDED") and c.get("containment_latency_ms") is not None
    ]
    avg_lat = f"{sum(latencies)/len(latencies):.2f} ms" if latencies else "—"
    pct_safe = f"{(sb['safe']/sb['total']*100):.1f}%" if sb["total"] else "—"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Sandbox Files", sb["total"])
    k2.metric("Files Protected", f"{sb['safe']} ({pct_safe})")
    k3.metric("Encrypted (Sim)", sb["encrypted"])
    k4.metric("Alerts Triggered", len(alerts))
    k5.metric("PIDs Contained", contained_count)
    k6.metric("Avg Signal Latency", avg_lat)

    # Latest heartbeat status
    if config.SIM_HEARTBEAT_LOG.exists():
        try:
            hb = json.loads(config.SIM_HEARTBEAT_LOG.read_text(encoding="utf-8"))
            hb_pid = int(hb.get("pid", 0))
            if hb.get("role") in ("simulator", "benign"):
                alive = psutil.pid_exists(hb_pid)
                state = "RUNNING" if alive else hb.get("status", "STOPPED")
                if alive:
                    try:
                        if psutil.Process(hb_pid).status() == psutil.STATUS_STOPPED:
                            state = "SUSPENDED (SIGSTOP)"
                    except psutil.Error:
                        pass
                elif state == "RUNNING":
                    state = "TERMINATED / CONTAINED"
                st.info(
                    f"**Last Simulation:** `{hb.get('profile')}` · PID `{hb_pid}` · "
                    f"State: **{state}** · Files touched before stop/finish: **{hb.get('files_touched', 0)}**"
                )
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("🚨 Real-Time Alerts")
        if alerts:
            alert_rows = [
                {
                    "Time": fmt_ts(a.get("timestamp")),
                    "Severity": a.get("severity"),
                    "Risk": a.get("risk_score"),
                    "Action": a.get("recommended_action"),
                    "PID": a.get("pid"),
                    "File": Path(a.get("path", "")).name,
                    "Entropy": round(a["entropy"], 2) if a.get("entropy") is not None else None,
                    "Triggered Rules": a.get("summary"),
                }
                for a in alerts[:30]
            ]
            st.dataframe(pd.DataFrame(alert_rows), width="stretch", hide_index=True)
        else:
            st.success("No alerts triggered yet. Seed the sandbox, start the monitor, and run a simulation.")

        st.subheader("🛑 Automated Containment Log")
        if containments:
            c_rows = [
                {
                    "Time": fmt_ts(c.get("timestamp")),
                    "Status": c.get("status"),
                    "Action": c.get("executed_action"),
                    "PID": c.get("pid"),
                    "Risk": c.get("risk_score"),
                    "Files Locked": c.get("files_locked"),
                    "Latency (ms)": c.get("containment_latency_ms"),
                    "Details": c.get("details"),
                }
                for c in containments[:25]
            ]
            st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)
        else:
            st.caption("No containment actions recorded yet.")

    with right:
        st.subheader("📁 Sandbox Protection Snapshot")
        if sb["total"] > 0:
            fig_sb = px.pie(
                names=["Safe", "Encrypted (Sim)"],
                values=[sb["safe"], sb["encrypted"]],
                color=["Safe", "Encrypted (Sim)"],
                color_discrete_map={"Safe": "#16a34a", "Encrypted (Sim)": "#dc2626"},
                hole=0.52,
            )
            fig_sb.update_layout(height=250, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_sb, width="stretch")
        else:
            st.caption("Click **Seed / Reset Sandbox** in the sidebar to populate harmless dummy files.")

        st.subheader("📜 Recent File Telemetry")
        if events:
            ev_rows = [
                {
                    "Time": fmt_ts(e.get("timestamp")),
                    "Event": e.get("event_type"),
                    "File": e.get("filename"),
                    "Entropy": round(e["entropy"], 2) if e.get("entropy") is not None else None,
                    "PID": e.get("pid"),
                }
                for e in events[:20]
            ]
            st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)
        else:
            st.caption("No filesystem events logged yet.")

    # Export report
    report_payload = {
        "generated_at": datetime.now().isoformat(),
        "sandbox_summary": {k: v for k, v in sb.items() if k != "files"},
        "alerts": alerts,
        "containments": containments,
    }
    st.download_button(
        "⬇️ Download Incident Report (JSON)",
        data=json.dumps(report_payload, indent=2),
        file_name="ransomware_incident_report.json",
        mime="application/json",
    )

# ---------------------------------------------------------------------------
# Tab 2: ML Evaluation (MLRan)
# ---------------------------------------------------------------------------
with tab_ml:
    metrics = load_ml_metrics()
    if not metrics:
        st.warning("ML evaluation artifacts not found. Run `python ml/train.py` first.")
    else:
        audit = metrics["audit"]
        best_all = metrics["best_binary_all"]
        best_behav = metrics["best_binary_behavioral"]
        mc = metrics["multiclass_type"]
        drift = metrics["temporal_drift"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Best Binary (483 feats)", best_all["model"])
        m2.metric("Test F1-Score", f"{best_all['test_f1']:.4f}")
        m3.metric("Test ROC-AUC", f"{best_all['test_roc_auc']:.4f}")
        m4.metric("False Positive Rate", f"{best_all['test_fpr']*100:.2f}%")
        m5.metric("Type Classifier Macro-F1", f"{mc['macro_f1']:.4f}")

        st.markdown("#### Dataset Audit & Integrity")
        st.write(
            f"**MLRan:** `{audit['total_rows']:,}` samples (`{audit['train_rows']:,}` train / `{audit['test_rows']:,}` test) · "
            f"`{audit['num_ransomware_families']}` ransomware families · "
            f"`{audit['num_features_all']}` RFE features (`{audit['num_features_behavioral']}` behavioral + `{audit['num_features_string']}` STRING) · "
            f"Missing values: `{audit['missing_values']}` · "
            f"**Note:** `{audit['exact_feature_overlap_test_rows']}` test rows share an exact feature vector with a training row, so deduplicated F1 is also reported below."
        )

        df_all = pd.DataFrame(metrics["results_all"])
        df_behav = pd.DataFrame(metrics["results_behavioral"])

        sub_left, sub_right = st.columns(2)
        with sub_left:
            st.markdown("#### Binary Models — All 483 Features")
            cols = ["model", "cv_f1_mean", "test_f1", "test_roc_auc", "test_recall", "test_fpr", "dedup_test_f1", "infer_ms_per_sample"]
            st.dataframe(df_all[cols].round(4), width="stretch", hide_index=True)

        with sub_right:
            st.markdown("#### Ablation — Behavioral Only (260, No STRING)")
            st.dataframe(df_behav[cols].round(4), width="stretch", hide_index=True)

        # Interactive comparison chart
        ab_df = pd.concat(
            [
                df_all[["model", "test_f1", "test_fpr"]].assign(FeatureSet="All 483 Features"),
                df_behav[["model", "test_f1", "test_fpr"]].assign(FeatureSet="Behavioral Only (260)"),
            ],
            ignore_index=True,
        )
        fig_ab = px.bar(
            ab_df,
            x="model",
            y="test_f1",
            color="FeatureSet",
            barmode="group",
            title="Test F1-Score: All 483 Features vs Behavioral-Only (260, no STRING)",
            color_discrete_sequence=["#2563eb", "#0d9488"],
        )
        fig_ab.update_layout(yaxis_range=[0.88, 1.01], height=350)
        st.plotly_chart(fig_ab, width="stretch")

        c_roc, c_op = st.columns(2)
        with c_roc:
            st.markdown("#### ROC Curves (All 483 Features)")
            fig_roc = go.Figure()
            for name, cdata in metrics["curves_all"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["fpr"],
                        y=cdata["tpr"],
                        mode="lines",
                        name=f"{name} (AUC={cdata['roc_auc']:.4f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False)
            )
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=360)
            st.plotly_chart(fig_roc, width="stretch")

        with c_op:
            st.markdown("#### Operating-Point Analysis (Graduated Thresholds)")
            op_df = pd.DataFrame(metrics["operating_points"])
            st.dataframe(op_df.round(4), width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("#### Multi-Class Ransomware Type Classifier")
            st.caption(
                f"Model: `{mc['model']}` · Accuracy: **{mc['accuracy']:.4f}** · "
                f"Macro-F1: **{mc['macro_f1']:.4f}** · Weighted-F1: **{mc['weighted_f1']:.4f}**"
            )
            pc_df = pd.DataFrame(mc["per_class"]).T.reset_index().rename(columns={"index": "type"})
            st.dataframe(pc_df.round(4), width="stretch", hide_index=True)

        with d2:
            st.markdown("#### Temporal Concept-Drift Check (≤2020 → ≥2021)")
            drift_rows = [
                {
                    "Feature Set": "All 483 Features",
                    "Train (≤2020)": drift["all_483"]["train_count"],
                    "Test (≥2021)": drift["all_483"]["test_count"],
                    "F1": round(drift["all_483"]["f1"], 4),
                    "Recall": round(drift["all_483"]["recall"], 4),
                    "FPR": f"{drift['all_483']['fpr']*100:.2f}%",
                    "AUC": round(drift["all_483"]["roc_auc"], 4),
                },
                {
                    "Feature Set": "Behavioral Only (260)",
                    "Train (≤2020)": drift["behavioral_260"]["train_count"],
                    "Test (≥2021)": drift["behavioral_260"]["test_count"],
                    "F1": round(drift["behavioral_260"]["f1"], 4),
                    "Recall": round(drift["behavioral_260"]["recall"], 4),
                    "FPR": f"{drift['behavioral_260']['fpr']*100:.2f}%",
                    "AUC": round(drift["behavioral_260"]["roc_auc"], 4),
                },
            ]
            st.dataframe(pd.DataFrame(drift_rows), width="stretch", hide_index=True)
            st.caption(
                "Note: 2021–2024 contains 1,094 ransomware vs 587 goodware samples. "
                "Testing forward in time shows how well the model generalizes to newer families."
            )

        st.markdown("#### Saved Evaluation Plots")
        plot_files = sorted(config.PLOTS_DIR.glob("*.png"))
        if plot_files:
            cols_img = st.columns(2)
            for idx, pf in enumerate(plot_files):
                with cols_img[idx % 2]:
                    st.image(str(pf), caption=pf.stem.replace("_", " ").title(), width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Interactive Sample Risk Scorer
# ---------------------------------------------------------------------------
with tab_scorer:
    st.subheader("🔍 Interactive MLRan Sample Risk Scorer")
    if not (config.MODELS_DIR / "binary_best_all.joblib").exists():
        st.warning("Trained models not found. Run `python ml/train.py` first.")
    else:
        te_df, meta_df, fmap = load_test_samples()
        merged_te = te_df[["sample_id", "sample_type", "type_label"]].merge(
            meta_df[["sample_id", "ransomware_family", "ransomware_type", "first_submission_date_year", "source"]],
            on="sample_id",
            how="left",
        )
        col_a, col_b, col_c = st.columns([1.2, 1.2, 1.2])
        mode = col_a.radio("Model Mode", ["all", "behavioral"], format_func=lambda m: "All 483 Features" if m == "all" else "Behavioral Only (260)", horizontal=True)
        filter_type = col_b.selectbox("Filter True Type", ["all", "goodware", "locker", "crypto", "raas", "modern"])
        sub_df = merged_te if filter_type == "all" else merged_te[merged_te["ransomware_type"] == filter_type]
        selected_id = col_c.selectbox(
            "Select Held-Out Test Sample",
            options=sub_df["sample_id"].tolist()[:250],
            format_func=lambda sid: (
                f"ID {sid} — {sub_df.loc[sub_df.sample_id == sid, 'ransomware_type'].iloc[0]} "
                f"({sub_df.loc[sub_df.sample_id == sid, 'ransomware_family'].iloc[0]})"
            ),
        )

        row_df = te_df[te_df["sample_id"] == selected_id].iloc[0]
        meta_row = merged_te[merged_te["sample_id"] == selected_id].iloc[0]
        feat_dict = {
            c: int(row_df[c]) for c in te_df.columns if c not in config.ID_AND_LABEL_COLS
        }
        pred = score_feature_vector(feat_dict, mode=mode)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("True Label", f"{meta_row['ransomware_type']} ({meta_row['ransomware_family']})")
        s2.metric("Predicted Class", pred["prediction"].upper())
        s3.metric("ML Risk Score", f"{pred['risk_score']:.2f} / 100")
        s4.metric("Risk Tier", pred["risk_tier"])

        left_s, right_s = st.columns(2)
        with left_s:
            st.markdown("#### Top Active Contributing Indicators")
            if pred["top_indicators"]:
                st.dataframe(pd.DataFrame(pred["top_indicators"]).round(5), width="stretch", hide_index=True)
            else:
                st.caption("No active weighted indicators found for this sample.")
        with right_s:
            if "type_probabilities" in pred:
                st.markdown(f"#### Predicted Ransomware Type: `{pred['type_prediction']}`")
                tp_df = pd.DataFrame(
                    [{"type": k, "probability": v} for k, v in pred["type_probabilities"].items()]
                ).sort_values("probability", ascending=False)
                fig_tp = px.bar(tp_df, x="type", y="probability", color="type", height=290)
                fig_tp.update_layout(yaxis_range=[0, 1], showlegend=False)
                st.plotly_chart(fig_tp, width="stretch")
            else:
                st.info("Multi-class ransomware type breakdown is shown when **All 483 Features** mode is selected.")

# ---------------------------------------------------------------------------
# Tab 4: Containment & Logs
# ---------------------------------------------------------------------------
with tab_ctrl:
    st.subheader("⚙️ Manual Containment & Maintenance")
    c_left, c_right = st.columns(2)
    with c_left:
        manual_pid = st.number_input("Target PID (safety-guarded)", min_value=2, value=99999, step=1)
        b1, b2 = st.columns(2)
        if b1.button("▶️ Resume PID (SIGCONT)", width="stretch"):
            ok, msg = resume_process(int(manual_pid))
            (st.success if ok else st.error)(msg)
        if b2.button("💀 Terminate PID (SIGKILL)", width="stretch"):
            ok, msg = terminate_process(int(manual_pid))
            (st.success if ok else st.error)(msg)
    with c_right:
        if st.button("🔓 Restore Sandbox File Permissions", width="stretch"):
            n = restore_sandbox_permissions()
            st.success(f"Restored writable permissions on {n} sandbox files.")
        if st.button("🧹 Clear Runtime Logs", width="stretch"):
            clear_runtime_logs()
            st.success("Cleared events, alerts, containment, and heartbeat logs.")
            st.rerun()

    st.markdown("#### Sandbox Files")
    sb_now = scan_sandbox()
    if sb_now["files"]:
        st.dataframe(pd.DataFrame(sb_now["files"]), width="stretch", hide_index=True)
    else:
        st.caption("Sandbox is empty.")

# ---------------------------------------------------------------------------
# Tab 5: Project & Base Paper Alignment
# ---------------------------------------------------------------------------
with tab_align:
    st.subheader("📋 Alignment with Base Paper (*BehaviorGuard*, 2026)")
    comp = pd.DataFrame(
        [
            {"Feature": "Platform", "BehaviorGuard (Base Paper)": "Windows 11 + Wazuh 4.14 + Sysmon v15", "Our Implementation": "Cross-platform Python (macOS demo) + MLRan ML"},
            {"Feature": "Detection Approach", "BehaviorGuard (Base Paper)": "Fixed custom rules + temporal correlation", "Our Implementation": "Hybrid: Temporal rules + Adaptive ML Risk Scoring (MLRan)"},
            {"Feature": "Canary Decoy Files", "BehaviorGuard (Base Paper)": "Yes (FIM realtime)", "Our Implementation": "Yes (watchdog realtime tripwire)"},
            {"Feature": "Burst Threshold", "BehaviorGuard (Base Paper)": "5 files / 60s", "Our Implementation": "5 files / 60s (plus 4 files / 10s & entropy spike)"},
            {"Feature": "Multi-Indicator Window", "BehaviorGuard (Base Paper)": "2-of-8 rules in 120s", "Our Implementation": "2+ distinct rules in 120s"},
            {"Feature": "Entropy Analysis", "BehaviorGuard (Base Paper)": "No", "Our Implementation": "Yes (Shannon entropy + baseline delta)"},
            {"Feature": "ML Classification & Explainability", "BehaviorGuard (Base Paper)": "Listed as Future Work", "Our Implementation": "6 binary models + ablation + drift + multi-class type"},
            {"Feature": "Automated Containment", "BehaviorGuard (Base Paper)": "Host isolate + kill + SNS", "Our Implementation": "Graduated: ALERT → SIGSTOP → SIGKILL + read-only lock"},
            {"Feature": "Safe Simulation", "BehaviorGuard (Base Paper)": "4 family profiles (LockBit, ALPHV, Akira, Cl0p)", "Our Implementation": "Same 4 profiles + benign control inside ./sandbox/"},
        ]
    )
    st.dataframe(comp, width="stretch", hide_index=True)

    st.markdown("#### Honest Limitations (Good for Viva)")
    st.markdown(
        """
        - **Dataset vs. live OS gap:** `MLRan` contains offline Windows dynamic sandbox features (`API`, `REG`, etc.), while live real-time monitoring runs in user-space on macOS using file/entropy/canary/PID telemetry.
        - **User-space containment limits:** A user-space monitor minimizes damage rapidly after the threshold trips (it cannot prevent the very first write without kernel-level minifilter/eBPF hooks).
        - **Concept drift & false positives:** Legitimate bulk archivers/encryption tools can raise write rates; graduated response (`ALERT → SUSPEND → KILL`) mitigates accidental kills.
        - **Safety first:** All demonstrations use a non-destructive simulator restricted strictly to `./sandbox/` — no real malware is executed.
        """
    )

if live_refresh:
    time.sleep(2.0)
    st.rerun()
