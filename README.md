# Behavioral Ransomware Detection & Automated Containment

A hybrid mini-project extending **BehaviorGuard** (Zaman Khan & Hasan, 2026) with **adaptive ML risk scoring on the `MLRan` dataset**, **real-time Shannon entropy + canary + burst correlation**, **safe automated process containment**, and an **interactive Streamlit dashboard**.

> **Safety Note:** No real malware is executed anywhere in this repository. The live simulator operates exclusively on harmless dummy files inside `./sandbox/` and refuses to run outside that directory.

---

## Project Structure

```
ransomware_prjt/
├── config.py                    # Central paths, thresholds, and safety configuration
├── requirements.txt
├── ml/
│   ├── train.py                 # MLRan training, ablation, drift, multi-class & plots
│   ├── predict.py               # Reusable risk-scoring + explainable indicators
│   └── plots.py                 # Publication-grade matplotlib visualizations
├── monitor/
│   ├── entropy.py               # Shannon entropy calculation
│   ├── engine.py                # Temporal correlation & graduated risk-scoring engine
│   ├── containment.py           # Graduated SIGSTOP/SIGKILL containment with PID guards
│   ├── watcher.py               # Real-time watchdog filesystem monitor + JSONL logger
│   └── simulator.py             # SAFE sandbox simulator (LockBit, ALPHV, Akira, Cl0p, benign)
├── dashboard/
│   └── app.py                   # Interactive Streamlit SOC dashboard
├── tests/
│   └── test_pipeline.py         # Unit + end-to-end auto-containment tests
├── models/                      # Generated joblib model bundles
├── reports/                     # Generated metrics JSON, CSV table & PNG plots
├── logs/                        # Runtime JSONL events, alerts & containment logs
└── sandbox/                     # Isolated demo folder (dummy files + canary decoys)
```

---

## Quick Start

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows VM (PowerShell — Headless or Desktop)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Headless detection & auto-containment (no browser or web server required!)
python -m monitor.simulator --action seed
python -m monitor.watcher
# In a second PowerShell window:
python -m monitor.simulator --action run --profile lockbit
```
*(Containment uses `psutil.Process.suspend()` / `.kill()`, so it works natively on **Windows**, **macOS**, and **Linux** without POSIX signals.)*

### Optional: Localhost-Only Dashboard
If a GUI browser is available (or via `ssh -L 8501:localhost:8501 user@server`):
```bash
streamlit run dashboard/app.py --server.address 127.0.0.1
```

### 1. Train & Evaluate the ML Pipeline (`MLRan`)
```bash
python ml/train.py
```
Outputs trained models to `models/`, metrics to `reports/ml_metrics.json` & `reports/model_comparison.csv`, and charts to `reports/plots/`.

### 2. Launch the Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
Inside the dashboard:
1. Click **Seed / Reset Sandbox** in the sidebar.
2. Click **Start** to start the real-time monitor.
3. Run **LockBit / ALPHV / Akira / Cl0p** simulation → watch the monitor detect it and **automatically stop the simulator PID**.
4. Run **Normal User Activity (Benign Control)** → verify **0 alerts / 0 false positives**.
5. Explore **ML Evaluation (MLRan)** and **Sample Risk Scorer** tabs.

### 3. Run the CLI Demo (optional)
```bash
# Terminal 1: Seed sandbox and start monitor
python -m monitor.simulator --action seed
python -m monitor.watcher

# Terminal 2: Trigger safe simulation
python -m monitor.simulator --action run --profile lockbit
```

### 4. Run Tests
```bash
pytest -v
```

---

## Key Research & Engineering Highlights
- **Fixes Base Paper Gap:** Implements *BehaviorGuard*'s Future Work recommendation — adaptive ML risk scoring with explainable active indicators.
- **Honest Evaluation:** Reports `5-fold Stratified CV`, held-out test metrics, **deduplicated test F1** (flagging the exact feature-row overlap across `MLRan` train/test), **All 483 vs Behavioral-Only (260, no `STRING`) ablation**, **multi-class type classification** (`goodware`/`locker`/`crypto`/`raas`/`modern`), **operating-point threshold analysis**, and **temporal concept-drift testing (`≤2020 → ≥2021`)**.
- **Safe Graduated Auto-Containment:** Protects self, parent, and system PIDs while stopping attributed offending processes (`SIGSTOP` / `SIGKILL`) and locking untouched sandbox files read-only.
- **Model Artifacts:** Trained `.joblib` bundles are gitignored to keep the repo lightweight — run `python ml/train.py` to regenerate them locally (takes ~1 minute).
