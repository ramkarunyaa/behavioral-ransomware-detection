"""Central configuration for Behavioral Ransomware Detection & Automated Containment."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Existing dataset files (read-only; never modified by scripts)
TRAIN_CSV = BASE_DIR / "MLRan_X_train_RFE.csv"
TEST_CSV = BASE_DIR / "MLRan_X_test_RFE.csv"
LABELS_CSV = BASE_DIR / "MLRan_labels.csv"
METADATA_CSV = BASE_DIR / "mlran_dataset_metadata.csv"
FEATURE_MAP_JSON = BASE_DIR / "RFE_selected_feature_names_dic.json"

# Generated artifact directories
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
LOGS_DIR = BASE_DIR / "logs"
SANDBOX_DIR = BASE_DIR / "sandbox"

# Log files
EVENTS_LOG = LOGS_DIR / "events.jsonl"
ALERTS_LOG = LOGS_DIR / "alerts.jsonl"
CONTAINMENT_LOG = LOGS_DIR / "containment.jsonl"
SIM_HEARTBEAT_LOG = LOGS_DIR / "simulator_heartbeat.json"

# Model metadata
ID_AND_LABEL_COLS = ["sample_id", "sample_type", "family_label", "type_label"]
TYPE_LABEL_NAMES = {
    0: "goodware",
    1: "locker",
    2: "crypto",
    3: "raas",
    4: "modern",
}
RANDOM_STATE = 42
TEMPORAL_SPLIT_CUTOFF_YEAR = 2020  # Train <= 2020, Test >= 2021

# Real-time monitoring & temporal correlation thresholds (mirrors & extends BehaviorGuard)
CANARY_FILENAMES = (
    ".finance_2026_canary.xlsx",
    "accesslist.txt",
    "Salesreport.txt",
)

SUSPICIOUS_EXTENSIONS = frozenset(
    {
        ".locked",
        ".encrypted",
        ".enc",
        ".crypt",
        ".crypted",
        ".lockbit",
        ".akira",
        ".alphv",
        ".cl0p",
        ".wnry",
        ".wcry",
        ".pay",
        ".ransom",
    }
)

# Entropy thresholds (Shannon entropy in bits/byte, max = 8.0)
ENTROPY_HIGH_THRESHOLD = 7.2
ENTROPY_DELTA_THRESHOLD = 1.5

# Sliding-window correlation thresholds
BURST_WINDOW_SECONDS = 60.0
BURST_WRITE_COUNT_THRESHOLD = 5        # Matches BehaviorGuard 5-file/60s burst rule
FAST_BURST_WINDOW_SECONDS = 10.0
FAST_BURST_COUNT_THRESHOLD = 4
MULTI_INDICATOR_WINDOW_SECONDS = 120.0  # Matches BehaviorGuard 120s correlation window
MULTI_INDICATOR_MIN_DISTINCT = 2        # Matches BehaviorGuard 2-of-N distinct rules
ALERT_COOLDOWN_SECONDS = 5.0

# Graduated risk score thresholds (0-100 scale)
RISK_LOW_THRESHOLD = 30
RISK_MEDIUM_THRESHOLD = 55    # Suspends process (SIGSTOP / NtSuspendProcess) when auto-containment enabled
RISK_HIGH_THRESHOLD = 75      # Terminates process (suspend + kill) + locks remaining sandbox files

# Default containment settings
DEFAULT_AUTO_CONTAIN = True
DEFAULT_KILL_ON_HIGH = True
ALLOWED_SANDBOX_ROOT = SANDBOX_DIR.resolve()


def ensure_directories() -> None:
    """Create runtime artifact directories if they do not exist."""
    for directory in (MODELS_DIR, REPORTS_DIR, PLOTS_DIR, LOGS_DIR, SANDBOX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
