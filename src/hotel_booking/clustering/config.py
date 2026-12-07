from pathlib import Path

SEED = 42
N_SAMPLE = 1500
K_RANGE = range(2, 16)
K_CANDIDATES = range(3, 11)
LINKAGES = ("ward", "complete", "average")
PCA_VARIANCES = (0.90, 0.95)
THRESHOLDS = (0.60, 0.70, 0.80, 0.90)
COL_TIME = "BookingDate"
COL_CANCEL = "IsCanceled"
COL_ADR = "ADR"
PROFILE_NUM = ("LeadTime", "ADR")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"

# Phase 1 inputs and K-means experiment settings
ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "processed" / "H2_cleaned.csv"
PREPROCESSED_PATH = ROOT / "data" / "processed" / "H2_preprocessed.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "H2_clustered.csv"
PREDICTION_PATH = ROOT / "data" / "processed" / "H2_prediction_10pct.csv"
MODEL_PATH = ROOT / "kmeans_model.pkl"
LOG_PATH = ROOT / "logs" / "kmeans_experiments.csv"

# Experiment settings: change these for each attempt
N_CLUSTERS = 4
USE_ADR = False
USE_LOG = True
CLIP_UPPER_QUANTILE = 0.99
GMM_REG_COVAR = 1e-2
CAT_MODE = "none"
MIN_CAT_FREQ = None
NOTES = (
    "Trial A behavioral features (LeadTime, TotalNights, HasWeekend, HasSpecialReq); "
    + ("ADR clipped p99 included; " if USE_ADR else "ADR excluded; ")
    + (
        f"clipped p{int(CLIP_UPPER_QUANTILE * 100)} + log1p on skewed features; "
        if USE_LOG
        else "no log transform; "
    )
    + f"cat_mode={CAT_MODE}; min_cat_freq={MIN_CAT_FREQ}"
)
