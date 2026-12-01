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
