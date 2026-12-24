"""Shared settings for the dragon fruit stem disease pipeline.

No dataset path is stored here: prepare_data.py asks for the folder that holds
ONE SUB-FOLDER PER CLASS, e.g.

    Original Images/
        Anthracnose/
        Brown_Stem_Spot/
        Gray_Blight/
        Healthy/
        Soft_Rot/
        Stem_Canker/

Folder names become the class labels, so whatever spelling the dataset uses is fine.
"""
from __future__ import annotations

from pathlib import Path

# ---- Paths -----------------------------------------------------------------
# Outputs go to "<base folder>/outputs", where the base folder is the one holding the
# original images folder (the ROI crops go there too). prepare_data.py remembers it in
# OUTPUT_POINTER so the later steps find it without asking.
OUTPUT_POINTER = Path(__file__).resolve().parent / "last_output_dir.txt"


def set_output_dir(output_dir: Path, remember: bool = False) -> None:
    global OUTPUT_DIR, SPLITS_CSV, FEATURES_DIR, RESULTS_DIR, FIGURES_DIR
    OUTPUT_DIR = Path(output_dir).resolve()
    SPLITS_CSV = OUTPUT_DIR / "splits.csv"
    FEATURES_DIR = OUTPUT_DIR / "features"
    RESULTS_DIR = OUTPUT_DIR / "results"
    FIGURES_DIR = OUTPUT_DIR / "figures"
    if remember:
        OUTPUT_POINTER.write_text(str(OUTPUT_DIR))


def require_output_dir() -> Path:
    """For steps 2+: the outputs folder chosen by prepare_data.py."""
    if not OUTPUT_POINTER.exists():
        raise FileNotFoundError("Run prepare_data.py first.")
    print(f"Outputs folder: {OUTPUT_DIR}")
    return OUTPUT_DIR


set_output_dir(OUTPUT_POINTER.read_text().strip() if OUTPUT_POINTER.exists()
               else Path(__file__).resolve().parent / "outputs")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Image counts reported in the proposal (used only as a sanity check).
EXPECTED_COUNTS = {
    "Anthracnose": 118,
    "Brown Stem Spot": 119,
    "Gray Blight": 119,
    "Soft Rot": 129,
    "Stem Canker": 103,
    "Healthy": 136,
}

# ---- ROI cropping ------------------------------------------------------------
# Crops are saved next to the originals as "<original folder> - ROI crops" unless
# another folder is given. Detection settings live in roi_crop.py.
CROP_SUFFIX = " - ROI crops"

# ---- External test sets (predict_external.py) -----------------------------------
# Test folder names that differ from the trained class names. Matching already ignores
# case and "_" vs " ", so only genuinely different names are needed here.
EXTERNAL_LABEL_ALIASES = {
    "Brown Spot": "Brown_Stem_Spot",
}
# A test image whose 32x32 greyscale thumbnail correlates above this with a training
# photo is flagged as a copy of it (catches resized / re-saved copies).
SEEN_IN_TRAINING_CORR = 0.97

# ---- Data split (stratified) ----------------------------------------------
SEED = 42
TEST_SIZE = 0.15   # 15% test
VAL_SIZE = 0.15    # 15% validation -> 70% train

# ---- Feature extraction ----------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 0    # 0 is the safest choice on macOS; the dataset is small

# Frozen ImageNet backbones (torchvision). Output feature sizes:
#   resnet50 -> 2048, densenet121 -> 1024, efficientnet_b0 -> 1280, vit_b_16 -> 768 (CLS token)
BACKBONES = ["resnet50", "densenet121", "efficientnet_b0", "vit_b_16"]

# Fused feature sets: concatenation of cached features (no extra extraction).
# This covers the "CNN + ViT features" contribution from the proposal.
FUSED_FEATURE_SETS = {
    "fused_all": ["resnet50", "densenet121", "efficientnet_b0", "vit_b_16"],
}

# ---- Classifiers -------------------------------------------------------------
CLASSIFIERS = ["svm", "random_forest", "knn", "xgboost"]

# Metric used to pick the best pipeline (on the VALIDATION set).
SELECTION_METRIC = "f1_macro"

# ---- Grid search ---------------------------------------------------------------
# Each classifier is tuned with stratified k-fold cross-validation on the TRAINING
# set only. Validation picks the best pipeline; test is only reported.
CV_FOLDS = 5
CV_SCORING = "f1_macro"
CV_GROUP_DUPLICATES = True   # identical image files stay in the same CV fold
GRID_N_JOBS = -1             # parallel CV fits for SVM / RF / kNN (XGBoost uses its own threads)
GRID_VERBOSE = 1             # 0 = silent, 1 = one summary line, 2 = one line per fit

# Keys are prefixed "clf__" because each classifier sits after a StandardScaler.
PARAM_GRIDS = {
    "svm": [
        {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10],
         "clf__class_weight": [None, "balanced"]},
        {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100],
         "clf__gamma": ["scale", 1e-3, 1e-4], "clf__class_weight": [None, "balanced"]},
    ],                                                                     # 32 combinations
    "random_forest": {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 20],
        "clf__max_features": ["sqrt", "log2"],
        "clf__min_samples_leaf": [1, 2],
    },                                                                     # 16
    "knn": {
        "clf__n_neighbors": [3, 5, 7, 9, 11],
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "cosine"],
    },                                                                     # 20
    "xgboost": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [3, 6],
        "clf__learning_rate": [0.05, 0.1, 0.3],
        "clf__colsample_bytree": [0.3, 0.7],
    },                                                                     # 24
}


# ---- Path helpers ------------------------------------------------------------
def _clean_path(text: str) -> Path:
    """Accept typed, pasted or Finder-dragged paths (quotes, '\\ ' escapes, ~)."""
    text = text.strip().strip("'\"").replace("\\ ", " ")
    return Path(text).expanduser()


def ask_folder(prompt: str, default: Path | None = None, must_exist: bool = True) -> Path:
    """Ask for a folder in the terminal until a usable one is given."""
    hint = f" [{default}]" if default else ""
    while True:
        text = input(f"{prompt}{hint}:\n> ")
        if not text.strip() and default:
            return Path(default)
        if not text.strip():
            continue
        path = _clean_path(text)
        if must_exist and not path.is_dir():
            print(f"  Not a folder: {path}")
            continue
        return path


def default_crop_dir(src: Path) -> Path:
    return src.parent / f"{src.name}{CROP_SUFFIX}"


def iter_class_images(root: Path):
    """Yield (class name, image path) for every image under root/<class>/ (sub-folders too)."""
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    for d in class_dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."):
                yield d.name, p
