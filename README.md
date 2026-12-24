# Dragon Fruit Stem Disease Classification Pipeline

Images are first square-cropped over the lesion area (ROI cropping). Frozen pre-trained
backbones (ResNet50, DenseNet121, EfficientNetB0, ViT-B/16) then extract features once;
SVM, Random Forest, kNN and XGBoost classifiers are tuned with grid search on the cached
features. 4 single-backbone feature sets + 1 fused set (all four concatenated)
x 4 classifiers = 20 pipelines.

## Setup (MacBook Pro M1 Pro)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp        # needed by XGBoost on macOS
```

Check the Apple GPU is visible:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"   # should print True
```

## Data

Download the Mendeley dataset (Sushmoy, 2025). No path is written in the code:
`prepare_data.py` asks for the folder that holds **one sub-folder per class**
(you can drag the folder from Finder into the terminal). Only original images
should be inside the class folders. If the download also contains segmentation
masks, keep them outside that folder or they will be counted as extra images.
`prepare_data.py` prints counts per class next to the proposal's numbers so you
can spot this.

## ROI cropping

Step 1 square-crops every image over the lesion area (`roi_crop.py`, OpenCV colour
rules, no labels used) before the split. Crops are saved to
`<original folder> - ROI crops` by default (press Enter at the prompt) or to a
folder you type. A later run reuses existing crops; `--recrop` redoes them,
`--no-crop` skips cropping, `--preview 24` saves a grid showing where each square sits.
`python roi_crop.py` runs the cropping on its own.

## Run (in order)

```bash
python prepare_data.py          # asks for the image folder, ROI crops, 70/15/15 split -> outputs/splits.csv
python extract_features.py      # 4 backbones on MPS, cached -> outputs/features/*.npz
python train_evaluate.py        # grid search, 20 pipelines -> outputs/results/, confusion matrices
python plot_features.py         # t-SNE + silhouette per feature set (RQ3)
```

Test the trained pipelines on a new, external image folder (one sub-folder per class):

```bash
python predict_external.py --test-dir "Testing/Leaf"   # ROI crop, extract, predict -> outputs/external/Leaf/
```

It refits the top 3 pipelines by validation (`--top N` or `--pipelines "fused_all + svm"`)
with their grid-search settings, maps folder names to the trained classes
(`EXTERNAL_LABEL_ALIASES` in `config.py`) and scores copies of training photos separately.

Optional untuned baseline (can run any time after `extract_features.py`):

```bash
python train_evaluate_default.py   # same 20 pipelines, default settings, no grid search -> outputs/results_default/
```

To skip the prompts, pass the folders: `python prepare_data.py --data-dir "..." --crop-dir "..."`.
All outputs go to an `outputs/` folder in the **base folder**, the folder that holds your
original images folder, next to the ROI crops:

```
<base folder>/
    Original Images/
    Original Images - ROI crops/
    Original Images - ROI crops_log.csv
    outputs/
```

`prepare_data.py` remembers that location in `last_output_dir.txt` beside the scripts,
so the later steps find it without asking. Running `prepare_data.py` on another dataset
switches them to that dataset's outputs.

Re-running `extract_features.py` skips backbones already cached (`--force` to redo).
The first run downloads ImageNet weights (~100-350 MB each) into `~/.cache/torch`.

`train_evaluate.py` saves each pipeline as soon as it finishes, so an interrupted run
resumes where it stopped (`--force` to redo all). `--feature-sets` and `--classifiers`
run a subset, e.g. `python train_evaluate.py --feature-sets resnet50 --classifiers svm`.

## Grid search

Each of the 20 pipelines is tuned the same way in `train_evaluate.py`:

1. **Default settings**: 5-fold CV macro-F1 on the training set, kept as a reference.
2. **Grid search**: `GridSearchCV` over the grid below, stratified 5-fold CV on the
   **training set only**, scored by macro-F1. Identical image files (same MD5) are kept
   in the same fold (`StratifiedGroupKFold`) so a duplicate never sits on both sides.
3. **Refit and evaluate**: the best settings are refit on the whole training set,
   then scored on validation and test.

The best pipeline is picked on **validation** macro-F1; test scores are only reported.

| Classifier | Settings searched | Combinations |
|---|---|---|
| SVM | linear: `C` 0.01-10; RBF: `C` 0.1-100, `gamma` scale/1e-3/1e-4; `class_weight` none/balanced | 32 |
| Random Forest | `n_estimators` 200/500, `max_depth` none/20, `max_features` sqrt/log2, `min_samples_leaf` 1/2 | 16 |
| kNN | `n_neighbors` 3-11, `weights` uniform/distance, `metric` euclidean/cosine | 20 |
| XGBoost | `n_estimators` 200/400, `max_depth` 3/6, `learning_rate` 0.05/0.1/0.3, `colsample_bytree` 0.3/0.7 | 24 |

The grids, number of folds and scoring metric are in `config.py` (`PARAM_GRIDS`,
`CV_FOLDS`, `CV_SCORING`). Every combination is fit once per fold.

**Without grid search**: `train_evaluate_default.py` runs the same 20 pipelines with the
same split, CV folds and metrics, but every classifier keeps its library default
settings. Compare its `outputs/results_default/summary.csv` with `outputs/results/summary.csv`
to see what tuning adds.

## Outputs

| File | What it holds |
|---|---|
| `outputs/splits.csv` | Every image with its label and split |
| `outputs/features/extraction_times.json` | Extraction time per backbone (compute cost) |
| `outputs/results/summary.csv` | Per pipeline: default vs tuned CV/val/test macro-F1, val + test accuracy, macro P/R/F1, weighted F1, search time, extract + predict time per image |
| `outputs/results/per_class_test.csv` | Per-class precision/recall/F1 of the tuned models (Stem Canker, Anthracnose, ...) |
| `outputs/results/best_params.json` | Best grid settings per pipeline |
| `outputs/results/cv_results/` | Every grid combination with its CV score, one CSV per pipeline |
| `outputs/results/finished/` | One file per finished pipeline (lets an interrupted run resume) |
| `outputs/results_default/` | `summary.csv` + `per_class_test.csv` from `train_evaluate_default.py` (no grid search) |
| `outputs/figures/confusion_matrices_default/` | Test confusion matrix per untuned pipeline |
| `outputs/results/silhouette.csv` | Class separability per feature set |
| `outputs/figures/confusion_matrices/` | Test confusion matrix per tuned pipeline |
| `outputs/figures/tsne/` | t-SNE plot per feature set |

## Notes

- Classifiers are fit and tuned on **train only**; validation picks the best pipeline,
  and test is used only for the final comparison.
- A `StandardScaler` sits in front of every classifier inside the CV pipeline, so it is
  fit on the training folds only. SVM/kNN need it to work sensibly on raw deep features.
- `random_state=42` is set for reproducibility. SVM, RF and kNN run many grid fits in
  parallel; XGBoost runs one fit at a time using all cores (parallel fits can hang on macOS).
- Preprocessing uses each model's official torchvision transforms (resize,
  224x224 centre crop, ImageNet normalisation).
- To change the tuning, edit `PARAM_GRIDS` in `config.py`.
