# Setup and Run Guide (VS Code)

Plant leaf disease detection model for the agricultural drone: MobileNetV3-Small + ECA attention, trained on PlantVillage, quantized to TFLite for on-board inference.

## 1. What is in this folder

| File | Purpose |
|---|---|
| `PlantDiseaseDetection.ipynb` | **The fixed notebook.** Use this one. |
| `PlantDiseaseDetection (3).ipynb` | Original Colab notebook, kept unchanged for reference. |
| `requirements.txt` | Python packages the notebook needs. |
| `SETUP.md` | This guide. |
| `results/` | Created when you run the notebook (models, plots, CSVs, report). |
| `results.zip` | Zip of `results/`, created by the last cell. |

## 2. Prerequisites

1. **Python 3.10, 3.11, 3.12 or 3.13** (64-bit). Check in a terminal:
   ```powershell
   py --list
   ```
   If nothing is listed, install it from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"**.
2. **VS Code** - https://code.visualstudio.com/
3. VS Code extensions (Extensions panel, `Ctrl+Shift+X`):
   - **Python** (Microsoft, `ms-python.python`)
   - **Jupyter** (Microsoft, `ms-toolsai.jupyter`)
4. About **6 GB free disk** (≈1.5 GB packages, ≈2 GB dataset, results) and internet for the first run.

## 3. One-time environment setup

1. Open the project: **File → Open Folder… → `D:\Drone`**.
2. Open a terminal: **Terminal → New Terminal** (`` Ctrl+` ``). It opens in `D:\Drone`.
3. Create and activate a virtual environment:
   ```powershell
   py -3.13 -m venv .venv          # or py -3.12 / py -3.11 etc.
   .\.venv\Scripts\Activate.ps1
   ```
   The prompt now starts with `(.venv)`.
   If PowerShell says *"running scripts is disabled on this system"*, run this once and retry:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
4. Install the packages (takes a few minutes, TensorFlow is ~350 MB):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Verify:
   ```powershell
   python -c "import tensorflow as tf; print(tf.__version__)"
   ```
   It should print `2.20.0`.

macOS / Linux: use `python3 -m venv .venv` and `source .venv/bin/activate`; everything else is the same.

## 4. Open the notebook and select the kernel

1. In the Explorer, click **`PlantDiseaseDetection.ipynb`**.
2. Top-right of the notebook, click **Select Kernel → Python Environments → `.venv (Python 3.x)`**.
   If `.venv` is not listed: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick `.\.venv\Scripts\python.exe`, then reopen the notebook.
3. Useful controls:
   - **Run All** (toolbar) - runs every cell top to bottom.
   - `Shift+Enter` - run the current cell and move to the next.
   - **Restart** (toolbar) - fresh kernel; then **Run All** again.
   - **Outline** (Explorer panel, bottom) - jump between sections during the presentation.
   - **Clear All Outputs** - empty the notebook before presenting live.

## 5. Choose how to run (configuration cell)

Edit the cell under **"Run configuration"** before pressing **Run All**:

| Setting | Values | Effect |
|---|---|---|
| `QUICK_RUN` | `True` (default) | 10 classes × 120 images, 3 + 3 epochs. Runs end-to-end on a laptop CPU in roughly 10-20 minutes. |
| | `False` | Full colour dataset: 38 classes, ~54 000 images, 10 + 10 epochs. Needs a GPU; on a CPU this takes many hours. |
| `TRAIN_MODEL` | `True` | Trains and saves `results/models/best_model.keras`. |
| | `False` | Skips training, loads the saved model, runs everything else in a few minutes. |
| `DATA_DIR` | `None` | Downloads PlantVillage automatically with `kagglehub` (first run only, cached afterwards in `%USERPROFILE%\.cache\kagglehub`). |
| | `r"D:\path\to\plantvillage dataset\color"` | Uses a dataset you already downloaded (e.g. the zip from https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset, extracted). |
| `USE_SYNTHETIC_DATA` | `True` | Random-noise images, no download. Only proves the code runs; metrics are meaningless. |

**Rule:** a saved model only matches the class list it was trained with. If you change `QUICK_RUN`, run once with `TRAIN_MODEL = True` before using `TRAIN_MODEL = False` again.

## 6. What each section does and produces

All files are written to `D:\Drone\results\`. Plots are also displayed inline.

| Section | Run it to show | Outputs |
|---|---|---|
| 1 Environment | TF / Keras version, CPU/GPU, RAM; run configuration | — |
| 2 Dataset | Download, image verification, stratified 70/15/15 split, class balance, sample leaves | `plots/class_distribution.png`, `plots/sample_grid.png`, `models/class_names.json` |
| 3 Augmentation | Flip, rotation, zoom, translation, contrast, noise; `tf.data` pipelines | `plots/augmented_samples.png` |
| 4 Model | MobileNetV3-Small + ECA architecture, parameter counts | `model.summary()` table |
| 5 Training | Stage 1 (frozen backbone) then Stage 2 (fine-tune last 30 %), focal loss, early stopping, LR schedule | `models/best_model.keras`, `training_log.csv`, `training_history.json`, `plots/training_curves.png` |
| 6 Evaluation | Accuracy, balanced accuracy, precision/recall/F1 (macro + weighted), Cohen's kappa, MCC, ROC-AUC, top-3; confusion matrices; per-class ROC and PR curves | `metrics_summary.csv`, `metrics_per_class.csv`, `plots/confusion_matrices.png`, `plots/roc_pr_curves.png` |
| 7 Keras benchmark | Latency mean / median / p95, FPS at batch 1 and 16, RAM | table in notebook |
| 8 Quantization backtest | Converts to FP32, FP16, dynamic-range and INT8 TFLite; measures size, test accuracy, macro-F1, latency, compression for each | `models/*.tflite`, `models/saved_model/`, `benchmark_results.csv`, `plots/quantization_comparison.png` |
| 9 Explainability | Grad-CAM heatmaps (where the model looks on the leaf), confidence histogram correct vs wrong | `plots/gradcam.png`, `plots/confidence_histogram.png` |
| 10 Drone demo | INT8 TFLite (the on-drone model) diagnoses one leaf: HEALTHY / DISEASE DETECTED + top-3 | `plots/drone_demo.png` |
| 11 Export | Final markdown report and zip of everything | `final_report.md`, `results.zip` |

### Running a single section
Sections depend on earlier ones (data → model → evaluation …). After a **Restart**, click the cell you want, choose **Execute Above Cells** from the cell's `...` menu, then run the cell itself.

### Diagnosing your own leaf photo (Section 10)
Set `DEMO_IMAGE = r"D:\Drone\my_leaf.jpg"` in the Section 10 cell and run only that cell (Sections 1-8 must have run in the current kernel). Leave it `None` to pick a random test image; re-run the cell for a new one.

## 7. Recommended presentation flow

1. **Day before:** open the notebook, keep `QUICK_RUN = True`, `TRAIN_MODEL = True`, press **Run All**. This downloads the dataset, trains, and saves everything.
2. **During the presentation:** set `TRAIN_MODEL = False`, **Clear All Outputs**, **Run All**. Everything except training re-runs in a few minutes, with the training curves loaded from the saved history.
3. Use the **Outline** view to jump between sections; the Section 10 cell can be re-run live for new leaves.

## 8. Training on the full dataset with a GPU (optional)

TensorFlow ≥ 2.11 has no GPU support on native Windows. Options:

- **Google Colab (simplest):** upload `PlantDiseaseDetection.ipynb`, set **Runtime → Change runtime type → T4 GPU**, run `!pip install -q kagglehub tabulate` in a new cell, set `QUICK_RUN = False`, Run All. Download `results.zip`, extract it into `D:\Drone` (so you get `D:\Drone\results\...`). Locally set `QUICK_RUN = False`, `TRAIN_MODEL = False` and Run All.
- **WSL2 + NVIDIA GPU:** inside Ubuntu, `pip install "tensorflow[and-cuda]==2.20.0"` plus the rest of `requirements.txt`, then open the folder from VS Code with the WSL extension.

The notebook turns on mixed precision automatically when a GPU is detected.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named tensorflow` in the notebook | Wrong kernel. Select `.venv` (Section 4). |
| `pip` cannot find `tensorflow==2.20.0` | Python is 32-bit or older than 3.10. Install 64-bit Python 3.10-3.13 and recreate `.venv`. |
| Install fails with a long-path error | Enable Windows long paths (admin PowerShell): `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, reboot, reinstall. |
| `kagglehub` download fails / no internet | Download the dataset zip from Kaggle in a browser, extract it, set `DATA_DIR` to the `color` folder. |
| `best_model.keras not found` | You set `TRAIN_MODEL = False` before any training run. Train once first. |
| Shape / class-count error when loading the model | The saved model was trained with a different `QUICK_RUN` setting. Retrain once. |
| `plot_model skipped` message | Harmless. Install `pydot` and Graphviz if you want the architecture PNG. |
| Training very slow | Expected on CPU with `QUICK_RUN = False`. Use quick mode or Colab GPU. |
| Out of memory | Lower `BATCH_SIZE` to 16 in the configuration cell. |
| Kernel seems stuck | **Interrupt**, then **Restart** and Run All. |

## 10. What was fixed compared to the original Colab notebook

The original file contained three stacked copies of the pipeline; the first two crashed and the third had silent bugs. The fixed notebook is one clean pipeline split into sections.

**Crashes**
- Copy 1: `ValueError: arrays must be of dtype byte, short, float32 or float64` - `mixed_float16` made augmented images float16, which matplotlib cannot display.
- Copy 2: `TypeError: Input 'y' of 'AddV2' Op has type float32` - Gaussian noise added a float32 tensor to float16 images. It also called `eca_block(x, name="eca")` with a wrong keyword and its Grad-CAM referenced layers `dense1`/`dense2` that did not exist, so it would have crashed later anyway.
- Copy 3: Grad-CAM built a `keras.Model` from a nested backbone layer's output, which fails with a disconnected-graph error in Keras 3.

**Wrong results (no error, but incorrect numbers)**
- MobileNetV3 was created with `include_preprocessing=False` but fed `[0, 1]` pixels; ImageNet weights expect `[-1, 1]`. Added a `Rescaling` layer.
- Stage 1 already trained the last 30 % of the backbone, so "Stage 2 unfreeze" changed nothing. Stage 1 now freezes the whole backbone; Stage 2 unfreezes the last 30 % (BatchNorm kept frozen).
- Test predictions came from a `deterministic=False` pipeline but were compared with labels in file order, so metrics could compare mismatched pairs. Labels are now read from the same batches as predictions.
- The dataset picker chose the `segmented` (background-removed) images; a drone camera sees normal leaves, so `color` is now used.
- The INT8 benchmark converted inputs with `img * 255` instead of the model's quantization scale/zero-point, and outputs were never dequantized. Fixed, and every TFLite variant is now scored on the full test set.
- Stage 2 reused the same `ModelCheckpoint`, so a worse Stage-2 epoch could overwrite the best Stage-1 model, and the CSV log was overwritten. Fixed with `initial_value_threshold` and append mode; the best checkpoint is reloaded before evaluation.
- ROC-AUC could silently become 0/NaN because float32 softmax rows do not sum to exactly 1 for scikit-learn; probabilities are renormalised.
- Learning-rate plot looked for `lr`; Keras 3 logs `learning_rate`.
- Class weights were computed on the whole dataset instead of the training split.

**Performance / portability**
- Mixed precision on CPU made training ~6 s per step (the original run never finished epoch 2). It is now enabled only when a GPU exists.
- TFLite conversion uses a float32 copy of the model (mixed-precision graphs quantize badly).
- Removed `pip install` from inside the notebook (use `requirements.txt`); report files are written as UTF-8 so Windows does not crash on special characters; plots display inline in VS Code instead of only being saved.
- Added `QUICK_RUN`, `TRAIN_MODEL`, `DATA_DIR` switches, saved training history, `class_names.json`, an FP32 TFLite baseline for compression ratios, and the drone inference demo.
