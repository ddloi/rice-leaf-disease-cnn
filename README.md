# 🌾 RiceLeaf AI — Rice Leaf Disease Detection (MobileNetV2 & Grad-CAM)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-MobileNetV2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-Web%20Demo-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Colab%20Notebook-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Explainability-Grad--CAM-5C3EE8?style=for-the-badge" />
</p>

<p align="center">
  An end-to-end 3-class rice leaf disease classification and explainability project combining a <strong>local PyTorch + FastAPI interactive Grad-CAM web application</strong> with the preserved <strong>Google Colab TensorFlow/Keras research notebook</strong>, developed by <strong>Đặng Đại Lợi (<a href="https://github.com/ddloi">@ddloi</a>)</strong>.
</p>

---

## 📌 Executive Summary

RiceLeaf AI diagnoses **3 rice leaf diseases** (`Bacterial leaf blight`, `Brown spot`, `Leaf smut`) using ImageNet-pretrained **MobileNetV2** transfer learning, two-stage fine-tuning, and **Grad-CAM** visual attribution:

1. **Interactive Web Demo ([`app.py`](app.py) + [`rice_inference.py`](rice_inference.py) + [`web/`](web/)):**
   - Serves a responsive Vietnamese UI on `http://127.0.0.1:8771` supporting drag-and-drop, file selection, clipboard paste (`Ctrl+V`), and quick-pick held-out Test samples (when `data/` is present locally).
   - Performs strict upload validation (`<= 15 MB`, `JPEG`/`PNG`/`WEBP`, `<= 8192px`, `<= 25,000,000` pixels, `ImageOps.exif_transpose` + RGB normalization, anti-`DecompressionBombError`, and path-traversal allowlisting on `/api/sample-image`).
   - Computes **real PyTorch Grad-CAM** on `model.features[-1]` without `matplotlib`/`cv2` and returns 3-class probabilities (`sum = 1.0`), inference latency (ms), and side-by-side 224×224 original + Grad-CAM overlay images alongside symptom and management guidance.
2. **Reproducible Local Training Pipeline ([`scripts/train_local_model.py`](scripts/train_local_model.py)):**
   - Downloads the official **UCI ML Repository ID 486** dataset (`CC BY 4.0`, `120` images) with Zip Slip protection, checks exact duplicates via **SHA-256**, locks seed `42`, and performs a leakage-free **stratified 70% Train (`84`) / 15% Val (`18`) / 15% Test (`18`)** split with augmentation applied only to Train.
   - Trains PyTorch `MobileNetV2` in two stages (frozen backbone head training, then `features[-3:]` fine-tuning with all `nn.BatchNorm2d` kept in `.eval()`), saving [`models/mobilenetv2_rice_leaf.pt`](models/mobilenetv2_rice_leaf.pt) (`8.72 MB`) and [`models/metrics.json`](models/metrics.json).
3. **Preserved Colab Notebook ([`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb)):**
   - Retained untouched as the original TensorFlow/Keras reference implementation alongside its 5 exported plots in [`assets/`](assets/), with all methodological audit findings preserved transparently below.

---

## 🗂️ Repository Structure

```text
rice-leaf-disease-detection/
├── app.py                              # FastAPI + uvicorn server (default port 8771)
├── rice_inference.py                   # Singleton PyTorch inference, upload validation & Grad-CAM
├── scripts/
│   └── train_local_model.py            # UCI ID 486 downloader, SHA-256 dedup, 70/15/15 PyTorch trainer
├── models/
│   ├── mobilenetv2_rice_leaf.pt        # Compact trained MobileNetV2 weights + metadata (8.72 MB)
│   └── metrics.json                    # Verified split counts, Test metrics, confusion matrix & sample index
├── web/
│   ├── index.html                      # Vietnamese diagnosis & scientific benchmark UI
│   ├── styles.css                      # Responsive layout & styling
│   └── app.js                          # Upload/drag-drop/Ctrl+V/Test-sample client & chart modal
├── tests/
│   └── test_inference_api.py           # 11 unittest cases covering model, Grad-CAM & HTTP 200/400/403/413/415
├── assets/                             # 5 saved figures from the original Colab notebook
├── rice_leaf_disease_detection.ipynb   # Original TF/Keras Colab notebook (kept untouched)
└── requirements.txt                    # Group 1 (Web Demo/PyTorch) & Group 2 (Colab TF/Keras)
```

---

## 🌱 Dataset, Source & Class Taxonomy

- **Upstream Dataset:** [UCI Machine Learning Repository — Rice Leaf Diseases (ID 486)](https://doi.org/10.24432/C5R013) (H. B. Prajapati, J. P. Shah, & V. K. Dabhi, 2017; **CC BY 4.0**).
- **Local Download & SHA-256 Verification (`scripts/train_local_model.py`):**
  - Raw images downloaded from UCI ID 486: **`120`** (`40` per class)
  - Exact SHA-256 duplicates detected and removed: **`0`** (`120` unique images verified across all 3 classes)
  - Stratified split (`seed = 42`): **`84` Train (`28`/class) · `18` Val (`6`/class) · `18` Test (`6`/class)**

| Index | Folder / Class Name | Web UI Vietnamese Label | Notebook `DISEASE_VI` Key | Causative Agent | Test Support |
| :---: | :--- | :--- | :--- | :--- | :---: |
| `0` | `Bacterial leaf blight` | `Bệnh Bạc Lá` | `Bệnh Bạc Lá` | *Xanthomonas oryzae* | `6` |
| `1` | `Brown spot` | `Bệnh Đốm Nâu` | `Bệnh Đốm Nâu` | *Bipolaris oryzae* | `6` |
| `2` | `Leaf smut` | `Bệnh Đốm Than` | `Bệnh Đóm Than` *(verbatim typo in notebook)* | *Entyloma oryzae* | `6` |

*(Scope note: Neither the Colab notebook nor the local PyTorch model includes a `Healthy` class or out-of-distribution rejection; `NUM_CLASSES = 3`.)*

---

## 🚀 Quick Start — Local Web Demo & Inference API

### 1. Clone & Set Up Python Environment
```bash
git clone https://github.com/DataZenLab/rice-leaf-disease-cnn.git
cd rice-leaf-disease-cnn
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```
*(Note: If you only want to run the PyTorch web demo and tests without TensorFlow/Jupyter, install the packages under **Group 1** in [`requirements.txt`](requirements.txt).)*

### 2. Launch the Web Application
The pre-trained [`models/mobilenetv2_rice_leaf.pt`](models/mobilenetv2_rice_leaf.pt) (`8.72 MB`) and [`models/metrics.json`](models/metrics.json) are already included in the repository:
```bash
python app.py
```
By default, `app.py` serves on `http://127.0.0.1:8771` and opens your browser automatically. Supported CLI flags:
- `--host 127.0.0.1` (default)
- `--port 8771` (default)
- `--no-browser` (start headless without launching a browser window)

> **Note on `data/`:** Raw UCI images are excluded from Git via `.gitignore`. If `data/rice_leaf_diseases/` has not been downloaded yet, the UI displays an informational notice and still lets you upload, drag-drop, or paste (`Ctrl+V`) any leaf image. To populate `data/` with the 120 UCI images and enable quick-pick Test sample buttons (or reproduce training), run:
> ```bash
> python scripts/train_local_model.py
> ```

### 3. API Endpoints (`app.py`)
| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the Vietnamese interactive diagnosis & benchmark web interface |
| `/api/health` | `GET` | Returns model readiness, active device (`cuda`/`cpu`), and checkpoint path |
| `/api/info` | `GET` | Returns class metadata, upload limits, `metrics.json`, and notebook baseline |
| `/api/samples` | `GET` | Lists available held-out Test images from `data/` (empty when `data/` is absent) |
| `/api/sample-image` | `GET` | Serves an allowlisted Test image (`?id=...` or `?path=...`) with traversal protection |
| `/api/predict` | `POST` | Accepts `multipart/form-data` (`file`), validates image, returns probabilities + Grad-CAM PNG base64 (`400`/`413`/`415` JSON on invalid input) |

### 4. Run Automated Tests
```bash
python -m compileall -q rice_inference.py app.py scripts tests
python -m unittest discover -s tests -v
```
The test suite in [`tests/test_inference_api.py`](tests/test_inference_api.py) covers 11 checks: model loading, probability sum `= 1.0`, valid 224×224 Grad-CAM PNG output, Zip Slip defense, `GET /`, `/api/health`, `/api/info`, `/api/samples`, `POST /api/predict` (`200` on PNG/JPEG/WEBP), rejection (`400`/`413`/`415`) on empty bytes, non-image payloads, malformed/wrong JSON, GIF/BMP uploads, >15 MB / >8192px / >25M pixels / `Image.DecompressionBombError`, and path traversal attempts on `/api/sample-image`.

---

## 📊 Experimental Results & Scientific Comparison

### A. Local PyTorch Pipeline (Held-Out Test Evaluation — [`models/metrics.json`](models/metrics.json))
Trained on `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`torch 2.6.0+cu124`, `seed = 42`):
- **Stage 1 (25 epochs, frozen `features`, `AdamW lr=1e-3`):** Train Acc `0.4167 → 0.8929` (peak `0.9762` at Ep 20), Val Acc `0.4444 → 0.8333`
- **Stage 2 (20 epochs, unfrozen `features[-3:]` with all `nn.BatchNorm2d` in `.eval()`, `lr=8e-5` backbone / `1.6e-4` head):** Best Val checkpoint selected at **Epoch 43** (`val_acc = 0.9444`, `val_loss = 0.2246`)

| Metric / Class (Held-Out Test, n = 18) | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Bacterial leaf blight` (`Bệnh Bạc Lá`) | `1.0000` | `0.8333` | `0.9091` | `6` |
| `Brown spot` (`Bệnh Đốm Nâu`) | `0.8571` | `1.0000` | `0.9231` | `6` |
| `Leaf smut` (`Bệnh Đốm Than`) | `1.0000` | `1.0000` | `1.0000` | `6` |
| **Overall Test Accuracy** | — | — | **`0.9444`** (`17/18`) | **`18`** |
| **Macro Avg** | `0.9524` | `0.9444` | **`0.9441`** | `18` |
| **Weighted Avg / Test Loss** | — | — | `0.9441` / `0.1595` | `18` |

- **Held-Out Test Confusion Matrix (`[[5, 1, 0], [0, 6, 0], [0, 0, 6]]`):** `1` `Bacterial leaf blight` sample predicted as `Brown spot`; `Brown spot` `6/6`; `Leaf smut` `6/6`.

---

### B. Original Colab Notebook (Preserved Archival Results — `rice_leaf_disease_detection.ipynb`)
All figures below are transcribed directly from saved outputs in [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb) (Cells 7, 8, 9, 12, and 13):

| Stage | Epochs Run | Train Accuracy | Train Loss | Val Accuracy | Val Loss | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (Frozen)** | `1–18` (of 20) | `0.4688 → 0.9896` | `1.1641 → 0.0622` | `0.8750 → 0.9167` | `0.4113 → 0.2378` | Best `Val Acc = 0.9167` first reached at Epoch 9; best Stage 1 `Val Loss = 0.2227` at Epoch 10 |
| **Stage 2 (Fine-tune)** | `19–33` (15) | `0.8646 → 0.9167` *(peak `0.9583` at Ep 31)* | `0.3861 → 0.2871` | `0.9167` *(constant)* | `0.2238 → 0.2183` | Lowest `Val Loss = 0.2101` at Epoch 25 (Stage 2 Epoch 7) |

#### Validation Classification Report (`val_gen`, n = 24)
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Bacterial leaf blight` (`Bệnh Bạc Lá`) | `0.80` | `1.00` | `0.89` | `8` |
| `Brown spot` (`Bệnh Đốm Nâu`) | `1.00` | `1.00` | `1.00` | `8` |
| `Leaf smut` (`Bệnh Đóm Than`) | `1.00` | `0.75` | `0.86` | `8` |
| **Overall Accuracy** | — | — | **`0.9167`** *(printed `0.92`)* | **`24`** |
| **Macro Avg / Weighted Avg** | `0.93` | `0.92` | `0.92` | `24` |

- **Validation Confusion Matrix (n = 24):** `Bacterial leaf blight`: `8/8` (`100.0%`), `Brown spot`: `8/8` (`100.0%`), `Leaf smut`: `6/8` (`75.0%`, with `2/8` = `25.0%` misclassified as `Bacterial leaf blight`).
- **Single-Sample Inference & Grad-CAM (Cells 12–13):** Tested on `Leaf smut/DSC_0293.JPG` from `DATA_DIR`, predicting `Leaf smut` (`Bệnh Đóm Than`) with `99.30%` confidence (`0.6%` `Bệnh Đốm Nâu`, `0.1%` `Bệnh Bạc Lá`).

---

## 📸 Archival Notebook Figures (`assets/`)

### 1. Data Augmentation Samples
<p align="center">
  <img src="assets/data_augmentation_samples.png" alt="Data Augmentation Samples" width="90%" />
  <br/>
  <em>Figure 1: Sample training batch after <code>ImageDataGenerator</code> augmentations (rotation, shift, shear, zoom, horizontal flip, brightness jitter) across the 3 disease classes.</em>
</p>

### 2. Validation Confusion Matrix & Accuracy Curves
<p align="center">
  <img src="assets/confusion_matrix_and_accuracy.png" alt="Confusion Matrix and Accuracy Curves" width="95%" />
  <br/>
  <em>Figure 2: Notebook validation confusion matrix (n = 24, 8 per class) alongside Stage 1 (frozen) and Stage 2 (fine-tuning) accuracy curves.</em>
</p>

### 3. Training & Validation Loss Curves
<p align="center">
  <img src="assets/training_loss_curves.png" alt="Training and Validation Loss Curves" width="85%" />
  <br/>
  <em>Figure 3: Training vs. Validation categorical cross-entropy loss across Stage 1 (Epochs 1–18) and Stage 2 fine-tuning (Epochs 19–33).</em>
</p>

### 4. Sample Inference & Grad-CAM Explainability
<div align="center">
  <table>
    <tr>
      <td align="center"><strong>Single-Image Prediction (<code>DSC_0293.JPG</code>)</strong></td>
      <td align="center"><strong>Grad-CAM Activation Overlay (<code>Conv_1</code>)</strong></td>
    </tr>
    <tr>
      <td><img src="assets/inference_sample_prediction.png" alt="Sample Inference Prediction" width="440" /></td>
      <td><img src="assets/gradcam_visualization.png" alt="Grad-CAM Visualization" width="440" /></td>
    </tr>
  </table>
</div>

---

## ⚠️ Known Limitations & Methodological Audit

### Audit of the Original Notebook (`rice_leaf_disease_detection.ipynb`)
1. **No Held-Out Test Split (Validation Reuse):** `ImageDataGenerator(..., validation_split=0.20)` yields only `train_gen` (`96`) and `val_gen` (`24`). `EarlyStopping`, `ReduceLROnPlateau`, and the final `classification_report` / `confusion_matrix` all evaluate on the same `24` validation images, introducing model-selection optimism bias. Likewise, Cells 12–13 run inference/Grad-CAM on `DSC_0293.JPG` from inside `DATA_DIR` rather than an external unseen test image.
2. **Very Small Validation Sample Size (`n = 24`):** With `8` validation images per class, each single image changes overall accuracy by `4.17%` (`1/24`) and single-class recall by `12.5%` (`1/8`).
3. **No Image Deduplication / Hash Check Before Splitting:** `flow_from_directory` splits solely by directory file order and `seed=42` without checking exact hashes (`MD5`/`SHA-256`) or perceptual near-duplicates across train and validation.
4. **Incomplete Reproducibility & Single-Seed Reporting:** `SEED = 42` is only passed to `flow_from_directory`; global Python/NumPy/TensorFlow seeds (`random.seed`, `np.random.seed`, `tf.keras.utils.set_random_seed`) and deterministic ops are unset, and metrics come from a single run rather than multi-seed `mean ± std`. Also note `requirements.txt` remains unpinned because exact Colab library versions were not logged in notebook cell outputs.
5. **Stage 2 Fine-Tuning Instability:** Unfreezing the last 30 `MobileNetV2` layers also unfreezes `BatchNormalization` layers on `BATCH_SIZE = 16` (`96` training images) and reuses the Stage 1 callback instances (`EarlyStopping`, `ReduceLROnPlateau`). In the saved logs, `Train Acc` dropped from `0.9896` (Epoch 18) to `0.8646` (Epoch 19) while `Val Acc` stayed flat at `0.9167` across all 15 Stage 2 epochs.
6. **Hardcoded Colab Paths & Limited Class Scope:** Cell 0 mounts Google Drive (`google.colab.drive`) and Cells 2, 12, and 13 hardcode `/content/drive/MyDrive/Colab Notebooks/CV_CK_TOPIC12/rice_leaf_diseases`.

### Remaining Limitations of the Upgraded PyTorch Pipeline (`Phase 1B`)
- **Small Dataset & Single-Seed Test Estimate:** Although `scripts/train_local_model.py` fixes validation leakage (separate 70/15/15 split), performs SHA-256 deduplication (`120` raw -> `0` exact duplicates), locks seed `42`, and keeps `nn.BatchNorm2d` in `.eval()` during Stage 2, the held-out Test set still contains `18` images (`6` per class, so each image changes Test accuracy by `5.56%`). Metrics are from a single seed (`42`), and near-duplicate perceptual hashing (e.g., pHash) was not applied beyond exact SHA-256 bytes.
- **3-Class Closed-Set Scope:** The classifier only distinguishes `Bacterial leaf blight`, `Brown spot`, and `Leaf smut` on relatively clean backgrounds and does not support `Healthy` leaves or out-of-distribution rejection.

---

## 📓 Running the Original Notebook Locally

1. Download the 3-class UCI Rice Leaf Diseases dataset (`Bacterial leaf blight/`, `Brown spot/`, `Leaf smut/`) via `python scripts/train_local_model.py` (which places it in `data/rice_leaf_diseases/`) or manually from [UCI ML Repository ID 486](https://doi.org/10.24432/C5R013).
2. Open [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb) in Jupyter:
   - Skip Cell 0 (`from google.colab import drive`) outside Google Colab.
   - Update `DATA_DIR` in Cell 2 and the sample paths in Cells 12–13 to match your local dataset path.
3. Launch Jupyter:
   ```bash
   jupyter notebook rice_leaf_disease_detection.ipynb
   ```

---

## 👨‍💻 Author & Contact

- **Developer:** Đặng Đại Lợi
- **GitHub:** [@ddloi](https://github.com/ddloi)
- **Email:** [dangdailoi732006@gmail.com](mailto:dangdailoi732006@gmail.com)
- **LinkedIn:** [ddloi](https://www.linkedin.com/in/ddloi)
- **Institution:** HUFLIT (Ho Chi Minh City University of Foreign Languages & Information Technology)
