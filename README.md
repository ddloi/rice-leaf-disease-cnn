# 🌾 Rice Leaf Disease Detection using MobileNetV2 Transfer Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Classes-3%20Diseases-2EA043?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Explainability-Grad--CAM-5C3EE8?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Developer-ddloi-58A6FF?style=for-the-badge&logo=github&logoColor=white" />
</p>

<p align="center">
  A deep learning notebook pipeline for classifying 3 rice leaf diseases using ImageNet-pretrained <strong>MobileNetV2</strong> transfer learning, two-stage fine-tuning, data augmentation, and Grad-CAM visualization, developed by <strong>Đặng Đại Lợi (<a href="https://github.com/ddloi">@ddloi</a>)</strong>.
</p>

---

## 📌 Executive Summary

Early visual diagnosis of rice leaf diseases helps reduce crop loss. The implementation in [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb) performs:
1. **Preprocessing & Augmentation:** Resizes images to `224 x 224`, normalizes pixel values to `[-1, 1]` with `mobilenet_v2.preprocess_input`, and applies `ImageDataGenerator` transforms to the training split (`80%` train / `20%` validation).
2. **Transfer Learning & Two-Stage Fine-Tuning:** Attaches a `GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.4) → Dense(3, Softmax)` head to `MobileNetV2` (`weights="imagenet"`), training the head first (`lr = 1e-3`) and then unfreezing the top 30 backbone layers (`lr = 1e-5`).
3. **Evaluation & Explainability:** Computes validation accuracy, confusion matrix, per-class Precision/Recall/F1-score, exports `rice_leaf_disease_model.keras`, and generates Grad-CAM heatmaps on `Conv_1`.

> **Documentation Correction Note:** Earlier revisions of this README described a 4-class custom CNN (`Healthy` + 3 diseases) and mislabeled the exported figures in `assets/`. The repository notebook actually implements a **3-class MobileNetV2** classifier; all sections and figure links below reflect the exact code and saved outputs in `rice_leaf_disease_detection.ipynb`.

---

## 🗂️ Dataset, Source & Class Taxonomy

### Dataset Structure Used in the Notebook
- **Notebook `DATA_DIR`:** `/content/drive/MyDrive/Colab Notebooks/CV_CK_TOPIC12/rice_leaf_diseases` (stored externally on Google Drive; raw images are not committed to this repository).
- **Split Observed in Cell 3 Outputs (`validation_split = 0.20`, `seed = 42`):**
  - **Training (`subset="training"`):** `96` images across `3` classes
  - **Validation (`subset="validation"`):** `24` images across `3` classes (`8` images per class in `classification_report`)
  - **Total:** `120` images (`40` per class implied by the 80/20 split); **no separate test set** is created.

| Index | Folder / Class Name | Notebook Vietnamese Label (`DISEASE_VI`) | Causative Agent | Val Support |
| :---: | :--- | :--- | :--- | :---: |
| `0` | `Bacterial leaf blight` | `Bệnh Bạc Lá` | *Xanthomonas oryzae* | `8` |
| `1` | `Brown spot` | `Bệnh Đốm Nâu` | *Bipolaris oryzae* | `8` |
| `2` | `Leaf smut` | `Bệnh Đóm Than` *(verbatim key in notebook)* | *Entyloma oryzae* | `8` |

*(Note: There is **no `Healthy` class** in `rice_leaf_disease_detection.ipynb`, where `NUM_CLASSES = 3`.)*

### Upstream Attribution & License
- Based on the folder name (`rice_leaf_diseases`), exact 3 class names, `120`-image size (`40` per class), and sample filename (`Leaf smut/DSC_0293.JPG`), this corresponds to the public **UCI Machine Learning Repository — Rice Leaf Diseases** dataset (ID `486`; H. B. Prajapati, J. P. Shah, & V. K. Dabhi, 2017; DOI: `https://doi.org/10.24432/C5R013`), distributed under **CC BY 4.0**.
- Because the notebook loaded images from a private Google Drive folder not included in this repository, exact file-level checksum equivalence with UCI ID `486` has not been verified locally.

Expected directory layout when running locally:
```text
rice_leaf_diseases/
├── Bacterial leaf blight/
├── Brown spot/
└── Leaf smut/
```

---

## 🏗️ Model Architecture & Training Pipeline

```text
Input Image (224 x 224 x 3), scaled to [-1, 1] via mobilenet_v2.preprocess_input
   │
   ├── MobileNetV2 Backbone (include_top=False, weights="imagenet")
   │     [2,257,984 params — frozen in Stage 1; last 30 layers unfrozen in Stage 2]
   │
   ├── GlobalAveragePooling2D ──▶ (1280,)
   ├── Dense (128 units, ReLU) [163,968 params]
   ├── Dropout (0.4)
   └── Dense (3 units, Softmax) [387 params] ──▶ 3-class probabilities
```

- **Total Parameters:** `2,422,339` (`9.24 MB`) — Stage 1 trainable: `164,355` (`642.01 KB`), non-trainable: `2,257,984` (`8.61 MB`).
- **Training Data Augmentation (`train_datagen` only; `val_datagen` applies `preprocess_input` only with `shuffle=False`):**
  `rotation_range=30`, `width_shift_range=0.15`, `height_shift_range=0.15`, `shear_range=0.10`, `zoom_range=0.20`, `horizontal_flip=True`, `vertical_flip=False`, `brightness_range=[0.8, 1.2]`.
- **Training Hyperparameters (`BATCH_SIZE = 16`, `SEED = 42`):**
  - **Loss & Metric:** `categorical_crossentropy`, `accuracy`
  - **Callbacks (shared instances across both stages):** `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)`
  - **Stage 1 (Head Training):** `Adam(learning_rate=1e-3)`, max `20` epochs (stopped early at **Epoch 18**)
  - **Stage 2 (Fine-Tuning):** Unfreezes last 30 layers of `backbone`, `Adam(learning_rate=1e-5)`, `15` epochs (**Epochs 19–33** overall)
- **Saved Artifact & Explainability:** Exports `rice_leaf_disease_model.keras`; includes `chuan_doan_la_lua` for single-image inference and `make_gradcam_heatmap` / `display_gradcam` targeting MobileNetV2 layer `Conv_1`.

---

## 📊 Recorded Results (From Saved Notebook Outputs)

All metrics below are transcribed directly from saved outputs in [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb) (Cells 7, 8, 9, 12, and 13):

### Training Summary Across Two Stages
| Stage | Epochs Run | Train Accuracy | Train Loss | Val Accuracy | Val Loss | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (Frozen)** | `1–18` (of 20) | `0.4688 → 0.9896` | `1.1641 → 0.0622` | `0.8750 → 0.9167` | `0.4113 → 0.2378` | Best `Val Acc = 0.9167` first reached at Epoch 9; best Stage 1 `Val Loss = 0.2227` at Epoch 10 |
| **Stage 2 (Fine-tune)** | `19–33` (15) | `0.8646 → 0.9167` *(peak `0.9583` at Ep 31)* | `0.3861 → 0.2871` | `0.9167` *(constant)* | `0.2238 → 0.2183` | Lowest `Val Loss = 0.2101` at Epoch 25 (Stage 2 Epoch 7) |

### Validation Classification Report (`val_gen`, n = 24)
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Bacterial leaf blight` (`Bệnh Bạc Lá`) | `0.80` | `1.00` | `0.89` | `8` |
| `Brown spot` (`Bệnh Đốm Nâu`) | `1.00` | `1.00` | `1.00` | `8` |
| `Leaf smut` (`Bệnh Đóm Than`) | `1.00` | `0.75` | `0.86` | `8` |
| **Overall Accuracy** | — | — | **`0.9167`** *(printed `0.92`)* | **`24`** |
| **Macro Avg** | `0.93` | `0.92` | `0.92` | `24` |
| **Weighted Avg** | `0.93` | `0.92` | `0.92` | `24` |

- **Validation Confusion Matrix (n = 24):** `Bacterial leaf blight`: `8/8` (`100.0%`), `Brown spot`: `8/8` (`100.0%`), `Leaf smut`: `6/8` (`75.0%`, with `2/8` = `25.0%` misclassified as `Bacterial leaf blight`).
- **Single-Sample Inference & Grad-CAM (Cells 12–13):** Tested on `Leaf smut/DSC_0293.JPG` from `DATA_DIR`, predicting `Leaf smut` (`Bệnh Đóm Than`) with `99.30%` confidence (`0.6%` `Bệnh Đốm Nâu`, `0.1%` `Bệnh Bạc Lá`).

---

## 📸 Visual Showcase & Demo Figures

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
  <em>Figure 2: Validation confusion matrix (n = 24, 8 per class) alongside Stage 1 (frozen) and Stage 2 (fine-tuning) accuracy curves.</em>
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

An audit of [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb) identified the following data-leakage, reproducibility, and modeling constraints:

1. **No Held-Out Test Split (Validation Reuse):** `ImageDataGenerator(..., validation_split=0.20)` yields only `train_gen` (`96`) and `val_gen` (`24`). `EarlyStopping`, `ReduceLROnPlateau`, and the final `classification_report` / `confusion_matrix` all evaluate on the same `24` validation images, introducing model-selection optimism bias. Likewise, Cells 12–13 run inference/Grad-CAM on `DSC_0293.JPG` from inside `DATA_DIR` rather than an external unseen test image.
2. **Very Small Validation Sample Size (`n = 24`):** With `8` validation images per class, each single image changes overall accuracy by `4.17%` (`1/24`) and single-class recall by `12.5%` (`1/8`).
3. **No Image Deduplication / Hash Check Before Splitting:** `flow_from_directory` splits solely by directory file order and `seed=42` without checking exact hashes (`MD5`/`SHA-256`) or perceptual near-duplicates across train and validation. Because the raw dataset is external to this repository, duplicate leakage could not be checked locally.
4. **Incomplete Reproducibility & Single-Seed Reporting:** `SEED = 42` is only passed to `flow_from_directory`; global Python/NumPy/TensorFlow seeds (`random.seed`, `np.random.seed`, `tf.keras.utils.set_random_seed`) and deterministic ops are unset, and metrics come from a single run rather than multi-seed `mean ± std`. Also note `requirements.txt` lists direct notebook imports unpinned because exact Colab library versions were not logged in cell outputs.
5. **Stage 2 Fine-Tuning Instability:** Unfreezing the last 30 `MobileNetV2` layers also unfreezes `BatchNormalization` layers on `BATCH_SIZE = 16` (`96` training images) and reuses the Stage 1 callback instances (`EarlyStopping`, `ReduceLROnPlateau`). In the saved logs, `Train Acc` dropped from `0.9896` (Epoch 18) to `0.8646` (Epoch 19) while `Val Acc` stayed flat at `0.9167` across all 15 Stage 2 epochs.
6. **Hardcoded Colab Paths & Limited Class Scope:** Cell 0 mounts Google Drive (`google.colab.drive`) and Cells 2, 12, and 13 hardcode `/content/drive/MyDrive/Colab Notebooks/CV_CK_TOPIC12/rice_leaf_diseases`. The trained classifier covers only 3 diseases on clean backgrounds (no `Healthy` or out-of-distribution rejection), and `display_gradcam` assumes 3-channel RGB images when blending overlays.
7. **Unimplemented Planned Upgrades (Deferred):** Splitting the notebook into a Python package (`data.py`, `model.py`, `train.py`, `evaluate.py`), adding a dataset download/verification script, benchmarking additional baselines across multiple seeds, and building a standalone inference app require a TensorFlow + dataset runtime environment and were intentionally not added unverified.

---

## 🚀 Reproduction & How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/DataZenLab/rice-leaf-disease-cnn.git
cd rice-leaf-disease-cnn
```

### 2. Install Dependencies
Exact Colab package versions were not recorded in the notebook outputs; [`requirements.txt`](requirements.txt) lists the libraries imported by the notebook plus runtime helpers (`pillow`, `scipy`, `jupyter`):
```bash
python -m venv .venv
# On Windows PowerShell: .venv\Scripts\Activate.ps1
# On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Prepare the Dataset & Configure Paths
1. Download the 3-class Rice Leaf Diseases dataset (`Bacterial leaf blight/`, `Brown spot/`, `Leaf smut/`, e.g. from [UCI ML Repository ID 486](https://doi.org/10.24432/C5R013)) into a local folder such as `dataset/rice_leaf_diseases/`.
2. Open [`rice_leaf_disease_detection.ipynb`](rice_leaf_disease_detection.ipynb):
   - When running **locally** (outside Google Colab), skip Cell 0 (`from google.colab import drive`).
   - Update `DATA_DIR` in Cell 2 and the sample image paths in Cells 12 and 13 to match your local dataset path.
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
