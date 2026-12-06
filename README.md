# 🌾 Rice Leaf Disease Detection using CNN & Data Augmentation

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Architecture-Custom%20CNN-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Developer-ddloi-58A6FF?style=for-the-badge&logo=github&logoColor=white" />
</p>

<p align="center">
  An end-to-end Computer Vision & Deep Learning pipeline for automated classification of rice leaf diseases, developed by <strong>Đặng Đại Lợi (<a href="https://github.com/ddloi">@ddloi</a>)</strong>.
</p>

---

## 📌 Executive Summary

Rice is the primary staple crop in Vietnam and Southeast Asia. Early and accurate detection of foliar diseases is critical to safeguarding agricultural yields. This research project implements a full deep learning workflow:
1. **Curates & normalizes** rice leaf images across 4 distinct health categories.
2. **Applies data augmentation** to balance class distribution and prevent overfitting.
3. **Trains a Convolutional Neural Network (CNN)** with BatchNormalization and Dropout regularization.
4. **Evaluates performance** with class-wise Precision, Recall, F1-Score, and Confusion Matrix.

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

## 🏷️ Disease Classification Taxonomy

| Class | Causative Agent | Key Symptoms |
| :--- | :--- | :--- |
| **Healthy** | None | Uniform green leaves, no lesions or discoloration |
| **Bacterial Leaf Blight** | *Xanthomonas oryzae* | Water-soaked to yellowish-white stripes along leaf margins |
| **Brown Spot** | *Bipolaris oryzae* | Small, oval to circular dark brown lesions with yellow halo |
| **Leaf Smut** | *Entyloma oryzae* | Slightly raised angular black spots scattered on leaf blades |

---

## 🏗️ Deep Learning Architecture

```text
Input Image (224 x 224 x 3)
   │
   ├── Conv2D (32 filters, 3x3) ──▶ BatchNorm ──▶ ReLU ──▶ MaxPool2D (2x2)
   ├── Conv2D (64 filters, 3x3) ──▶ BatchNorm ──▶ ReLU ──▶ MaxPool2D (2x2)
   ├── Conv2D (128 filters, 3x3) ──▶ BatchNorm ──▶ ReLU ──▶ MaxPool2D (2x2)
   │
   ├── Flatten
   ├── Dense (256 units) ──▶ ReLU ──▶ Dropout (0.5)
   └── Dense (4 units, Softmax) ──▶ Multi-class Disease Prediction
```

- **Optimizer:** Adam (`lr = 0.001`)
- **Loss Function:** Categorical Cross-Entropy
- **Regularization:** Batch Normalization, Dropout (50%), Data Augmentation

---

## 🚀 Reproduction & How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/ddloi/rice-leaf-disease-cnn.git
cd rice-leaf-disease-cnn
```

### 2. Environment Setup
```bash
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Run Jupyter Notebook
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
