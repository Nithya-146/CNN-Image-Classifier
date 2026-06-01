# 🧠 CIFAR-10 Image Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A complete end-to-end deep learning pipeline — Custom CNN from scratch vs. MobileNetV2 Transfer Learning on CIFAR-10, served through a premium interactive Streamlit app with Grad-CAM visualizations.**

</div>

---

## ✨ Features

- 🏗️ **Custom CNN** — 3-block Conv architecture trained from scratch
- 🔁 **MobileNetV2 Transfer Learning** — 2-phase fine-tuning for superior accuracy
- 🔥 **Grad-CAM** — Gradient-weighted class activation heatmaps for model explainability
- 📊 **Model Comparison** — Side-by-side accuracy, loss, and confusion matrix charts
- 🖥️ **Streamlit App** — Premium dark-themed UI with real-time prediction & visualization
- ⚡ **One-click launcher** — `setup.bat` interactive menu for Windows

---

## 🖼️ App Preview

> Upload any image and get instant CIFAR-10 predictions with Grad-CAM overlays!

The app supports:
- Upload JPG / PNG / WEBP / BMP images
- Compare predictions from both models simultaneously
- Visualize which regions the model focuses on via Grad-CAM heatmaps
- View live training curves and model performance metrics

---

## 🗂️ Project Structure

```
CNN-Image-Classifier/
├── app.py                    # 🖥️  Streamlit application (main UI)
├── train_cnn.py              # 🏗️  Custom CNN training (20 epochs)
├── train_mobilenet.py        # 🔁  MobileNetV2 transfer learning (2-phase)
├── compare_models.py         # 📊  Side-by-side comparison charts
├── gradcam.py                # 🔥  Grad-CAM utility module
├── regenerate_cnn_metrics.py # 🔄  Re-evaluate CNN and save metrics JSON
├── setup.bat                 # ⚡  Windows interactive launcher
├── requirements.txt          # 📦  Python dependencies
├── models/                   # 💾  Saved .keras models + JSON metrics
└── plots/                    # 📈  Generated PNG charts
```

---

## 🚀 Quick Start

### Option A — Interactive Menu (Windows)
```bat
setup.bat
```
Pick from the menu:
```
1. Train CNN from scratch      (train_cnn.py)
2. Train MobileNetV2           (train_mobilenet.py)
3. Compare models              (compare_models.py)
4. Launch Streamlit app        (app.py)
5. Run full pipeline (1+2+3+4)
```

### Option B — Manual Steps
```bash
# 1. Clone the repo
git clone https://github.com/Nithya-146/CNN-Image-Classifier.git
cd CNN-Image-Classifier

# 2. Create & activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train Custom CNN (~15 min CPU / ~3 min GPU)
python train_cnn.py

# 5. Train MobileNetV2 (~20 min CPU / ~5 min GPU)
python train_mobilenet.py

# 6. Generate comparison charts
python compare_models.py

# 7. Launch the Streamlit app
streamlit run app.py
```

---

## 🏗️ Model Architectures

### Custom CNN
| Layer Block | Details |
|---|---|
| **Input** | 32 × 32 × 3 |
| **Block 1** | Conv2D(32) × 2 → BatchNorm → MaxPool → Dropout(0.25) |
| **Block 2** | Conv2D(64) × 2 → BatchNorm → MaxPool → Dropout(0.25) |
| **Block 3** | Conv2D(128) × 2 → BatchNorm → MaxPool → Dropout(0.40) |
| **Head** | Flatten → Dense(512) → BatchNorm → Dropout(0.5) → Dense(10, softmax) |

### MobileNetV2 Transfer Learning
| Phase | Epochs | Description |
|---|---|---|
| **Phase 1** | 10 | Base frozen → train custom head only |
| **Phase 2** | 10 | Unfreeze last 30 layers → fine-tune with LR = 1e-5 |
| **Input** | 96 × 96 × 3 (upscaled from 32 × 32) |

---

## 🔥 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the image regions that most influenced the model's prediction:

- ✅ Auto-detects the last convolutional layer
- ✅ Computes gradient-weighted activation maps
- ✅ Overlays heatmap on original image with configurable alpha
- ✅ Works for both Custom CNN and MobileNetV2

---

## 📊 Expected Results

| Model | Test Accuracy | Parameters |
|---|---|---|
| **Custom CNN** | ~68–84% | ~2.4M |
| **MobileNetV2** | ~88–93% | ~3.4M |
| **Improvement** | **+5–10%** | Transfer Learning advantage |

> Results vary by hardware and training duration. GPU strongly recommended.

---

## 📦 CIFAR-10 Classes

| # | Class | # | Class |
|---|---|---|---|
| 0 | ✈️ Airplane | 5 | 🐶 Dog |
| 1 | 🚗 Automobile | 6 | 🐸 Frog |
| 2 | 🐦 Bird | 7 | 🐴 Horse |
| 3 | 🐱 Cat | 8 | 🚢 Ship |
| 4 | 🦌 Deer | 9 | 🚚 Truck |

> The CIFAR-10 dataset contains **60,000 images** (50K train + 10K test) at 32×32 pixels across these 10 classes.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **TensorFlow / Keras** | Model training & inference |
| **Streamlit** | Interactive web application |
| **OpenCV** | Image processing for Grad-CAM |
| **Plotly** | Interactive charts |
| **scikit-learn** | Metrics & confusion matrix |
| **Matplotlib / Seaborn** | Training curve plots |

---

## 📁 Dependencies

```
tensorflow>=2.12.0
numpy>=1.23.0
matplotlib>=3.7.0
scikit-learn>=1.2.0
streamlit>=1.28.0
Pillow>=9.5.0
opencv-python-headless>=4.7.0
plotly>=5.14.0
pandas>=2.0.0
seaborn>=0.12.0
```

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

<div align="center">
Made with ❤️ using TensorFlow & Streamlit
</div>
