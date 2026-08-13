# 🔬 Skin Cancer Detection & Classification (HAM10000)

An end-to-end Deep Learning & Computer Vision web application for automated multi-class classification of skin lesions using **Transfer Learning (MobileNetV3Small)** and a **Flask** interface.

---

## 📌 Project Overview

Skin cancer is one of the most common cancer types worldwide. Early and accurate detection significantly increases treatment success rates. This project leverages deep convolutional neural networks trained on dermatoscopic images from the **HAM10000** ("Human Against Machine with 10,000 training images") dataset to classify skin lesions into 7 diagnostic categories.

The application features:
* **Strategic Class Balancing**: Custom oversampling pipeline to address severe dataset imbalance.
* **Transfer Learning & Fine-Tuning**: Pre-trained `MobileNetV3Small` backbone optimized for high precision and efficiency.
* **Web UI Interface**: A lightweight Flask web application allowing users to upload lesion images for instant inference and confidence scoring.

---

## 🦠 Dataset & Target Lesion Classes

The model classifies 7 distinct types of skin lesions present in the HAM10000 dataset:

| Code | Diagnostic Class Name | Description |
| :--- | :--- | :--- |
| `akiec` | **Actinic Keratoses / Bowen's Disease** | Non-invasive intraepithelial carcinoma |
| `bcc` | **Basal Cell Carcinoma** | Common type of skin cancer |
| `bkl` | **Benign Keratosis-like Lesions** | Solar lentigines, seborrheic keratoses, lichen-planus like keratoses |
| `df` | **Dermatofibroma** | Benign skin lesion |
| `mel` | **Melanoma** | Malignant neoplasm of melanocytes |
| `nv` | **Melanocytic Nevi** | Common benign moles |
| `vasc` | **Vascular Lesions** | Cherry angiomas, angiokeratomas, pyogenic granulomas, hemorrhage |

---

## 🚀 Key Features

* **Data Preprocessing & Strategic Oversampling (`prepare_data.py`)**: Stratified splitting (70% train, 15% validation, 15% test) combined with targeted class multiplication to handle extreme class imbalance (e.g. rare classes like `df` and `vasc` vs frequent `nv`).
* **Real-time Data Augmentation (`data_preprocessing.py`)**: Rotation, scaling, shearing, zooming, horizontal flipping, and brightness adjustments.
* **Modern CNN Architecture (`model_architecture.py`)**: `MobileNetV3Small` pre-trained on ImageNet with Global Average Pooling, Batch Normalization, Dropout (0.5), and Dense classification layers.
* **Advanced Training Pipeline (`main.py`)**:
  * Cosine Decay Learning Rate Scheduler
  * Early Stopping & Model Checkpointing (`.keras` format)
  * AdamW optimizer with weight decay
* **Interactive Web Interface (`app.py`)**: Clean Flask web app for live predictions.

---

## 📂 Project Structure

```text
SkinCancerDetection_HAM100000/
├── data/                       # HAM10000 Dataset directory
│   └── HAM10000/
│       ├── HAM10000_metadata.csv
│       ├── train/              # Stratified & oversampled training split
│       ├── validation/         # Validation split
│       └── test/               # Test split
├── models/                     # Saved Keras model files & checkpoints
│   ├── best_cnn_model.keras
│   └── best_finetuned_model.keras
├── results/                    # Generated metrics & plots
│   ├── class_distribution_before.png
│   ├── class_distribution_after_strategic.png
│   ├── cnn_training_history.png
│   └── cnn_confusion_matrix.png
├── src/                        # Source modules
│   ├── __init__.py
│   └── visualization.py        # Matplotlib/Seaborn plotting tools
├── static/                     # Flask static files & user uploads
│   └── uploads/
├── templates/                  # Flask HTML templates
│   └── index.html
├── app.py                      # Flask web application entrypoint
├── config.py                   # Global configuration & hyperparameters
├── data_preprocessing.py       # Data Generators & Augmentation
├── main.py                     # Model training & fine-tuning script
├── model_architecture.py       # MobileNetV3 Transfer Learning network
├── prepare_data.py             # Dataset organizer & strategic oversampler
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
* Python 3.9+ 
* Git

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/SkinCancerDetection_HAM100000.git
cd SkinCancerDetection_HAM100000
```

### 3. Create a Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 How to Run

### Step 1: Download & Prepare Data
1. Download the [HAM10000 Dataset on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).
2. Extract the dataset files into `data/HAM10000/`:
   - `HAM10000_metadata.csv`
   - `HAM10000_images_part_1/`
   - `HAM10000_images_part_2/`
3. Run the data organizer & oversampler:
   ```bash
   python prepare_data.py
   ```

### Step 2: Train & Fine-Tune the Model
Run the main training script to train and fine-tune `MobileNetV3Small`:
```bash
python main.py
```
*The best performing model weights will be automatically saved to `models/best_finetuned_model.keras` and evaluation plots saved to `results/`.*

### Step 3: Launch the Web Application
Start the Flask development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/` to upload lesion images and see predictions!

---

## 📊 Results & Visualizations

Training metrics and confusion matrices are generated during evaluation and saved under `results/`:
* **Class Distribution**: Shows dataset balance before and after strategic oversampling.
* **Training History**: Accuracy and Loss curves across training/validation epochs.
* **Confusion Matrix**: Multi-class breakdown of classification performance on test samples.

---

## ⚠️ Medical Disclaimer

> **IMPORTANT**: This project is intended for educational, research, and portfolio demonstration purposes only. It is **not** a certified medical diagnostic device and should **never** be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.

---

## 👤 Author

Developed with ❤️ by **Anvay**