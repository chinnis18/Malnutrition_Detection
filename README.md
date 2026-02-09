# 🥗 Multimodal Malnutrition Detection using Deep Learning & Machine Learning

This project presents an **AI-powered Malnutrition Detection System** that combines **facial/body images** and **clinical-style tabular features** to predict both **binary malnutrition status** and **severity level** (Mild / Moderate / Severe).  
The system follows a **multimodal learning approach**, integrating **CNN-based image embeddings** with **rule-based and machine learning severity analysis**.

---

## 🚀 Key Features

- 📸 Facial & body image analysis
- 📊 Tabular symptom-based feature modeling
- 🧠 Multimodal learning (Image + CSV data)
- ⚖️ Binary classification: Healthy vs Malnourished
- 📈 Multi-class severity detection: Mild / Moderate / Severe
- 🧪 WHO-inspired severity scoring logic
- 🔍 Single-image prediction with confidence score
- 📉 Visualization of training metrics

---

## 🛠️ Tech Stack

- Python  
- PyTorch  
- Torchvision  
- Scikit-learn  
- Pandas & NumPy  
- Matplotlib & Seaborn  
- Google Colab  

---

## 📂 Dataset Description

### 🔹 Image Data
- Facial and body images of children
- Two main categories:
  - `Healthy`
  - `Non-Healthy / Malnourished`

### 🔹 Tabular Data (CSV)
Each image is associated with **clinically inspired features**, such as:
- Sunken cheeks
- Prominent bones
- Hair thinning
- Muscle wasting
- Distended abdomen
- Body posture
- Eye and skin condition

Values: `Yes / No / Unknown`

---

## 🔄 Project Workflow

1. Mount dataset from Google Drive  
2. Image preprocessing & augmentation  
3. CSV generation for facial & body indicators  
4. Train–validation dataset merging  
5. Intelligent missing-value imputation using Decision Trees  
6. Severity score computation (rule-based)  
7. Binary & multi-class label generation  
8. Multimodal feature fusion  
9. Deep learning model training  
10. Evaluation & prediction  

---

## 🧠 Severity Logic (WHO-Inspired)

Severity score is computed as:

Severity Score =
2 × Severe Features

1 × Moderate Features
− 1 × Healthy Features


Severity Mapping:
- `Score ≥ 5` → **Severe**
- `2 ≤ Score < 5` → **Moderate**
- `Score < 2` → **Mild**

Binary Mapping:
- **Malnourished** → Moderate or Severe
- **Healthy** → Mild

---

## 🧠 Models Used

### 🔹 Image Feature Extraction
- ResNet18
- ResNet50
- ResNet152 (ImageNet pretrained)

### 🔹 Multimodal Classifier
- Fully Connected Neural Network (MLP)
- Batch Normalization
- Dropout Regularization
- Label Smoothing

---

## 📊 Evaluation Metrics

- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  
- Training vs Validation Accuracy  
- Training vs Validation Loss  


