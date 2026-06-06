# Enhanced Alzheimer's Disease Detection using VGG16-MobileNetV2 Ensemble

## Overview

Alzheimer's Disease (AD) is a progressive neurodegenerative disorder that affects memory, cognitive abilities, and daily functioning. Early and accurate diagnosis is critical for effective treatment and patient care.

This project presents a deep learning-based framework for Alzheimer's Disease classification from MRI brain scans. The proposed approach combines advanced image enhancement techniques with transfer learning and ensemble learning to improve diagnostic performance.

The framework utilizes CLAHE (Contrast Limited Adaptive Histogram Equalization) for image enhancement, followed by feature extraction using VGG16 and MobileNetV2. Extracted features are fused and classified using an ECOC-SVM classifier for multi-class Alzheimer's stage prediction.

---

## Features

* MRI-based Alzheimer's Disease Detection
* CLAHE Image Enhancement
* Transfer Learning with VGG16
* Transfer Learning with MobileNetV2
* Feature-Level Ensemble Learning
* ECOC-SVM Classification
* Multi-Class Disease Stage Prediction
* Performance Evaluation using Accuracy, Precision, Recall, and F1-Score

---

## Dataset

The dataset consists of brain MRI images categorized into four Alzheimer's disease stages:

* NonDemented
* VeryMildDemented
* MildDemented
* ModerateDemented

Dataset Structure:

dataset/

├── NonDemented/

├── VeryMildDemented/

├── MildDemented/

└── ModerateDemented/

---

## Methodology

### 1. Image Preprocessing

MRI scans are enhanced using:

* Contrast Limited Adaptive Histogram Equalization (CLAHE)
* Image normalization and resizing
* Optional ESRGAN-based super-resolution enhancement

The preprocessing stage improves image quality and highlights subtle anatomical changes associated with Alzheimer's Disease.

### 2. Feature Extraction

Two pre-trained deep learning architectures are used:

#### VGG16

* Deep convolutional neural network
* Robust feature extraction capabilities
* Transfer learning-based implementation

#### MobileNetV2

* Lightweight and computationally efficient architecture
* Depthwise separable convolutions
* Reduced model complexity

### 3. Ensemble Learning

Features extracted from VGG16 and MobileNetV2 are concatenated to create a unified feature representation.

This feature-level ensemble combines:

* VGG16's strong feature extraction ability
* MobileNetV2's efficiency and complementary representations

### 4. Classification

The final feature vector is classified using:

* ECOC (Error Correcting Output Codes)
* Support Vector Machine (SVM)

for multi-class Alzheimer's disease stage prediction.

---

## System Architecture

MRI Images

↓

CLAHE Enhancement

↓

Image Preprocessing

↓

VGG16 Feature Extraction

*

MobileNetV2 Feature Extraction

↓

Feature Fusion

↓

ECOC-SVM Classifier

↓

Alzheimer's Stage Prediction

---

## Technologies Used

* MATLAB
* Deep Learning Toolbox
* Image Processing Toolbox
* VGG16
* MobileNetV2
* ECOC-SVM
* Transfer Learning
* Medical Image Analysis

---

## Performance Metrics

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix
* Macro-Average Metrics

---

## Project Structure

alzheimers-detection-vgg16-mobilenetv2/

├── README.md

├── dataset/

├── matlab_code/

│ ├── ensemble_enhan.m

│ ├── full_pipeline_vgg16_ecoc.m

│ ├── mobilenetv2_metrics_no_enhancement.m

│ ├── vgg16_metrics_no_enhancement.m

│ └── full_pipeline_mobilenetv2_ecoc.m

│

├── report/

│ └── minor_project_report.pdf

│

├── results/

│ ├── confusion_matrix.png

│ ├── accuracy_plots.png

│ └── performance_metrics.png

│

└── screenshots/

---

## Key Contributions

* Developed an end-to-end Alzheimer's Disease classification pipeline.
* Implemented MRI image enhancement using CLAHE.
* Compared VGG16 and MobileNetV2 feature extraction performance.
* Designed a feature-level ensemble framework for improved classification.
* Applied ECOC-SVM for robust multi-class prediction.
* Evaluated model performance using comprehensive classification metrics.

---

## Future Improvements

* Attention-Based Deep Learning Models
* Vision Transformers (ViT)
* Explainable AI using SHAP and LIME
* 3D MRI Analysis
* Clinical Decision Support Integration
* Web-Based Diagnostic Application

---

## Author

Developed as a Deep Learning and Medical Image Analysis project focused on early Alzheimer's Disease detection using MRI scans and ensemble learning techniques.
