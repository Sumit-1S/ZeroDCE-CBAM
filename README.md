# 🌙 CBAM Zero-DCE: Lightweight Low-Light Image Enhancement

This repository implements CBAM Zero-DCE, a lightweight deep learning model for low-light image enhancement that combines the Zero-DCE framework with Convolutional Block Attention Module (CBAM).

The goal of this project is to enhance image illumination in extremely dark conditions while maintaining natural colors and structural consistency — all without requiring any paired low-light/high-light datasets.

## 🧩 Overview

The original Zero-DCE learns pixel-wise curve estimation mappings to enhance illumination in low-light images.

Our CBAM-enhanced Zero-DCE integrates attention mechanisms into the network to focus on salient spatial and channel features, improving both visual quality and efficiency.

## 🧠 Key Highlights

✅ Fully unsupervised (no reference images needed)\
✅ Integrated CBAM attention for channel–spatial feature learning\
✅ Lightweight and efficient (few convolutional blocks)\
✅ Uses non-reference loss functions from Zero-DCE++\
✅ Includes Darkness Mask visualization for analysis\
✅ Evaluates with PSNR, SSIM, BRISQUE, and PIQE metrics\

## 🏗️ Directory Structure

Organize your Google Drive or local environment like this:

CBAM_ZeroDCE/\
│\
├─ 📁ZeroDCE-CBAM/\
│&nbsp;&nbsp;&nbsp;&nbsp;├── ExDark/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# ExDark dataset (low-light images)\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;├── Boat/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;├── Building/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;└── ...\
│&nbsp;&nbsp;&nbsp;&nbsp;├── lol_dataset/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# LOL dataset (Low-Light dataset)\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;├── our485/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;├── low/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;└── high/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;└── eval15/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── low/\
│&nbsp;&nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└── high/\
│&nbsp;&nbsp;&nbsp;&nbsp;├── Datasplit/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# text files with train/val/test paths\
│&nbsp;&nbsp;&nbsp;&nbsp;├── Model Weights/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# trained model weights (.h5)\
│&nbsp;&nbsp;&nbsp;&nbsp;├── Enhanced Images/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# results of inference\
│&nbsp;&nbsp;&nbsp;&nbsp;├── Model History/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# training logs or history\
│&nbsp;&nbsp;&nbsp;&nbsp;└── Model Evaluation Results Final/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# quality metrics CSVs\
│\
├── cbam_zero_dce_pipeline.ipynb &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# main code (train, infer, evaluate)\
├── requirements.txt &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# dependencies\
└── README.md &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# documentation\


## ⚙️ Installation & Setup

Step 1: Clone the repository/
git clone https://github.com/<your-username>/CBAM_ZeroDCE.git\
cd CBAM_ZeroDCE\

Step 2: Install dependencies\
pip install tensorflow keras numpy matplotlib pillow pandas tqdm scikit-image piq pypiqe sewar image-quality\

## 📂 Dataset Preparation

Download and extract the datasets:\
ExDark Dataset: Exclusively Dark Dataset\
LOL Dataset: LOL Dataset\

## 🚀 Model Training

Train the model using the provided notebook:

zero_dce_model = ZeroDCE()\
zero_dce_model.compile(learning_rate=1e-4)\

history = zero_dce_model.fit(\
    train_dataset,\
    validation_data=val_dataset,\
    epochs=100,\
    callbacks=[early_stop, checkpoint]\
)


The model uses spatial consistency, exposure control, color constancy, and illumination smoothness losses.

Training progress is tracked and the best model is saved automatically to:

ZeroDCE-CBAM/Model Weights/cbam_zero_dce_best.h5

### 🌗 Darkness Mask Visualization

You can visualize which areas of an image are darker using the DarknessMaskLayer:

![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Visual%20Comparisions/comparison_1_111.png)\
![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Visual%20Comparisions/comparison_14_79.png)\
![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Visual%20Comparisions/comparison_4_22.png)\
![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Visual%20Comparisions/comparison_11_748.png)


### 📈 Model Comparison Summary

Below are the KPI of the suggested model compared to the Base Model

| Model         | Avg PSNR  | Avg SSIM   | Avg BRISQUE ↓  | Avg PIQE ↓  |
|---------------|-----------|------------|----------------|-------------|
| ZeroDCE CBAM  | **25.42** | **0.893**  | **18.1**       | **32.7**    |
| ZeroDCE       | 23.17     | 0.854      | 22.3           | 41.6        |


### 🧮 Example Results

![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Darkness_Mask_Results/2015_00001_combo.jpg)\
![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Darkness_Mask_Results/2015_00007_combo.jpg)\
![alt text](https://github.com/Sumit-1S/ZeroDCE-CBAM/blob/main/Darkness_Mask_Results/2015_00016_combo.jpg)
	
### 📊 Performance Metrics Summary

Metric	Meaning	Target\
PSNR	Peak Signal-to-Noise Ratio	Higher = Better\
SSIM	Structural Similarity Index	Higher = Better\
BRISQUE	Blind Image Quality Metric	Lower = Better\
PIQE	Perception-based Image Quality Metric	Lower = Better

### 👤 Author
Developed by: Sumit Singh\
Institution: Delhi Technological University (DTU)\
Contact: sumitsingh_24dsc20@dtu.ac.in
