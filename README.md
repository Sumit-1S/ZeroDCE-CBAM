🌙 CBAM Zero-DCE: Lightweight Low-Light Image Enhancement

This repository implements CBAM Zero-DCE, a lightweight deep learning model for low-light image enhancement that combines the Zero-DCE framework with Convolutional Block Attention Module (CBAM).
The goal of this project is to enhance image illumination in extremely dark conditions while maintaining natural colors and structural consistency — all without requiring any paired low-light/high-light datasets.

🧩 Overview

The original Zero-DCE learns pixel-wise curve estimation mappings to enhance illumination in low-light images.
Our CBAM-enhanced Zero-DCE integrates attention mechanisms into the network to focus on salient spatial and channel features, improving both visual quality and efficiency.

🧠 Key Highlights

✅ Fully unsupervised (no reference images needed)
✅ Integrated CBAM attention for channel–spatial feature learning
✅ Lightweight and efficient (few convolutional blocks)
✅ Uses non-reference loss functions from Zero-DCE++
✅ Includes Darkness Mask visualization for analysis
✅ Evaluates with PSNR, SSIM, BRISQUE, and PIQE metrics

🏗️ Directory Structure

Organize your Google Drive or local environment like this:

CBAM_ZeroDCE/
│
├── 📁ZeroDCE-CBAM/
│    ├── ExDark/                     # ExDark dataset (low-light images)
│    │   ├── Boat/
│    │   ├── Building/
│    │   └── ...
│    ├── lol_dataset/                # LOL dataset (Low-Light dataset)
│    │   ├── our485/
│    │   │   ├── low/
│    │   │   └── high/
│    │   └── eval15/
│    │       ├── low/
│    │       └── high/
│    ├── Datasplit/                  # text files with train/val/test paths
│    ├── Model Weights/              # trained model weights (.h5)
│    ├── Enhanced Images/            # results of inference
│    ├── Model History/              # training logs or history
│    └── Model Evaluation Results Final/  # quality metrics CSVs
│
├── cbam_zero_dce_pipeline.ipynb            # main code (train, infer, evaluate)
├── requirements.txt                        # dependencies
└── README.md                               # documentation

⚙️ Installation & Setup
Step 1: Clone the repository
git clone https://github.com/<your-username>/CBAM_ZeroDCE.git
cd CBAM_ZeroDCE

Step 2: Install dependencies
pip install tensorflow keras numpy matplotlib pillow pandas tqdm scikit-image piq pypiqe sewar image-quality

📂 Dataset Preparation

Download and extract the datasets:

ExDark Dataset: Exclusively Dark Dataset
LOL Dataset: LOL Dataset

🚀 Model Training

Train the model using the provided notebook:

zero_dce_model = ZeroDCE()
zero_dce_model.compile(learning_rate=1e-4)

history = zero_dce_model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=[early_stop, checkpoint]
)


The model uses spatial consistency, exposure control, color constancy, and illumination smoothness losses.

Training progress is tracked and the best model is saved automatically to:

ZeroDCE-CBAM/Model Weights/cbam_zero_dce_best.h5

💡 Inference

To enhance an image:

from PIL import Image
enhanced_image = infer(Image.open("path/to/image.jpg"))
enhanced_image.show()

Original	Enhanced

	
🌗 Darkness Mask Visualization

You can visualize which areas of an image are darker using the DarknessMaskLayer:

darkness_mask = DarknessMaskLayer()(input_image)

![alt text](ZeroDCE-CBAM\Darkness_Mask_Results\2015_00001_combo.jpg)
![alt text](ZeroDCE-CBAM\Darkness_Mask_Results\2015_00005_combo.jpg)
![alt text](ZeroDCE-CBAM\Darkness_Mask_Results\2015_00008_combo.jpg)

	
	
📊 Model Evaluation

Evaluate model performance using LOL dataset for quality metrics:

!python evaluate_cbam_zerodce.py


The script automatically computes:

Metric	Description	Better When
PSNR	Peak Signal-to-Noise Ratio	Higher
SSIM	Structural Similarity Index	Higher
BRISQUE	Blind/Reference-less Spatial Quality	Lower
PIQE	Perception-based Image Quality Evaluator	Lower

Results are saved to:

ZeroDCE-CBAM/Model Evaluation Results Final/cbam_zerodce_metrics.csv

📈 Model Comparison Summary

You can generate and compare multiple model results:

import pandas as pd
summary_df = pd.read_csv("ZeroDCE-CBAM/Model Evaluation Results Final/model_comparison_summary.csv")
print(summary_df)

| Model         | Avg PSNR  | Avg SSIM   | Avg BRISQUE ↓  | Avg PIQE ↓  |
|---------------|-----------|------------|----------------|-------------|
| ZeroDCE CBAM  | **25.42** | **0.893**  | **18.1**       | **32.7**    |
| ZeroDCE       | 23.17     | 0.854      | 22.3           | 41.6        |


🧮 Example Results
![alt text](ZeroDCE-CBAM\Visual Comparisions\comparison_1_111.png)
![alt text](ZeroDCE-CBAM\Visual Comparisions\comparison_5_23.png)
![alt text](ZeroDCE-CBAM\Visual Comparisions\comparison_9_665.png)	
	
📊 Performance Metrics Summary
Metric	Meaning	Target
PSNR	Peak Signal-to-Noise Ratio	Higher = Better
SSIM	Structural Similarity Index	Higher = Better
BRISQUE	Blind Image Quality Metric	Lower = Better
PIQE	Perception-based Image Quality Metric	Lower = Better

👤 Author
Developed by: Sumit Singh
Institution: Delhi Technological University (DTU)
Contact: sumitsingh_24dsc20@dtu.ac.in

🖼️ Visual Preview
Original	Enhanced	Darkness Mask

	
	

⭐ If you find this useful, please give this repo a star!
📬 Contact for collaboration: sumitsingh_24dsc20@dtu.ac.in