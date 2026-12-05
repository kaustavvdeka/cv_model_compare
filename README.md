# Plant Leaf Disease Classification (19 Classes)

A deep learning image classification project comparing a custom CNN and 9 pretrained transfer learning architectures across 19 potato and tomato leaf disease categories.

## Dataset

Expected directory structure under `crop_dataset/Data/`:

```text
crop_dataset/
└── Data/
    ├── train/  (55,673 images across 19 classes)
    ├── val/    (6,962 images across 19 classes)
    └── test/   (6,962 images across 19 classes)
```

- **Total images:** 69,597 (`19` disease classes)
- **Potato classes (9):** `Potato___Bacterial_Soft_Rot`, `Potato___Early_blight`, `Potato___Early_leaf_spot`, `Potato___Late_blight`, `Potato___Late_leaf_spot`, `Potato___Viral_Leaf_Roll`, `Potato___Viral_PVX`, `Potato___Viral_PVY`, `Potato___healthy`
- **Tomato classes (10):** `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Septoria_leaf_spot`, `Tomato___Spider_mites_Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy`
- **Class imbalance:** Handled during training with `compute_class_weight("balanced", ...)`

## Models Compared

Implemented in [Multi_Models.ipynb](Multi_Models.ipynb):

- `CustomCNN`
- `VGG16`
- `ResNet50`
- `MobileNetV2`
- `MobileNetV3Large`
- `MobileNetV3Small`
- `EfficientNetB0`
- `DenseNet121`
- `InceptionV3`
- `EfficientNetV2B0`

## Results Summary

### Initial Training (Frozen Base / CustomCNN)

| Model | Best Epoch | Train Acc | Val Acc | Test Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet50 | 5 | 0.8519 | 0.8788 | 0.8785 | 0.8269 |
| EfficientNetV2B0 | 5 | 0.8481 | 0.8722 | 0.8716 | 0.8237 |
| EfficientNetB0 | 5 | 0.8303 | 0.8671 | 0.8693 | 0.8153 |
| MobileNetV3Large | 5 | 0.8330 | 0.8587 | 0.8621 | 0.8065 |
| MobileNetV3Small | 5 | 0.8374 | 0.8582 | 0.8565 | 0.8064 |
| DenseNet121 | 5 | 0.8283 | 0.8519 | 0.8544 | 0.8015 |
| MobileNetV2 | 5 | 0.8187 | 0.8420 | 0.8409 | 0.7860 |
| VGG16 | 5 | 0.7725 | 0.8284 | 0.8295 | 0.7764 |
| CustomCNN | 4 | 0.7001 | 0.7517 | 0.7616 | 0.7104 |
| InceptionV3 | 3 | 0.6468 | 0.7294 | 0.7383 | 0.6823 |

### Fine-Tuning Top 2 Models

| Model | Val Acc | Test Acc | Precision | Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet50 | 0.8860 | 0.8858 | 0.8626 | 0.8166 | 0.8339 |
| EfficientNetV2B0 | 0.8788 | 0.8779 | 0.8622 | 0.8093 | 0.8285 |

## Setup & Usage

1. Place the dataset in `crop_dataset/Data/` with `train/`, `val/`, and `test/` splits organized by disease class folders.
2. Launch Jupyter from the project root directory and open `Multi_Models.ipynb`.
3. Run all cells. Required Python packages (`scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `tensorflow`) are installed/imported in the first cells.
4. Outputs (`.keras` checkpoints, training curves, confusion matrices, classification reports, and comparison CSVs) are saved to `results/`.
