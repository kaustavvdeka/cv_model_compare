# Plant Leaf Classification (Potato vs. Tomato)

A deep learning image classification project comparing a custom CNN and 9 pretrained transfer learning architectures on potato and tomato leaf images.

## Dataset

Expected directory structure under `crop_dataset/Data/`:

```text
crop_dataset/
└── Data/
    ├── train/
    │   ├── potato/  (22,168 images)
    │   └── tomato/  (34,654 images)
    ├── val/
    │   ├── potato/  (2,771 images)
    │   └── tomato/  (4,331 images)
    └── test/
        ├── potato/  (2,771 images)
        └── tomato/  (4,333 images)
```

- **Total images:** 71,028 (`27,710` potato, `43,318` tomato)
- **Class imbalance:** ~1 : 1.56 (handled during training with `compute_class_weight`)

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

| Model | Best Epoch | Train Acc | Val Acc | Test Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CustomCNN | 5 | 0.9725 | 0.9742 | 0.9758 | 0.9747 |
| VGG16 | 4 | 0.9920 | 0.9932 | 0.9931 | 0.9928 |
| ResNet50 | 5 | 0.9987 | 0.9976 | 0.9982 | 0.9981 |
| MobileNetV2 | 5 | 0.9967 | 0.9932 | 0.9941 | 0.9938 |
| MobileNetV3Large | 5 | 0.9985 | 0.9972 | 0.9972 | 0.9970 |
| MobileNetV3Small | 5 | 0.9963 | 0.9946 | 0.9954 | 0.9951 |
| EfficientNetB0 | 3 | 0.9965 | 0.9975 | 0.9955 | 0.9953 |
| DenseNet121 | 5 | 0.9942 | 0.9961 | 0.9959 | 0.9957 |
| InceptionV3 | 4 | 0.9796 | 0.9830 | 0.9855 | 0.9848 |
| EfficientNetV2B0 | 5 | 0.9969 | 0.9972 | 0.9976 | 0.9975 |

## Setup & Usage

1. Place the dataset in `crop_dataset/Data/` with `train/`, `val/`, and `test/` splits.
2. Launch Jupyter from the project root directory and open `Multi_Models.ipynb`.
3. Run all cells. Required Python packages (`scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `tensorflow`) are installed/imported in the first cells.
4. Outputs (`.keras` checkpoints, training curves, confusion matrices, classification reports, and comparison CSVs) are saved to `results/`.
