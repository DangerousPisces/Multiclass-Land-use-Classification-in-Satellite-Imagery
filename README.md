# COL7680 Assignment 3: Multiclass Land-use Classification

Satellite imagery classification using CNNs and Vision Transformers.

Author: Neelkanth Mishra (2023CS10022)

---

## Setup

```bash
pip install -r requirements.txt
```

Dataset directory should contain:
train.csv, validation.csv, test.csv, label_map.json, and image files.

---

## Task 1.1 — ResNet-18

### Baseline

```bash
python task1_1.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 10 --lr 1e-4 --loss ce
```

### Best Configuration

```bash
python task1_1.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 20 --lr 5e-5 \
    --loss focal --gamma 1.0 --use_scheduler --warmup_epochs 5
```

### Testing

```bash
python test_task1_1.py --data_dir <path_to_dataset> --model_path <path_to_weights>.pth
```

---

## Task 1.2 — SEResNet-18

### Baseline

```bash
python task1_2.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 10 --lr 1e-4 --loss ce
```

### Best Configuration

```bash
python task1_2.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 20 --lr 5e-5 \
    --loss focal --gamma 2.0 --use_scheduler --warmup_epochs 5
```

### Testing

```bash
python test_task1_2.py --data_dir <path_to_dataset> --model_path <path_to_weights>.pth
```

---

## Task 2.1 — DeiT-3 Small

### Baseline

```bash
python task2_1.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 10 --lr 1e-4 --loss ce
```

### Best Configuration

```bash
python task2_1.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 20 --lr 5e-5 \
    --loss focal --gamma 2.0 --use_scheduler --warmup_epochs 5
```

### Testing

```bash
python test_task2_1.py --data_dir <path_to_dataset> --model_path <path_to_weights>.pth
```

---

## Task 2.2 — DeiT-3 Small with Dynamic Tanh (DyT)

### Baseline

```bash
python task2_2.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 10 --lr 1e-4 --loss ce
```

### Best Configuration

```bash
python task2_2.py --data_dir <path_to_dataset> --output_dir <path_to_output> --epochs 20 --lr 5e-5 \
    --loss focal --gamma 1.0 --use_scheduler --warmup_epochs 5
```

### Testing

```bash
python test_task2_2.py --data_dir <path_to_dataset> --model_path <path_to_weights>.pth
```

---

## Task 3.1 — Grad-CAM (ResNet-18 / SEResNet-18)

### One random image per class (default)

```bash
# ResNet-18
python task3_1.py --model_type resnet --weights_path <path_to_weights>.pth \
    --img_dir <path_to_dataset> --output_path visualizations/gradcam_result.png

# SEResNet-18
python task3_1.py --model_type seresnet --weights_path <path_to_weights>.pth \
    --img_dir <path_to_dataset> --output_path visualizations/gradcam_result.png
```

### Specific image index

```bash
python task3_1.py --model_type resnet --weights_path <path_to_weights>.pth \
    --img_dir <path_to_dataset> --img_idx 42 --output_path visualizations/gradcam_result.png
```

---

## Task 3.2 — Attention Maps (DeiT-3)

### One random image per class (default)

```bash
python task3_2.py --weights_path <path_to_weights>.pth \
    --img_dir <path_to_dataset> --output_path visualizations/attention_map.png
```

### Specific image index

```bash
python task3_2.py --weights_path <path_to_weights>.pth \
    --img_dir <path_to_dataset> --img_idx 42 --output_path visualizations/attention_map.png
```

---

## Argument Reference

| Argument        | Default  | Description                     |
| --------------- | -------- | ------------------------------- |
| --data_dir      | required | Path to dataset directory       |
| --batch_size    | 32       | Batch size                      |
| --lr            | 1e-4     | Learning rate                   |
| --epochs        | 10       | Number of training epochs       |
| --loss          | ce       | Loss function: ce or focal      |
| --gamma         | 2.0      | Focal Loss parameter            |
| --alpha         | 1.0      | Focal Loss weighting factor     |
| --use_scheduler | False    | Enable warmup + cosine schedule |
| --warmup_epochs | 3        | Number of warmup epochs         |
