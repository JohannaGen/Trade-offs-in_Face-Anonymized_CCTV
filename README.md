# Evaluating Privacy and Accuracy Trade-offs in Face-Anonymized CCTV Pedestrian Counting

Project for **ID2223 Scalable Machine Learning and Deep Learning**, KTH Royal Institute of Technology.  
**Authors:** Johanna Genander and Fanny Nyberg

## Overview

This repository evaluates the trade-off between automated facial anonymization and downstream pedestrian counting on street-level CCTV footage using the MOT17 benchmark. The project investigates two research questions:

1. **Face Blurring Reliability:** How reliably can an automated face detector locate and blur pedestrian faces in street-level CCTV footage?
2. **Impact on Pedestrian Counting:** How does face blurring affect pedestrian counting accuracy, and can fine-tuning on face-blurred footage improve performance?

## Repository Structure

```text
.
├── annotations/
│   ├── development/
│   └── test/
├── configs/
│   ├── data_split.json
│   ├── face_detection_config.json
│   ├── yolo_inference_config.json
│   └── yolo_finetuning_config.json
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_face_detection_blurring.ipynb
│   ├── 03_face_privacy_evaluation.ipynb
│   ├── 04_yolo_baseline.ipynb
│   ├── 05_yolo_finetuning.ipynb
│   └── 06_counting_evaluation.ipynb
├── results/
│   ├── face_detection/
│   └── counting/
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset and Data Handling

- **Dataset:** [MOT17](https://motchallenge.net/data/MOT17/), retrieved from [Morrison1025/MOT17](https://huggingface.co/datasets/Morrison1025/MOT17) on Hugging Face Hub.
- **Dataset split:** The seven annotated `-FRCNN` sequences are divided at the sequence level into five training sequences (3,741 frames) and two held-out test sequences (1,575 frames) to prevent data leakage.
- **Licence:** MOT17 is used for non-commercial academic purposes under the [CC BY-NC-SA 3.0 licence](https://creativecommons.org/licenses/by-nc-sa/3.0/), subject to the original MOTChallenge terms. Modified image examples, including Gaussian blurring and detection overlays, are subject to the same licence.
- **Data handling:** The original and blurred datasets and model weights are excluded from Git and downloaded or regenerated programmatically. Limited illustrative image examples are retained in the notebooks for academic evaluation. Manual annotations, configurations and experimental results are included in the repository.

## Running the Notebooks

All notebooks are designed to run on Google Colab. A GPU runtime is recommended, particularly for notebooks 04 and 05.

### 1. Repository Setup

Clone the repository into the Colab runtime:

```python
!git clone https://github.com/JohannaGen/Trade-offs-in_Face-Anonymized_CCTV.git /content/Trade-offs-in_Face-Anonymized_CCTV
```

### 2. Install Dependencies

```python
%pip install -r /content/Trade-offs-in_Face-Anonymized_CCTV/requirements.txt
```

### 3. Execution Order

Run the notebooks sequentially in the same Colab runtime:

1. **Data Preparation:** Downloads the MOT17 dataset and establishes the sequence-level split.
2. **Face Detection and Blurring:** Applies YuNet face detection and Gaussian blurring at three strengths (0.10, 0.20 and 0.40), generating blurred datasets and a detection manifest.
3. **Face Privacy Evaluation:** Reproduces the frozen confidence threshold (0.30) using 25 manually annotated development frames and evaluates face detection and spatial blur coverage on 50 held-out test frames.
4. **Pretrained YOLO Baseline:** Evaluates pretrained YOLO11n on original test images (Setup 1).
5. **Blurred Evaluation and YOLO Fine-Tuning:** Evaluates pretrained YOLO11n on blurred test images (Setup 2), fine-tunes the model on four blurred training sequences with MOT17-10 as validation, and evaluates the fine-tuned model (Setup 3).
6. **Pedestrian Counting Accuracy Evaluation:** Compares MAE and RMSE across all seven evaluation configurations and generates the final results and figures.

### 4. Runtime Storage

The notebooks store datasets, configurations, models and results under `/content/`. Intermediate outputs are reused by subsequent notebooks.

If the runtime is reset, the required files must be restored or regenerated. The blurred datasets and detection manifest must originate from the same preprocessing run.

## Main Results

### Face Blurring Reliability

Evaluation on 50 test frames containing 559 manually annotated face instances:

| Metric | Result |
|---|---:|
| Precision | 52.74% |
| Recall | 80.86% |
| F2 | 0.731 |
| Mean spatial blur coverage | 82.23% |
| Successful coverage (≥ 90%) | 52.42% |
| Partial coverage | 39.71% |
| Zero coverage | 7.87% |

### Pedestrian Counting Accuracy

Evaluation on 1,575 held-out test frames per configuration:

| Setup | Blur strength | MAE | RMSE |
|---|---|---:|---:|
| Setup 1 | Original | 20.08 | 24.03 |
| Setup 2 | Weak | 20.04 | 23.99 |
| Setup 2 | Medium | 19.97 | 23.91 |
| Setup 2 | Strong | 19.99 | 23.94 |
| Setup 3 | Weak | 17.32 | 20.17 |
| Setup 3 | Medium | 17.39 | 20.20 |
| Setup 3 | Strong | 17.47 | 20.34 |

Detailed results and figures are available in `results/face_detection/` and `results/counting/`.

## Key Takeaways

- **Face blurring reliability:** Automated face detection provides substantial but incomplete spatial coverage. Only 52.42% of annotated faces reach the successful coverage threshold. Spatial coverage does not directly measure identity concealment.
- **Impact of blurring:** Face-localized Gaussian blurring has negligible impact on pretrained pedestrian counting accuracy across the evaluated blur strengths.
- **Impact of fine-tuning:** Fine-tuning reduces overall MAE by approximately 13–14% relative to the original baseline. However, its benefits are scene-dependent.

The findings are limited to the evaluated sequences and experimental configurations.

## Dataset Attribution

P. Dendorfer et al., "MOTChallenge: A Benchmark for Single-Camera Multiple Target Tracking," *International Journal of Computer Vision*, vol. 129, pp. 845–881, 2021.

- [Original MOT17 dataset](https://motchallenge.net/data/MOT17/)
- [Hugging Face dataset mirror](https://huggingface.co/datasets/Morrison1025/MOT17)
- [CC BY-NC-SA 3.0 licence](https://creativecommons.org/licenses/by-nc-sa/3.0/)