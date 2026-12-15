# Evaluating Privacy and Accuracy Trade-offs in Face-Anonymized CCTV Pedestrian Counting

Project for **ID2223 Scalable Machine Learning and Deep Learning**, KTH Royal Institute of Technology.  
**Authors:** Johanna Genander and Fanny Nyberg

## Overview

This repository evaluates the trade-off between automated facial anonymization and downstream pedestrian counting on street-level CCTV footage using the MOT17 benchmark (`Morrison1025/MOT17`). Specifically, the project investigates two questions:

1. **Face Blurring Reliability:** How reliably can an automated face detector locate and blur pedestrian faces in street-level CCTV footage?
2. **Impact on Pedestrian Counting:** How much does blurring faces reduce the counting accuracy of a pedestrian detector, and can fine-tuning the model on face-blurred footage recover that accuracy?

## Repository Structure

```text
.
├── annotations/
│   ├── development/                # 25 sampled training frames & CVAT face annotations (97 faces)
│   └── test/                       # 50 sampled test frames & CVAT face annotations (559 faces)
├── configs/
│   ├── data_split.json             # 5-train / 2-test video-sequence split
│   ├── face_detection_config.json  # Frozen YuNet settings (confidence threshold = 0.30)
│   └── pedestrian_counting_config.json  # Locked YOLO inference & fine-tuning settings
├── notebooks/
│   ├── 01_data_preparation.ipynb       # Dataset inspection and sequence-level split
│   ├── 02_face_detection_blurring.ipynb # YuNet detection and Gaussian blurring pipeline
│   ├── 03_face_privacy_evaluation.ipynb # CVAT threshold selection and test blur coverage
│   ├── 04_yolo_baseline.ipynb          # Setup 1: pretrained YOLO on original test sequences
│   ├── 05_yolo_finetuning.ipynb        # Setup 2 (blurred pretrained) & Setup 3 (fine-tuned)
│   └── 06_counting_evaluation.ipynb    # Combined MAE/RMSE evaluation and figures
├── results/
│   ├── face_detection/             # Privacy evaluation CSVs, configs, and figures
│   └── pedestrian_counting/        # Counting evaluation CSV and figures
├── requirements.txt
└── README.md
```

## Dataset and Reproducibility

- **Dataset:** MOT17 (`Morrison1025/MOT17` on Hugging Face Hub). The seven annotated `-FRCNN` sequences are split at the video-sequence level (`configs/data_split.json`) into five training sequences (`MOT17-02`, `05`, `10`, `11`, `13`; 3,741 frames) and two held-out test sequences (`MOT17-04`, `09`; 1,575 frames) to prevent data leakage.
- **Data handling:** Surveillance images and trained model weights are excluded from Git and downloaded or regenerated programmatically on Google Colab.

## Running the Notebooks

All notebooks are designed to run on Google Colab. Install dependencies with:

```bash
pip install -r requirements.txt
```

Recommended execution order:

1. `notebooks/01_data_preparation.ipynb` — downloads the seven MOT17 `-FRCNN` sequences and verifies the sequence split.
2. `notebooks/02_face_detection_blurring.ipynb` — runs YuNet (`face_detection_yunet_2023mar.onnx`), validates spatial confinement of Gaussian blurring (`weak=0.10`, `medium=0.20`, `strong=0.40`), and generates the detection manifest (`face_detections.jsonl`).
3. `notebooks/03_face_privacy_evaluation.ipynb` — selects the YuNet confidence threshold (`0.30`, maximizing F2 on 25 CVAT-annotated development frames) and evaluates detection recall and spatial blur coverage on 50 CVAT-annotated test frames.
4. `notebooks/04_yolo_baseline.ipynb` *(GPU recommended)* — parses MOT17 pedestrian ground truth (`valid == 1`, `class_id == 1`) and evaluates pretrained `yolo11n.pt` on the two unmodified test sequences (**Setup 1**).
5. `notebooks/05_yolo_finetuning.ipynb` *(GPU recommended)* — applies the frozen YuNet detections (`face_detections.jsonl`) and Gaussian blur function to evaluate pretrained `yolo11n.pt` on blurred test images (**Setup 2**), then fine-tunes `yolo11n.pt` on four blurred training sequences (with `MOT17-10-FRCNN` as validation) and evaluates on the blurred test sequences (**Setup 3**).
6. `notebooks/06_counting_evaluation.ipynb` — aggregates MAE and RMSE across all seven evaluation configurations and exports the summary table and plots to `results/pedestrian_counting/`.

**Notes on reproducing across sessions:** `configs/face_detection_config.json` already stores the frozen YuNet threshold (`0.30`), so running `01` → `02` generates `face_detections.jsonl` needed by both `03` and `05`. Notebooks `05` and `06` use Google Drive paths to persist intermediate files (`face_detections.jsonl`, per-frame prediction CSVs, and `best.pt`) across Colab sessions; when reproducing in your own environment, update those paths to your own Drive folder or read directly from `/content/results/` within a single Colab session.

## Main Results

- **Face Blurring Reliability** (`results/face_detection/privacy_results.csv`, 50 test frames, 559 annotated faces): overall face detection recall was **80.9%** (precision **52.7%**, F2 **0.731**) with **82.2%** mean spatial blur coverage (**52.4%** covered ≥ 90%, **39.7%** partially covered, **7.9%** missed).
- **Pedestrian Counting Accuracy** (`results/pedestrian_counting/counting_results.csv`, 1,575 test frames):
  - **Setup 1 (Original Baseline):** MAE **20.08**, RMSE **24.03** (`MOT17-04`: MAE 29.25; `MOT17-09`: MAE 1.73).
  - **Setup 2 (Blurred, Before Fine-Tuning):** MAE **20.04** (weak), **19.97** (medium), **19.99** (strong); RMSE **23.91–23.99**.
  - **Setup 3 (Blurred, After Fine-Tuning):** MAE **21.14** (weak), **21.09** (medium), **21.17** (strong); RMSE **25.35–25.49**.

**Key takeaways:**
- **Face blurring reliability (RQ1):** Only **52.4%** of annotated test faces reached the ≥ 90% coverage threshold, while **39.7%** were only partially covered and **7.9%** were completely missed (**47.6%** combined not fully covered).
- **Impact on pedestrian counting (RQ2):** Face-localized Gaussian blurring had minimal impact on pretrained YOLO counting accuracy across blur strengths, leaving little blur-related degradation to recover. Fine-tuning on only four mostly daytime training sequences (with one sequence held out for validation) slightly worsened test error—likely due to limited scene diversity and overfitting when evaluated on the unseen nighttime scene (`MOT17-04-FRCNN`)—suggesting that pretrained YOLO can be used directly on face-blurred footage without fine-tuning.
