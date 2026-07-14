checkpoints（baidu）:
通过网盘分享的文件：2026-TGRS-MBTI
链接: https://pan.baidu.com/s/1pJF0zOFJ7C9VW3NqoArmgA 提取码: b6c3 
--来自百度网盘超级会员v8的分享

# MBTI: A Multi-Branch Efficient Fine-Tuning Framework for Hyperspectral Image Classification with Foundation Models

This repository contains the code, data, pretrained weights, and final checkpoints used to reproduce the MBTI results reported in the paper.

## 1. Directory Structure

```text
MBTI-main/
├── checkpoints/
│   ├── pretrained/
│   │   └── spat-vit-base-ultra-checkpoint-1599.pth
│   └── final/
│       ├── mbti_ksc_b70_r8.pt
│       ├── mbti_salinas_b70_r8.pt
│       └── mbti_teafarm_b35_r8.pt
├── data/
│   ├── KSC.mat
│   ├── KSC_gt.mat
│   ├── Salinas_corrected.mat
│   ├── Salinas_gt.mat
│   ├── FangluTeaFarm.mat
│   └── FangluTeaFarm_gt.mat
├── model/
├── mmcv_custom/
├── scripts/
│   ├── evaluate_final.py
│   ├── train_final.py
│   ├── train_ksc.py
│   ├── train_salinas.py
│   └── train_teafarm.py
└── requirements.txt
```

## 2. Environment

The experiments were run with PyTorch and CUDA. The exact package list is provided in `requirements.txt`.

Recommended environment:

```bash
conda create -n mbti python=3.9 -y
conda activate mbti
pip install -r requirements.txt
```

Important tested packages:

```text
torch==2.7.0+cu126
torchvision==0.22.0+cu126
numpy==1.26.4
scipy==1.13.1
scikit-learn==1.6.1
mmengine==0.10.7
peft==0.17.1
timm==1.0.20
spectral==0.24
```

If your CUDA version differs, install the matching PyTorch build first, then install the remaining packages.

## 3. Final Configurations

The paper uses 10 labeled samples per class for training and evaluates the final model on all labeled pixels.

| Dataset | Bands per branch | Branches | LoRA rank | Final checkpoint |
|---|---:|---:|---:|---|
| KSC | 70 | 3 | 8 | `checkpoints/final/mbti_ksc_b70_r8.pt` |
| Salinas | 70 | 3 | 8 | `checkpoints/final/mbti_salinas_b70_r8.pt` |
| FangluTeaFarm | 35 | 3 | 8 | `checkpoints/final/mbti_teafarm_b35_r8.pt` |

## 4. Evaluate Final Checkpoints

Evaluate all datasets:

```bash
python scripts/evaluate_final.py --dataset all --gpu 0
```

Evaluate one dataset:

```bash
python scripts/evaluate_final.py --dataset ksc --gpu 0
python scripts/evaluate_final.py --dataset salinas --gpu 0
python scripts/evaluate_final.py --dataset teafarm --gpu 0
```

Expected all-labeled-pixel results:

| Dataset | OA (%) | AA (%) | Kappa (%) |
|---|---:|---:|---:|
| KSC | 99.16 | 99.26 | 99.06 |
| Salinas | 96.68 | 97.15 | 96.31 |
| FangluTeaFarm | 95.65 | 94.59 | 93.66 |

Minor numerical differences can occur across GPU models, CUDA versions, and PyTorch versions.

## 5. Train with the Paper Settings

Training can be launched with:

```bash
python scripts/train_final.py --dataset ksc --gpu 0
python scripts/train_final.py --dataset salinas --gpu 0
python scripts/train_final.py --dataset teafarm --gpu 0
```

By default, this writes checkpoints to `checkpoints/final/`. To avoid overwriting released checkpoints, pass a custom output path:

```bash
python scripts/train_final.py --dataset ksc --gpu 0 --output checkpoints/final/retrain_ksc.pt
```

The training scripts use the following environment variables internally:

```text
MBTI_GPU
MBTI_BANDS_PER_BRANCH
MBTI_LORA_R
MBTI_WEIGHT_PATH
MBTI_ATTENTION_DIR
```

## 6. Notes for Reproducibility

- The pretrained HyperSIGMA spatial encoder checkpoint must be placed at `checkpoints/pretrained/spat-vit-base-ultra-checkpoint-1599.pth`.
- Dataset `.mat` files must be placed under `data/` with the names shown above.
