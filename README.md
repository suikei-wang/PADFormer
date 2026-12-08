# PADFormer: Pose-agnostic Anomaly Detection from Sparse View Images
[![Paper](https://img.shields.io/badge/cs.CV-Paper-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2608.04210)
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

<i>This repository contains a re-implementation of the codebase. The initial version is subject to a protected license that restricts redistribution. </i>

**ECCV 2026**
<div>
  <a href="https://suikei-wang.github.io/">Ruiqi Wang</a><sup>1,2*</sup>,
  <a href="https://yi-ming-qian.github.io/">Yiming Qian</a><sup>1</sup>,
  <a href="https://fenggenyu.github.io/">Fenggen Yu</a><sup>1</sup>,
  <a href="https://yuxuan.lu/">Yuxuan Lu</a><sup>3</sup>,
  <a href="https://www.dakuowang.com/">Dakuo Wang</a><sup>3</sup>,
  <a href="https://www2.cs.sfu.ca/~haoz/">Hao Zhang</a><sup>2</sup>,
  <a href="https://sites.google.com/view/drjinghuang">Jing Huang</a><sup>1</sup>
  <br>
  <sup>1</sup>Amazon&emsp;
  <sup>2</sup>Simon Fraser University&emsp;
  <sup>3</sup>Northeastern University
  <br>
  <sup>*</sup><i>Work carried out during an internship at Amazon.</i>
</div>

<div align="center" style="width: 100%; text-align: center; margin:auto;">
    <img style="width:100%" src="./assets/architecture.png">
</div>

**PADFormer** detects anomalies from arbitrary viewpoints using only a few anomaly-free reference views,
without any 3D reconstruction. A ViT is trained only on anomaly-free data to reconstruct a masked query
image from its references, so at test time anomalies are replaced by plausible normal content. Comparing
the query with an ensemble of reconstructions then localizes the defects.

## 🌟 Key Features

- **Sparse-view, pose-agnostic**: works with only a few reference views and needs no camera poses, NeRF or 3D Gaussian Splatting.
- **Dynamic patch selection**: a Spatial Transformer Network aligns the reference features to the query, and each query patch attends only to its top-*k* most similar aligned reference patches.
- **Anomaly-agnostic tokens**: learnable global and position-wise tokens act as a memory of normal appearance.
- **Two-stage training**: within-view self-augmentation is followed by cross-view training, giving one model for all categories of a dataset.
- **Robust scoring**: 15 masked reconstructions, CIELAB error and a variance-based consistency mask.

## 🔗 Table of Contents
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Data Preparation](#-data-preparation)
- [Quick Start](#-quick-start)
- [Training](#️-training)
- [Evaluation](#-evaluation)
- [Acknowledgments](#-acknowledgments)
- [License](#-license)
- [Authors & Contact](#-authors--contact)
- [Citation](#-citation)

## 📁 Repository Structure

```
padformer-release/
├── padformer/
│   ├── model.py          # PADFormer: ViT encoder, STN, top-k patch selection, anomaly-agnostic tokens
│   ├── losses.py         # MSE + VGG-19 perceptual loss
│   ├── data.py           # Training dataset (within-view / cross-view references)
│   └── pos_embed.py      # 2D sin-cos positional embeddings
├── scripts/
│   ├── download.sh       # Dataset and pretrained-weight downloads
│   └── run.sh            # Full pipeline: data lists -> stage 1 -> stage 2 -> evaluation
├── prepare_data.py       # Builds train / test JSON lists
├── train.py              # Training (--stage within | cross)
├── evaluate.py           # Inference + image-AUROC / pixel-AUROC / AUPRO
├── data/                 # Datasets and generated JSON lists (created by the scripts)
└── weights/              # MAE ViT-L and VGG-19 weights (created by the scripts)
```

## 🔧 Installation

```bash
conda create -n padformer python=3.10 -y
conda activate padformer
pip install -r requirements.txt
```

Download the pretrained MAE ViT-L encoder (used to initialise the model) and the VGG-19 weights
(used by the perceptual loss):

```bash
bash scripts/download.sh weights
```

## 📦 Data Preparation

### 1. Download datasets

| Dataset | Task | Command | Location |
|---|---|---|---|
| [MAD-Sim](https://github.com/EricLee0224/PAD) | PAD | `bash scripts/download.sh mad` | `data/MAD-Sim` |
| [PIAD](https://kaichen-yang.github.io/piad) | PAD | `bash scripts/download.sh piad` | `data/PIAD_dataset` |
| [VisA](https://github.com/amazon-science/spot-diff) | FSAD | `bash scripts/download.sh visa` | `data/VisA_pytorch/1cls` |
| [MVTec-AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | FSAD | manual (license acceptance required) | `data/mvtec` |

If a download needs approval or fails, place the dataset by hand in this layout:

```
data/MAD-Sim/<class>/{train/good, test/<defect>, ground_truth/<defect>/<id>_mask.png}
data/PIAD_dataset/{Real,Sim}/{CL,IL}/<class>/{images|train, test/<defect>, ground_truth/<defect>}
data/mvtec/<class>/{train/good, test/<defect>, ground_truth/<defect>}
data/VisA_pytorch/1cls/<class>/{train/good, test/<defect>, ground_truth/<defect>}
```

### 2. Build data lists

N is the number of reference views:

```bash
python prepare_data.py --dataset mad   --root data/MAD-Sim            --num_refs 4
python prepare_data.py --dataset piad  --root data/PIAD_dataset       --num_refs 4
python prepare_data.py --dataset mvtec --root data/mvtec              --num_refs 2
python prepare_data.py --dataset visa  --root data/VisA_pytorch/1cls  --num_refs 2
```

This writes two files:
- `data/<dataset>-<N>-train.json`: every anomaly-free training image is a target, paired with N
  other views of the same object chosen at random.
- `data/<dataset>-<N>-test-<strategy>.json`: every test image with N anomaly-free training views
  as references. `--ref_strategy random` (the default) samples them at random.
  `--ref_strategy nearest` takes the closest training view by pixel MSE plus its neighbouring views.

Each entry is `{"target", "references", "class"}`, and test entries also have `"label"` and `"mask"`.
To evaluate on custom data, write a JSON in the same format.

## 🚀 Quick Start

This runs the whole pipeline (data lists, both training stages, then evaluation) for one dataset
and one N:

```bash
bash scripts/run.sh mad 4 4            # dataset, N reference views, number of GPUs
bash scripts/run.sh mvtec 2 4 random   # optional 4th argument: test reference strategy
```

## 🏋️ Training

Training has two stages. One model is trained per dataset and per N; the example uses MAD-Sim,
4-shot, on 4 GPUs. On a single GPU, use `python train.py ...` instead of `torchrun`.

**Stage 1, within-view.** Each reference is a copy of the query with a random rotation and an
elastic deformation (`--rot_deg 30 --elastic_alpha 50 --elastic_sigma 5`). The model learns to
reconstruct the query from these self-augmented views. This stage starts from the MAE ViT-L encoder.

```bash
torchrun --nproc_per_node=4 train.py --stage within --train_json data/mad-4-train.json \
    --init weights/mae_pretrain_vit_large.pth --epochs 50 --output_dir output/mad-4-within
```

**Stage 2, cross-view.** The references are the other views listed in the training JSON, and
training starts from the stage-1 checkpoint.

```bash
torchrun --nproc_per_node=4 train.py --stage cross --train_json data/mad-4-train.json \
    --init output/mad-4-within/checkpoint-last.pth --epochs 250 --output_dir output/mad-4-cross
```

Main options (defaults follow the paper):

| Argument | Default | Description |
|---|---|---|
| `--model` | `large` | ViT backbone (`base` / `large`) |
| `--mask_ratio` | `0.4` | Fraction of query patches that are masked |
| `--perceptual_weight` | `0.5` | λ in the loss (`0` = MSE only) |
| `--lr` / `--warmup_steps` | `4e-4` / `2500` | Peak learning rate (AdamW, cosine schedule) |
| `--batch_size` | `4` | Batch size per GPU |
| `--resume` | – | Continue an interrupted run |

## 📊 Evaluation

```bash
python evaluate.py --checkpoint output/mad-4-cross/checkpoint-249.pth \
    --test_json data/mad-4-test-random.json --output_dir results/mad-4 --save_vis
```

For each query, the script runs I = 15 reconstructions with random masks. It computes the CIELAB
error against the Gaussian-filtered query and keeps only the regions that vary across passes. It
reports image-AUROC, pixel-AUROC and AUPRO for each class and as a mean, written to
`results/<run>/metrics.json`. `--save_vis` also saves a query / reconstruction / anomaly map /
ground-truth panel for every image.

## 🙏 Acknowledgments

This project builds upon several excellent open-source works:
- **[MAE](https://github.com/facebookresearch/mae)**: pretrained ViT encoder and masked-autoencoder design
- **[CroCo](https://github.com/naver/croco)**: cross-view completion pre-training
- **[PAD / MAD](https://github.com/EricLee0224/PAD)** and **[PIAD](https://kaichen-yang.github.io/piad)**: pose-agnostic anomaly detection benchmarks
- **[MVTec-AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)** and **[VisA](https://github.com/amazon-science/spot-diff)**: few-shot anomaly detection benchmarks

## 📄 License

This project is licensed under [CC BY-NC-SA 4.0](LICENSE) (non-commercial use only). Parts of the
code are adapted from CroCo (CC BY-NC-SA 4.0) and MAE. Each dataset keeps its own license.

## 👨‍💻 Authors & Contact

If you have any queries, feel free to contact: Ruiqi Wang (rwa135@sfu.ca)

## 📚 Citation

```bibtex
@inproceedings{wang2026padformer,
  title={PADFormer: Pose-Agnostic Anomaly Detection from Sparse View Images},
  author={Wang, Ruiqi and Qian, Yiming and Yu, Fenggen and Lu, Yuxuan and Wang, Dakuo and Zhang, Hao and Huang, Jing},
  booktitle={European Conference on Computer Vision},
  pages={187--205},
  year={2026},
  organization={Springer}
}
```
