# TracIn

This directory contains implementations for computing **TracIn** (Influence Functions) scores across six datasets. The method estimates the influence of training examples on test set predictions by computing the dot product of their loss gradients at various training checkpoints.

## Overview

The scripts process finetuned BERT checkpoints and compute train-test influence matrices. The resulting matrices are saved as `.npy` files. These trace matrices help us understand which training samples are most influential for specific test predictions.

Supported datasets:
- **AG News** (`tracin_agnews.py`)
- **BoolQ** (`tracin_boolq.py`)
- **MNLI** (`tracin_mnli.py`)
- **QNLI** (`tracin_qnli.py`)
- **QQP** (`tracin_qqp.py`)
- **PAWS** (`tracin_paws.py`)

## Core Components

- `tracin_mat.py`: The core library containing class definitions (e.g., `TracIn_MNLI`, `TracIn_QQP`, `TracInProcessor`) that perform gradient computation, calculate TracIn scores, and build the influence matrices. 
- Dataset-specific execution scripts (e.g., `tracin_agnews.py`) that load the specified dataset, setup the checkpoint paths, instantiate the corresponding TracIn class, and trigger the computation.

## Requirements

The implementations rely on:
- `torch`
- `numpy`
- `transformers` (Hugging Face)
- `datasets` (Hugging Face)
- `tqdm`

## Usage

Before running the scripts, ensure you have your data and model checkpoints prepared. Update the proxy paths in the execution scripts (e.g. `path_to_stratified_data` and `path_to_finetuned_checkpoints`) to correctly point to your local dataset `.csv` files and model checkpoint directories.

```bash
python tracin_agnews.py
```
