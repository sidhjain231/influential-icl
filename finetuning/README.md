# Fine-tuning Surrogate Models

This directory contains the scripts and Jupyter notebooks used to fine-tune the surrogate models (primarily **BERT-base**) on various benchmark datasets.

## Purpose
In the influence-based exemplar selection framework, computing influence directly on massive Large Language Models (LLMs) is computationally prohibitive. Instead, a smaller surrogate model is fine-tuned to learn the task-specific decision boundaries. The gradients and Hessians of this surrogate model are then used to estimate the influence of training examples.

## Contents
- **Notebooks (`.ipynb`)**: Fine-tuning implementations for AG News, BoolQ, and QQP.
- **Python Scripts (`.py`)**: Fine-tuning implementations for MNLI, PAWS, and QNLI.
- **`utils.py`**: Shared utility functions for data loading, preprocessing, and model training.

## Datasets Covered
- **MNLI/QNLI**: Natural Language Inference.
- **PAWS/QQP**: Paraphrase Identification.
- **BoolQ**: Binary Question Answering.
- **AG News**: Topic Classification.

## Workflow
1. Load the pre-trained BERT-base model.
2. Preprocess the dataset.
3. Fine-tune the model for a few epochs (typically 4-10) using task-specific labels.
4. Save the fine-tuned checkpoints for subsequent influence computation.
