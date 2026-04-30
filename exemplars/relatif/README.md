# RelatIF: Relative Influence Functions

This directory contains the implementation of **Relative Influence Functions (RelatIF)**, the primary exemplar selection framework proposed in the thesis.

## Overview
Unlike standard influence functions that often select globally influential outliers, RelatIF measures the influence of a training example **relative** to its overall effect on the model. This ensures the selection of exemplars that are locally relevant to a specific test prediction while remaining representative and stable.

## Core Components
- **`relatif_core.py`**: The engine of the framework. It contains the logic for:
    - Computing gradients for both training and test examples.
    - Estimating the Inverse Hessian-Vector Product (IHVP).
    - Calculating the normalized RelatIF scores (Parameter-relative or Loss-relative).
- **`extract_exemplars.py`**: Handles the ranking and selection of exemplars once influence scores are computed. It implements class-balanced selection to ensure label diversity in the final prompt.
- **Dataset Scripts**: Execution scripts for specific datasets that setup the surrogate model and trigger the RelatIF pipeline:
    - `run_relatif_agnews.py`
    - `run_relatif_boolq.py`
    - `run_relatif_mnli.py`
    - `run_relatif_paws.py`
    - `run_relatif_qnli.py`
    - `run_relatif_qqp.py`

## Workflow
1. **Surrogate Fine-tuning**: (Pre-requisite) Fine-tune a BERT-base model on the target dataset.
2. **Compute Influence**: Use `relatif_core.py` and the dataset scripts to build a train-test influence matrix.
3. **Selection**: Use `extract_exemplars.py` to rank examples and save the top indices for each test instance.
4. **Inference**: Use the selected indices in the `inferences/` pipeline to prompt the target LLMs.

## Key Advantages
- **Local Relevance**: Identifies examples that truly support the model's decision on a specific query.
- **Global Stability**: Reduces the dominance of mislabeled or noisy outliers.
- **Efficiency**: Significantly faster and more scalable than dynamic methods like TracIn.
