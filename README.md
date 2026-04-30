# Optimizing In-Context Learning Through Influence-Based Exemplar Selection

## Project Summary
The project focuses on improving **In-Context Learning (ICL)** in Large Language Models (LLMs) by selecting demonstration examples (exemplars) based on their **training influence**. The core methodology utilizes **Relative Influence Functions (RelatIF)** calculated via a **surrogate model (BERT-base)** to identify examples that are locally relevant to a test query while remaining globally representative.

## Repository Structure

The code is organized into three main stages:

### 1. [Finetuning](./finetuning/)
Contains scripts and notebooks to fine-tune the surrogate model (BERT-base) on benchmark datasets (MNLI, QNLI, PAWS, BoolQ, QQP, AG News). This is the prerequisite for influence computation.

### 2. [Exemplars](./exemplars/)
Implements various exemplar selection strategies:
- **RelatIF**: The primary influence-based selection method.
- **TracIn**: Dynamic checkpoint-based influence.
- **CASE**: Bandit-based selection.
- **KATE**: KNN-based semantic similarity selection.
- **Random**: Baseline selection.

### 3. [Inferences](./inferences/)
Handles the evaluation phase where selected exemplars are used in few-shot prompts (2, 4, and 8 shots) for target LLMs like **Phi-4**, **Gemma-2-9B**, and **Llama-3.3-70B**.

## Key Concepts
- **Influence Functions**: Estimating the impact of training points on model predictions.
- **Surrogate-to-Target Transfer**: Using a small model (BERT) to select exemplars for large models (Llama).
- **Macro-F1**: The primary metric used for performance evaluation across classification tasks.

## Documentation
For a deep dive into the theoretical background, experimental setup, and results, please refer to the [MTP_Thesis_21CH3AI17_Sidh_Jain.pdf](./MTP_Thesis_21CH3AI17_Sidh_Jain.pdf).
