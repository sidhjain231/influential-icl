# Exemplar Selection Methods

This directory contains the core implementations of various strategies used to select demonstrations (exemplars) for In-Context Learning (ICL).

## Overview
The quality of in-context demonstrations significantly impacts LLM performance. This folder provides the tools to calculate influence scores and select the most effective training examples for a given test query.

## Implementation Folders
- **`relatif/`**: Contains scripts to compute **Relative Influence Functions (RelatIF)**. This is the primary method proposed in the thesis, which normalizes an example's local influence against its global effect on the surrogate model.
- **`tracin/`**: Implements **TracIn**, a dynamic influence method that accumulates gradient similarity across multiple training checkpoints.
- **`case/`**: Implements **Challenger Arm Sampling for Exemplar Selection (CASE)**, a stochastic linear bandit approach for combinatorial subset selection.
- **`kate/`**: Implements **KNN-Augmented In-Context Example Selection (KATE)**, which selects exemplars based on semantic similarity using embedding proximity.

## Utility Scripts
- **`random.py`**: A baseline implementation that selects exemplars randomly from the training set.
- **`few-shot.py`**: Utility for structuring and formatting selected exemplars into few-shot prompts.

## Selection Workflow
1. **Compute Scores**: Use a fine-tuned surrogate model to calculate influence/similarity scores for a subset of training data (typically 2000 examples) relative to test queries (typically 1000 queries).
2. **Rank and Select**: Rank examples based on the computed scores. Class-balanced selection is often used to ensure diversity in the prompt.
3. **Save Exemplars**: Output the selected indices for use in the inference pipeline.
