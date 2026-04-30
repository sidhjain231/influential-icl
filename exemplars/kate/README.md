# KATE: KNN-Augmented In-Context Example Selection

This directory contains the implementation of the **KATE** method for exemplar selection.

## Overview
KATE is a retrieval-based strategy that selects in-context examples based on their **semantic similarity** to the test query. The core assumption is that training examples which are close in the embedding space provide the most relevant contextual signals for the LLM to perform the task.

## Contents
- **`kate.py`**: The main script that handles:
    - Loading training and test datasets.
    - Generating dense vector representations (embeddings) for each sentence using a sentence encoder.
    - Performing nearest neighbor search (typically using cosine similarity) to identify the top-$k$ most similar training examples for each test instance.

## Workflow
1. Encode all candidate training examples into an embedding space.
2. For each test query, compute its embedding.
3. Retrieve the $k$ training examples with the highest cosine similarity to the query embedding.
4. Use these examples as demonstrations in the few-shot prompt.

## Limitations
As discussed in the thesis, while KATE is efficient and often outperforms random selection, semantic similarity does not always correlate with actual predictive utility. This motivation leads to the development of influence-based methods like RelatIF.
