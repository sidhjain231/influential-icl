# LLM Inference and Evaluation

This directory contains the scripts used to perform few-shot inference on target Large Language Models (LLMs) and evaluate the effectiveness of different exemplar selection methods.

## Overview
Once exemplars are selected using the methods in the `exemplars/` directory, they are used to prompt various LLMs. This folder handles the prompt construction, model querying, and performance measurement (Macro-F1).

## Structure
The directory is organized by the selection strategy used to generate the prompts:
- **`relatif/`**: Inference results using RelatIF-selected exemplars.
- **`tracin/`**: Inference results using TracIn-selected exemplars.
- **`case/`**: Inference results using CASE-selected exemplars.
- **`kate/`**: Inference results using KATE-selected exemplars.
- **`llmr/`**: Inference results using LLM-Retriever (LLM-R) selected exemplars.
- **`random/`**: Baseline inference results using randomly selected exemplars.

## Target Models
The inference scripts are designed for various open-source LLMs, including:
- **Phi-4**
- **Gemma-2-9B**
- **Llama-3.3-70B**

## Workflow
1. **Load Exemplars**: Read the indices of the selected training examples.
2. **Construct Prompts**: Format the exemplars and the test query into a natural language prompt using a fixed template (e.g., Passage/Question/Answer).
3. **Query LLM**: Use greedy decoding to get deterministic predictions from the target model.
4. **Evaluate**: Compare the LLM's predictions against the ground truth labels and report the **Macro-F1 score**.

## Shots Configuration
Inference is typically performed and compared across different few-shot settings:
- **2-shot**
- **4-shot**
- **8-shot**
