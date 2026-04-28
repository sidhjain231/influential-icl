# CASE: Challenger Arm Sampling for Exemplar Selection

This directory contains the experimental codebase for **CASE (Challenger Arm Sampling for Exemplar selection)**, as detailed in the paper [*Sample Efficient Demonstration Selection for In-Context Learning* (arXiv:2506.08607)](https://arxiv.org/abs/2506.08607).

CASE addresses the challenge of selecting optimal few-shot examples (exemplars) for In-Context Learning (ICL) under context-length budget constraints. It formulates the exemplar selection task as a top-$m$ best arms identification problem within a stochastic linear bandits setting. By maintaining a shortlist of "challenger" arms, CASE drastically reduces sample complexity, requiring fewer LLM evaluations while maintaining state-of-the-art performance.

## Directory Structure

- `Code/`: Contains the primary implementation source files.
  - `main.py`: The entry point for running the baseline experiments.
  - `bandits.py`: Implementations of multi-armed bandit strategies, including linear bandits suitable for the best-arm identification problem.
  - `learners.py` & `betas.py`: Definitions of learner agents and confidence bound scale (beta) mechanisms used for exploration.
  - `problems.py`: Definitions of the exemplar selection problem setups.
  - `data.py`: Handling of underlying datasets for evaluations.
  - `constants.py` & `utils.py`: Shared utilities and configuration constants.
  - `explora_val_dim_new.py`, `compare_complexity_constants.py`: Custom scripts analyzing dimensionality and complexity constants for the subset sampling space.
- `requirements.txt`: Python package dependencies for reproducing the environment.

## Dependencies

Refer to the included `requirements.txt` to install the required libraries. Key dependencies include `numpy`, `scipy`, `scikit-learn`, `matplotlib`, and `pandas`.

You can install the dependencies via:
```bash
pip install -r requirements.txt
```

## Running the Baseline in our Experiments

To use this codebase as a baseline in our evaluation, we made custom modifications to the `data.py` and `problems.py` files to integrate our specific data.

To reproduce our baseline experiment, navigate to the `Code` directory and execute the following command:

```bash
cd Code
python main.py --small_K 20 --data boolq --omega 0.1 --sigma 0.5 --bandit CASE --is_greedy 1 --m 3 --n_simu 10 --epsilon 0.1 --delta 0.05 --small_N 3 --beta Heuristic --mode recommendation
```
