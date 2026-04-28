import os
import numpy as np
import pandas as pd

# ====== CONFIGURE THESE PATHS ======
INFLUENCE_NPY = "path/to/influence_matrix.npy"       # (2000, 1000)
TRAIN_CSV     = "path/to/original_training_set.csv"  # full training dataset (2000 rows)
CLASS_COL     = "label"  # change to your class column name (e.g., "target", "category", etc.)
OUTPUT_DIR    = "./tracin_per_class_csvs"
# ===================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load influence matrix and compute row-wise mean
influence = np.load(INFLUENCE_NPY)
tracin_scores = influence.mean(axis=1)

# Load training dataset
df_train = pd.read_csv(TRAIN_CSV)
if len(df_train) != influence.shape[0]:
    raise ValueError(
        f"Row mismatch: Training CSV has {len(df_train)} rows but influence matrix has {influence.shape[0]}"
    )

# Add TracIn scores
df_train["tracin_score"] = tracin_scores

# Function to save top/bottom K per class (randomized)
def save_top_bottom_per_class(df, class_col, ks=(2, 4, 8)):
    classes = df[class_col].unique()
    for k in ks:
        top_path = os.path.join(OUTPUT_DIR, f"top_{k}_per_class.csv")
        bottom_path = os.path.join(OUTPUT_DIR, f"bottom_{k}_per_class.csv")

        top_combined = []
        bottom_combined = []

        for c in classes:
            df_class = df[df[class_col] == c].copy()
            df_sorted = df_class.sort_values("tracin_score", ascending=False, kind="mergesort")

            top_k = df_sorted.head(k)
            bottom_k = df_sorted.tail(k)

            top_combined.append(top_k)
            bottom_combined.append(bottom_k)

        # Concatenate all classes and randomize the order
        top_all = pd.concat(top_combined).sample(frac=1, random_state=42).reset_index(drop=True)
        bottom_all = pd.concat(bottom_combined).sample(frac=1, random_state=42).reset_index(drop=True)

        # Save as CSVs
        top_all.to_csv(top_path, index=False)
        bottom_all.to_csv(bottom_path, index=False)

        print(f"Saved {top_path} and {bottom_path}")

# Generate randomized CSVs
save_top_bottom_per_class(df_train, class_col=CLASS_COL, ks=(2, 4, 8))