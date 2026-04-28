import os
import numpy as np
import pandas as pd

# ====== CONFIGURE THESE PATHS ======
INFLUENCE_NPY = "/home/anurag/nas_anurag/exemplers/sidh/new/relatif/qnli_relatif_matrix.npy" # Output from run_relatif_agnews.py
TRAIN_CSV     = "/home/anurag/nas_anurag/exemplers/tracin_data_stratified/qnli_stratified_train_sample.csv" 
CLASS_COL     = "label"  # Column name in TRAIN_CSV that contains class labels (e.g., 'label' or 'answer')
OUTPUT_DIR    = "/home/anurag/exemplers/sidh/RelatIF/qnli_exemplars"
# ===================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load RelatIF matrix and compute row-wise mean 
# Higher score is better (stronger proponents)
influence = np.load(INFLUENCE_NPY)
relatif_scores = influence.mean(axis=1)

# Load training dataset
df_train = pd.read_csv(TRAIN_CSV)
if len(df_train) != influence.shape[0]:
    raise ValueError(
        f"Row mismatch: Training CSV has {len(df_train)} rows but RelatIF matrix has {influence.shape[0]}"
    )

# Add RelatIF scores
df_train["scores"] = relatif_scores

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
            # Sort by RelatIF score descending
            df_sorted = df_class.sort_values("scores", ascending=False, kind="mergesort")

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
if __name__ == "__main__":
    save_top_bottom_per_class(df_train, class_col=CLASS_COL, ks=(2, 4, 8))
