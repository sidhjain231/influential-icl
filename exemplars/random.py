import os
import numpy as np
import pandas as pd

INFLUENCE_NPY = "path_to_your_tracin_matrix.npy"
TRAIN_CSV     = "path_to_your_train_csv.csv"
CLASS_COL     = "label"
OUTPUT_DIR    = "path_to_your_output_directory"

os.makedirs(OUTPUT_DIR, exist_ok=True)

influence = np.load(INFLUENCE_NPY)
tracin_scores = influence.mean(axis=1)

df_train = pd.read_csv(TRAIN_CSV)
if len(df_train) != influence.shape[0]:
    raise ValueError(
        f"Row mismatch: Training CSV has {len(df_train)} rows but influence matrix has {influence.shape[0]}"
    )

df_with_scores = df_train.copy()
df_with_scores["tracin_score"] = tracin_scores

# Function to randomly sample per class
def save_random_per_class(df, class_col, ks=(2, 4, 8)):
    classes = df[class_col].unique()
    for k in ks:
        out_path = os.path.join(OUTPUT_DIR, f"agnews_random_{k}.csv")
        random_combined = []

        for c in classes:
            df_class = df[df[class_col] == c]
            # If class has fewer than k samples, take all
            sampled = df_class.sample(n=min(k, len(df_class)), random_state=42)
            random_combined.append(sampled)

        # Concatenate & shuffle final combined file
        df_final = pd.concat(random_combined).sample(frac=1).reset_index(drop=True)
        df_final.to_csv(out_path, index=False)

        print(f"Saved: {out_path}")

# Generate random sample files
save_random_per_class(df_train, class_col=CLASS_COL, ks=(2, 4, 8))