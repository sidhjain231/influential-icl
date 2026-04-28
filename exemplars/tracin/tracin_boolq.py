import torch
from datasets import load_dataset
from tracin.tracin_mat import TracIn_BoolQ
import numpy as np
import os

root_dir = "path_to_stratified_data"
data_files = {
    "train": f"{root_dir}/boolq_stratified_train_sample.csv", 
    "test": f"{root_dir}/boolq_stratified_test_sample.csv"
}
dataset = load_dataset("csv", data_files=data_files)

train_data = dataset['train']
test_data = dataset['test']
train_pairs = list(zip(train_data["question"], train_data["passage"]))
test_pairs  = list(zip(test_data["question"],  test_data["passage"]))
train_labels = [int(x) for x in train_data["answer"]]
test_labels  = [int(x) for x in test_data["answer"]]

weights_path = []
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

parent_dir = "path_to_finetuned_checkpoints"

weights_path = [
    os.path.join(parent_dir, d)
    for d in os.listdir(parent_dir)
    if d.startswith("checkpoint-") and os.path.isdir(os.path.join(parent_dir, d))
]
weights_path.sort(key=lambda x: int(x.split("-")[-1]))

tracin = TracIn_BoolQ(weights_path,
                      train_pairs, train_labels,
                      test_pairs,  test_labels,
                      device)

tracin_matrix = tracin.compute_tracin_matrix()
np.save(f'path_to_save_final_tracin_matrix.npy', tracin_matrix)