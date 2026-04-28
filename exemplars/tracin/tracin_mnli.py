import torch
from datasets import load_dataset
from tracin.tracin_mat import TracIn_MNLI
import numpy as np
import os

# Load the datasets
root_dir = "path_to_your_data_directory"
data_name="mnli"
data_files = {
    "train": f"{root_dir}/{data_name}_stratified_train_sample.csv", 
    "test": f"{root_dir}/{data_name}_stratified_test_sample.csv"
}
dataset = load_dataset("csv", data_files=data_files)

train_data = dataset['train']
test_data = dataset['test']
train_pairs = list(zip(train_data["text1"], train_data["text2"]))
test_pairs = list(zip(test_data["text1"], test_data["text2"]))
train_labels = train_data["label"]
test_labels = test_data["label"]

weights_path = []
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

parent_dir = f"path_to_your_weights_directory/{data_name}"
directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

for i in range(0, len(directories), 2):
    weights_path.append(os.path.join(parent_dir, directories[i]))

tracin = TracIn_MNLI(weights_path, train_pairs, train_labels, test_pairs, test_labels, device)
tracin_matrix = tracin.compute_tracin_matrix()
np.save(f'{parent_dir}/{data_name}_tracin_bert.npy', tracin_matrix)
