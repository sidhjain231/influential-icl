import torch
import numpy as np
import os
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from relatif_core import ExactRelatIFCalculator

def main():
    root_dir = "/home/anurag/nas_anurag/exemplers/tracin_data_stratified"
    data_name = "paws"
    data_files = {
        "train": f"{root_dir}/{data_name}_stratified_train_sample.csv", 
        "test": f"{root_dir}/{data_name}_stratified_test_sample.csv"
    }
    
    print("Loading dataset...")
    dataset = load_dataset("csv", data_files=data_files)
    train_data = dataset['train']
    test_data = dataset['test']
    
    train_texts1 = list(train_data["sentence1"])
    train_texts2 = list(train_data["sentence2"])
    test_texts1  = list(test_data["sentence1"])
    test_texts2  = list(test_data["sentence2"])
    train_labels = [int(x) for x in train_data["label"]]
    test_labels  = [int(x) for x in test_data["label"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parent_dir = "/home/anurag/nas_anurag/exemplers/subhradeep/tracin_checkpoints/bert-paws-finetuned_new"
    weights_path = [
        os.path.join(parent_dir, d)
        for d in os.listdir(parent_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(parent_dir, d))
    ]
    if not weights_path:
        raise ValueError(f"No checkpoints found in {parent_dir}")
        
    weights_path.sort(key=lambda x: int(x.split("-")[-1]))
    final_checkpoint = weights_path[-1]
    
    print(f"Loading final model checkpoint: {final_checkpoint}")
    tokenizer = BertTokenizer.from_pretrained(final_checkpoint)
    model = BertForSequenceClassification.from_pretrained(final_checkpoint)
    
    calculator = ExactRelatIFCalculator(model, tokenizer, device, target_layer_names=['classifier'], damping=1e-3)
    calculator.compute_inverse_hessian(train_texts1, train_texts2, train_labels)
    calculator.precompute_train_s_vectors(train_texts1, train_texts2, train_labels)
    relatif_matrix = calculator.compute_relatif_matrix(test_texts1, test_texts2, test_labels)
    
    output_path = f'/home/anurag/nas_anurag/exemplers/sidh/new/relatif/paws_relatif_matrix.npy'
    np.save(output_path, relatif_matrix)
    print(f"Successfully computed RelatIF matrix and saved to {output_path}")

if __name__ == "__main__":
    main()