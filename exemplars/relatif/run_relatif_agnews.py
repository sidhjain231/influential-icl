import torch
import numpy as np
import os
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification
from relatif_core import ExactRelatIFCalculator

def main():
    root_dir = "/home/anurag/nas_anurag/exemplers/tracin_data_stratified"
    data_files = {
        "train": f"{root_dir}/agnews_stratified_train_sample.csv", 
        "test": f"{root_dir}/agnews_stratified_test_sample.csv"
    }
    
    print("Loading dataset...")
    dataset = load_dataset("csv", data_files=data_files)
    train_data = dataset['train']
    test_data = dataset['test']
    
    train_texts = list(train_data["text"])
    test_texts  = list(test_data["text"])
    train_labels = [int(x) for x in train_data["label"]]
    test_labels  = [int(x) for x in test_data["label"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # For True RelatIF, we only need the FINAL converged checkpoint, not all checkpoints
    parent_dir = "/home/anurag/nas_anurag/exemplers/sidh/new/bert-agnews-finetuned"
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
    
    # Initialize our PyTorch RelatIF Calculator 
    # Target parameter name depends on the HF model, for BERT Sequence Class it is typically 'classifier'
    calculator = ExactRelatIFCalculator(model, tokenizer, device, target_layer_names=['classifier'], damping=1e-3)
    
    # Step 1: Compute Inverse Hessian over the training dataset
    # We pass None for text2 because AGNews is a single-sentence classification task
    calculator.compute_inverse_hessian(train_texts, [None]*len(train_texts), train_labels)
    
    # Step 2: Precompute train influence vectors
    calculator.precompute_train_s_vectors(train_texts, [None]*len(train_texts), train_labels)
    
    # Step 3: Compute final (Train x Test) matrix
    relatif_matrix = calculator.compute_relatif_matrix(test_texts, [None]*len(test_texts), test_labels)
    
    output_path = '/home/anurag/nas_anurag/exemplers/sidh/new/relatif/agnews_relatif_matrix.npy'
    np.save(output_path, relatif_matrix)
    print(f"Successfully computed RelatIF matrix and saved to {output_path}")

if __name__ == "__main__":
    main()