import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import pickle
import os
from tqdm import tqdm
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Configuration
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODEL_NAME = "FacebookAI/roberta-large"
NUM_TRAIN_EXAMPLES = 2000
TOP_K = 8
OUTPUT_DIR = "Path to save the output files"
DATASETS = ["mnli", "qnli", "paws", "boolq", "qqp", "agnews"] #list of datasets to process

print(f"Using device: {DEVICE}")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model and tokenizer
print(f"Loading model: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()
print("Model loaded successfully!")


def normalize_dataset_format(dataset_name: str, example: Dict) -> Dict:
    """
    Normalize different dataset formats to a common structure with premise, hypothesis, label
    """
    if dataset_name == "mnli":
        return {
            'premise': example['premise'],
            'hypothesis': example['hypothesis'],
            'label': example['label']
        }
    elif dataset_name == "qnli":
        return {
            'premise': example['question'],
            'hypothesis': example['sentence'],
            'label': example['label']
        }
    elif dataset_name in ["paws", "qqp"]:
        return {
            'premise': example['text1'] if 'text1' in example else example.get('question1', ''),
            'hypothesis': example['text2'] if 'text2' in example else example.get('question2', ''),
            'label': example['label']
        }
    elif dataset_name == "boolq":
        return {
            'premise': example['question'],
            'hypothesis': example['passage'],
            'label': example['answer'] if isinstance(example.get('answer'), int) else (1 if example.get('answer') == True else 0)
        }
    elif dataset_name == "agnews":
        return {
            'premise': example['text'],
            'hypothesis': '',  # AG News doesn't have hypothesis
            'label': example['label']
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def encode_text(texts: List[str], batch_size: int = 32) -> torch.Tensor:
    """
    Encode texts using RoBERTa model to get [CLS] token embeddings
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch_texts = texts[i:i + batch_size]

        # Tokenize
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Get embeddings
        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def compute_similarities(query_embeddings: torch.Tensor, 
                        train_embeddings: torch.Tensor, 
                        metric: str = 'euclidean') -> torch.Tensor:
    """
    Compute similarity between query and train embeddings
    Returns: similarity scores (higher is more similar)
    """
    if metric == 'euclidean':
        # Compute negative euclidean distance (so higher is more similar)
        # Broadcasting: (n_queries, 1, dim) - (1, n_train, dim)
        distances = torch.cdist(query_embeddings, train_embeddings, p=2)
        similarities = -distances  # Negative distance so higher = more similar
    elif metric == 'cosine':
        # Normalize embeddings
        query_norm = torch.nn.functional.normalize(query_embeddings, p=2, dim=1)
        train_norm = torch.nn.functional.normalize(train_embeddings, p=2, dim=1)
        # Compute cosine similarity
        similarities = torch.mm(query_norm, train_norm.t())
    else:
        raise ValueError(f"Unknown metric: {metric}")

    return similarities


def get_top_k_neighbors(similarities: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get top k most similar examples
    Returns: (indices, similarity_scores)
    """
    top_k_values, top_k_indices = torch.topk(similarities, k=k, dim=1)
    return top_k_indices, top_k_values


def process_dataset(dataset_name: str):
    """
    Process a single dataset and save results
    """
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}")

    # Load dataset
    try:
        if dataset_name == "mnli":
            train_data=pd.read_csv("Path to MNLi training data csv file")
            test_data=pd.read_csv("Path to MNLi test data csv file")
        elif dataset_name == "qnli":
            train_data=pd.read_csv("Path to QNLI training data csv file")
            test_data=pd.read_csv("Path to QNLI test data csv file")
        elif dataset_name == "paws":
            train_data=pd.read_csv("Path to PAWS training data csv file")
            test_data=pd.read_csv("Path to PAWS test data csv file")
        elif dataset_name == "boolq":
            train_data=pd.read_csv("Path to BoolQ training data csv file")
            test_data=pd.read_csv("Path to BoolQ test data csv file")
        elif dataset_name == "qqp":
            train_data=pd.read_csv("Path to QQP training data csv file")
            test_data=pd.read_csv("Path to QQP test data csv file")
        elif dataset_name == "agnews":
            train_data=pd.read_csv("Path to AG News training data csv file")
            test_data=pd.read_csv("Path to AG News test data csv file")
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        print(f"Loaded {len(train_data)} training examples and {len(test_data)} test examples")

    except Exception as e:
        print(f"Error loading dataset {dataset_name}: {e}")
        return

    # Sample training examples
    train_indices = list(range(min(NUM_TRAIN_EXAMPLES, len(train_data))))
    train_subset = train_data.iloc[train_indices]
    print(f"Using {len(train_subset)} training examples")

    # Normalize data format
    print("Normalizing data format...")
    train_examples = [
        normalize_dataset_format(dataset_name, row)
        for row in train_subset.to_dict("records")
    ]

    test_examples = [
        normalize_dataset_format(dataset_name, row)
        for row in test_data.to_dict("records")
    ]

    # Create text for encoding (combine premise and hypothesis)
    def create_text_for_encoding(example):
        if example['hypothesis']:
            return f"{example['premise']} </s></s> {example['hypothesis']}"
        else:
            return example['premise']

    train_texts = [create_text_for_encoding(ex) for ex in train_examples]
    test_texts = [create_text_for_encoding(ex) for ex in test_examples]

    # Encode training examples
    print(f"Encoding {len(train_texts)} training examples...")
    train_embeddings = encode_text(train_texts)

    # Encode test examples
    print(f"Encoding {len(test_texts)} test examples...")
    test_embeddings = encode_text(test_texts)

    # Compute similarities
    print("Computing similarities...")
    similarities = compute_similarities(test_embeddings, train_embeddings, metric='euclidean')

    # Get top K neighbors
    print(f"Finding top {TOP_K} neighbors...")
    top_k_indices, top_k_scores = get_top_k_neighbors(similarities, k=TOP_K)

    # Create output dataframe
    print("Creating output dataframe...")
    results = []

    for query_idx in tqdm(range(len(test_examples)), desc="Formatting results"):
        query_example = test_examples[query_idx]

        neighbor_list = []
        for neighbor_rank in range(TOP_K):
            neighbor_idx = top_k_indices[query_idx, neighbor_rank].item()
            similarity_score = top_k_scores[query_idx, neighbor_rank].item()
            neighbor_example = train_examples[neighbor_idx]

            neighbor_dict = {
                'neighbor': neighbor_rank + 1,
                'premise': neighbor_example['premise'],
                'hypothesis': neighbor_example['hypothesis'],
                'label': neighbor_example['label'],
                'similarity': float(similarity_score)
            }
            neighbor_list.append(neighbor_dict)

        result_row = {
            'query_idx': query_idx,
            'query': {
                'premise': query_example['premise'],
                'hypothesis': query_example['hypothesis'],
                'label': query_example['label']
            },
            'neighbor_queries': neighbor_list
        }
        results.append(result_row)

    # Create DataFrame
    df = pd.DataFrame(results)

    # Save to pickle
    output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_kate_8_closest_examples.pkl")
    print(f"Saving to {output_path}...")
    with open(output_path, 'wb') as f:
        pickle.dump(df, f)


    # save to csv 
    csv_output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_kate_8_closest_examples.csv")
    print(f"Saving to {csv_output_path}...")
    df.to_csv(csv_output_path, index=False)

    print(f"✓ Successfully saved {len(df)} examples to {output_path}")

    # Print sample
    print(f"\nSample output (first example):")
    print(f"Query: {df.iloc[0]['query']}")
    print(f"First neighbor: {df.iloc[0]['neighbor_queries'][0]}")


def main():
    """
    Main function to process all datasets
    """
    print("="*60)
    print("KATE kNN Retrieval Implementation")
    print("="*60)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Training examples per dataset: {NUM_TRAIN_EXAMPLES}")
    print(f"Top K neighbors: {TOP_K}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Datasets to process: {DATASETS}")
    print("="*60)

    for dataset_name in DATASETS:
        try:
            process_dataset(dataset_name)
        except Exception as e:
            print(f"\nError processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "="*60)
    print("All datasets processed!")
    print("="*60)


if __name__ == "__main__":
    main()