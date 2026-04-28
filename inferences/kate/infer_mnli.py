import torch
from transformers import pipeline
import pandas as pd
from sklearn.metrics import classification_report
from tqdm import tqdm
import os
import re

from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "llama"   # options: "llama", "gemma", "phi"
max_tokens="Set max tokens for generation here (e.g., 6, 10, etc.)"
hf_token = "Your Hugging face token"


if MODEL_NAME == "llama":
    model_id = "meta-llama/Llama-3.3-70B-Instruct"

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cuda:0",
        quantization_config=quantization_config,
        token=hf_token,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )

elif MODEL_NAME == "gemma":
    model_id = "google/gemma-2-9b-it"

    pipe = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        token=hf_token,
    )

elif MODEL_NAME == "phi":
    model_id = "microsoft/phi-4"

    pipe = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        token=hf_token,
    )

else:
    raise ValueError("Invalid MODEL_NAME. Choose from: 'llama', 'gemma', 'phi'")

def get_label_text(label_num):
    """Convert numeric label to text"""
    if label_num == 0:
        return 'entailment'
    elif label_num == 1:
        return 'neutral'
    elif label_num == 2:
        return 'contradiction'
    else:
        return None
  
def create_examples_from_neighbors(neighbor_list, num_examples):
    examples = []
    for i in range(min(num_examples, len(neighbor_list))):
        neighbor = neighbor_list[i]
        examples.append({
            'premise': neighbor['premise'],
            'hypothesis': neighbor['hypothesis'],
            'label': get_label_text(neighbor['label'])
        })
    return examples

def get_messages(examples):
    messages = []
    ex = "Here are some examples of Natural Language Inference:\n\n"
    for example in examples:
        ex += f"Premise: {example['premise']}\nHypothesis: {example['hypothesis']}\nLabel: {example['label']}\n\n"
    messages.append({"role": "user", "content": ex})
    return messages


def get_response(outputs):
    output_dic = outputs[0]["generated_text"][-1]
    response = output_dic['content']
    # Extract only the valid label using regex
    match = re.search(r'\b(Entailment|Neutral|Contradiction)\b', response, re.IGNORECASE)
    if match:
        return match.group(0).lower()
    return response  # Return original response if no valid label is found

def get_class_num_pred(list_a):
    list_b = []
    e = []
    for j, i in enumerate(list_a):
        if 'entailment' in i.lower():
            list_b.append(0)
        elif 'neutral' in i.lower():
            list_b.append(1)
        elif 'contradiction' in i.lower():
            list_b.append(2)
        else:
            e.append(j)
    return list_b, e

def get_class_num_label(list_a, excep_pred):
    list_b = []
    for j, i in enumerate(list_a):
        if j in excep_pred:
            continue
        if 'entailment' in i.lower():
            list_b.append(0)
        elif 'neutral' in i.lower():
            list_b.append(1)
        elif 'contradiction' in i.lower():
            list_b.append(2)
    return list_b



KATE_PATH = "Path to kate csv file genrated by kate baseline"
PREDS_PATH = os.path.abspath('Path to save predictions')
RESULT_FILE_NAME = "Path to save summary results (csv file)"
NUM_EXAMPLES_LIST = [2, 4, 8]  # Run experiments with 2, 4, and 8 examples

os.makedirs(PREDS_PATH, exist_ok=True)

print(f"Loading KATE pickle file from: {KATE_PATH}")
with open(KATE_PATH, 'rb') as f:
    kate_df = pd.read_csv(KATE_PATH)
print(f"Loaded {len(kate_df)} examples from KATE pickle file")


test_data=pd.read_csv("Path to mnli test csv file")
print(f"Loaded {len(test_data)} test examples")



test_premises = [row["text1"] for _, row in test_data.iterrows()]
test_hypotheses = [row["text2"] for _, row in test_data.iterrows()]
test_labels = [get_label_text(row["label"]) for _, row in test_data.iterrows()]


# Verify alignment
assert len(kate_df) == len(test_data), f"Mismatch: KATE has {len(kate_df)} examples, test has {len(test_data)}"
print("KATE pickle and test data are aligned")

# System prompt
system_prompt = "You are an expert in Natural Language Inference. Your task is to determine if the premise entails, \
    contradicts, or is neutral to the hypothesis. The answer must be one of three labels: 'Entailment', \
        'Neutral', or 'Contradiction'. Respond with only the label and nothing else.\n"

# Results dictionary
results = {}

# Run experiments for each number of examples
for num_examples in NUM_EXAMPLES_LIST:
    print(f"\n{'='*60}")
    print(f"Running experiment with {num_examples} examples")
    print(f"{'='*60}")

    preds = []
    labels = []

    # Process each test example
    for idx in tqdm(range(len(kate_df)), desc=f"Processing with {num_examples} examples"):
        # Get the neighbors for this query
        neighbor_queries = kate_df.iloc[idx]['neighbor_queries']
        neighbor_queries = eval(neighbor_queries)
        # Create examples from top-k neighbors
        prompt_examples = create_examples_from_neighbors(neighbor_queries, num_examples)

        # Format few-shot messages
        few_shot_messages = get_messages(prompt_examples)
        few_shot_messages[0]["content"] = system_prompt + few_shot_messages[0]["content"]

        # Add test query
        test_message = [{
            "role": "user",
            "content": f"{few_shot_messages[0]['content']}Premise: {test_premises[idx]}\nHypothesis: {test_hypotheses[idx]}"
        }]

        # Generate prediction
        outputs = pipe(
            test_message,
            max_new_tokens=max_tokens,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False,
        )

        response = get_response(outputs)
        preds.append(response)
        labels.append(test_labels[idx])

    print(f"\nTotal predictions: {len(preds)}, Total labels: {len(labels)}")

    # Convert to numeric labels
    preds_num, excep_pred = get_class_num_pred(preds.copy())
    print(f"Exceptions (unparseable predictions): {len(excep_pred)} - Indices: {excep_pred[:10]}...")

    labels_num = get_class_num_label(labels.copy(), excep_pred)
    print(f"Valid predictions: {len(preds_num)}, Valid labels: {len(labels_num)}")

    # Calculate scores
    scores = classification_report(labels_num, preds_num, output_dict=True)
    f1 = scores['macro avg']['f1-score']
    accuracy = scores['accuracy']

    print(f"\nResults for {num_examples} examples:")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")

    # Store results
    experiment_name = f"kate_{num_examples}_examples"
    results[experiment_name] = {
        'num_examples': num_examples,
        'f1_score': f1,
        'accuracy': accuracy,
        'num_valid': len(preds_num),
        'num_exceptions': len(excep_pred)
    }

    # Save predictions
    result_df = pd.DataFrame({
        'Premise': test_premises,
        'Hypothesis': test_hypotheses,
        'Label': labels,
        'Prediction': preds
    })
    result_df_path = os.path.join(PREDS_PATH, f"kate_{num_examples}_examples_{MODEL_NAME}_predictions.csv")
    result_df.to_csv(result_df_path, index=False)
    print(f"Predictions saved to: {result_df_path}")

# Save summary results
print(f"\n{'='*60}")
print("Experiment Summary")
print(f"{'='*60}")

summary_data = []
for exp_name, metrics in results.items():
    summary_data.append({
        'Experiment': exp_name,
        'Num_Examples': metrics['num_examples'],
        'F1_Score': metrics['f1_score'],
        'Accuracy': metrics['accuracy'],
        'Valid_Predictions': metrics['num_valid'],
        'Exceptions': metrics['num_exceptions']
    })
    print(f"{exp_name}:")
    print(f"  F1: {metrics['f1_score']:.4f}, Accuracy: {metrics['accuracy']:.4f}")

scores_df = pd.DataFrame(summary_data)
scores_df.to_csv(RESULT_FILE_NAME, index=False)
print(f"\nSummary saved to: {RESULT_FILE_NAME}")