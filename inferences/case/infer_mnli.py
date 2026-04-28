import torch
import pandas as pd
import random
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

def create_examples(premises, hypotheses, labels, shuffle='False'):
    random.seed(42)
    examples = []
    for i in range(len(premises)):
        label = None
        if labels[i] == 0:
            label = 'entailment'
        elif labels[i] == 1:
            label = 'neutral'
        elif labels[i] == 2:
            label = 'contradiction'
        examples.append({
            'premise': premises[i],
            'hypothesis': hypotheses[i],
            'label': label
        })
    if shuffle == 'True':
        random.shuffle(examples)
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
        if 'entailment' == i.lower():
            list_b.append(0)
        elif 'neutral' == i.lower():
            list_b.append(1)
        elif 'contradiction' == i.lower():
            list_b.append(2)
        else:
            e.append(j)
    return list_b, e

def get_class_num_label(list_a, excep_pred):
    list_b = []
    for j, i in enumerate(list_a):
        if j in excep_pred:
            continue
        if 'entailment' == i.lower():
            list_b.append(0)
        elif 'neutral' == i.lower():
            list_b.append(1)
        elif 'contradiction' == i.lower():
            list_b.append(2)
    return list_b

# Update paths for MNLI dataset
files = os.listdir('Path to the folder containing the exemplar CSV files')
root = os.path.abspath('Path to the folder containing the exemplar CSV files')
preds_path = os.path.abspath('Path to save predictions')
result_file_name = "Path to save summary results CSV"



results = {}

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_file_add = os.path.join(root, prompt_file)

    prompt_data = pd.read_csv(prompt_file_add)
    test_data = pd.read_csv('Path to the CSV file containing the test dataset')

    test_premises = test_data['text1'].tolist()
    test_hypotheses = test_data['text2'].tolist()
    test_classes = test_data['label'].tolist()

    prompt_examples = create_examples(
        prompt_data['text1'].tolist(),
        prompt_data['text2'].tolist(),
        prompt_data['label'].tolist(),
        shuffle='True'
    )
    test_examples = create_examples(test_premises, test_hypotheses, test_classes)

    few_shot_messages = get_messages(prompt_examples)

    system_prompt = "You are an expert in Natural Language Inference. Your task is to determine if the premise entails, \
        contradicts, or is neutral to the hypothesis. The answer must be one of three labels: 'Entailment', \
            'Neutral', or 'Contradiction'. Respond with only the label and nothing else.\n"
    few_shot_messages[0]["content"] = system_prompt + few_shot_messages[0]["content"]
    messages = few_shot_messages

    preds = []
    labels = []
    for i in tqdm(range(len(test_examples))):
        test_message = [{
            "role": "user",
            "content": f"{messages[0]['content']}Premise: {test_examples[i]['premise']}\nHypothesis: {test_examples[i]['hypothesis']}\nLabel:"
        }]
        outputs = pipe(
            test_message,
            max_new_tokens=max_tokens,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False,
        )
        response = get_response(outputs)
        preds.append(response)
        labels.append(test_examples[i]['label'])

    print(len(preds), len(labels))

    preds_z_num, excep_pred = get_class_num_pred(preds.copy())
    print(excep_pred)

    labels_z = get_class_num_label(labels.copy(), excep_pred)
    print(len(labels_z), len(preds_z_num))

    scores = classification_report(labels_z, preds_z_num, output_dict=True)
    f1 = scores['macro avg']['f1-score']
    print(f"prompt_file: {prompt_file}, F1: {f1}")
    results[prompt_file] = f1
    
    result_df = pd.DataFrame({
        'Premise': test_premises,
        'Hypothesis': test_hypotheses,
        'Label': labels,
        'Prediction': preds
    })
    result_df_path = os.path.join(preds_path, f"{prompt_file.split('.')[0]}_{MODEL_NAME}.csv")
    result_df.to_csv(result_df_path, index=False)
    print(f"{prompt_file}: Done!")

# Save results
scores_df = pd.DataFrame(results.items(), columns=['Prompt', 'F1'])
scores_df.to_csv(f"{preds_path}/{result_file_name}", index=False)