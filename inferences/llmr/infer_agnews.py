import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import random
from sklearn.metrics import classification_report
from tqdm import tqdm
import os
import re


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


class_names = ['World', 'Sports', 'Business', 'Sci/Tech']

def create_examples_for_prompt(texts, labels, shuffle='False'):
    random.seed(42)
    examples = []
    for i in range(len(texts)):
        examples.append({
            'text': texts[i],
            'label': labels[i]
        })
    if shuffle == 'True':
        random.shuffle(examples)
    return examples

def get_messages(examples):
    messages = []
    ex = "Few examples are given here:\n\n"
    for example in examples:
        ex += f"Text: {example['text']}\nLabel: {example['label']}\n\n"
    messages.append({"role": "user", "content": ex})
    return messages

def get_response(outputs):
    output_dic = outputs[0]["generated_text"][-1]
    response = output_dic['content']
    # Extract only the valid label using regex
    match = re.search(r'(?i)\b(World|Sports|Business|Sci/Tech)\b', response)
    if match:
        return match.group(0).title()
    return response  # Return original response if no valid label is found

def get_class_num_pred(list_a):
    list_b = []
    e = []
    for j, i in enumerate(list_a):
        i_lower = i.lower()
        if 'world' == i_lower:
            list_b.append(0)
        elif 'sports' == i_lower:
            list_b.append(1)
        elif 'business' == i_lower:
            list_b.append(2)
        elif 'sci/tech' == i_lower:
            list_b.append(3)
        else:
            e.append(j)
    return list_b, e

def get_class_num_label(list_a, excep_pred):
    list_b = [list_a[j] for j in range(len(list_a)) if j not in excep_pred]
    return list_b

# Update paths for AGNews dataset
files = os.listdir('Path to the folder containing the exemplar CSV files')
root = os.path.abspath('Path to the folder containing the exemplar CSV files')
preds_path = os.path.abspath('Path to save predictions')
result_file_name = "Path to save summary results CSV"
results = {}

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_file_add = os.path.join(root, prompt_file)

    prompt_data = pd.read_csv(prompt_file_add)
    test_data = pd.read_csv(os.path.abspath('Path to the AGNews test CSV file'))

    test_texts = test_data['text'].tolist()
    test_labels_num = test_data['label'].tolist()

    prompt_examples = create_examples_for_prompt(
        prompt_data['Text'].tolist(),
        prompt_data['Label'].tolist(),
        shuffle='True'
    )
    test_examples = [{'text': text} for text in test_texts]

    few_shot_messages = get_messages(prompt_examples)

    system_prompt = "You are an expert in News Classification. Your task is to classify the given news text into one of the following topics: World, Sports, Business, Sci/Tech. Respond with only the topic name and nothing else.\n"
    few_shot_messages[0]["content"] = system_prompt + few_shot_messages[0]["content"]
    messages = few_shot_messages

    preds = []
    labels = []
    for i in tqdm(range(len(test_examples))):
        test_message = [{
            "role": "user",
            "content": f"{messages[0]['content']}Text: {test_examples[i]['text']}"
        }]
        outputs = pipe(
            test_message,
            max_new_tokens=max_tokens,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False
        )
        response = get_response(outputs)
        preds.append(response)
        labels.append(test_labels_num[i])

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
        'Text': test_texts,
        'Label': labels,
        'Prediction': preds
    })
    result_df_path = os.path.join(preds_path, f"{prompt_file.split('.')[0]}_{MODEL_NAME}.csv")
    result_df.to_csv(result_df_path, index=False)
    print(f"{prompt_file}: Done!")

# Save results
scores_df = pd.DataFrame(results.items(), columns=['Prompt', 'F1'])
scores_df.to_csv(result_file_name, index=False)