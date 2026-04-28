import torch
torch.cuda.empty_cache()
from transformers import pipeline
import pandas as pd
import random
from sklearn.metrics import classification_report
from tqdm import tqdm
import os
import re

model_id = "microsoft/phi-4"
pipe = pipeline(
    "text-generation",
    model=model_id,
    dtype=torch.bfloat16,
    device_map="cuda",
    token="",
)

def create_examples(questions, sentences, labels, shuffle='False'):
    random.seed(42)
    examples = []
    for i in range(len(questions)):
        label = 'entailment' if labels[i] == 0 else 'not_entailment'
        examples.append({
            'question': questions[i],
            'sentence': sentences[i],
            'label': label
        })
    if shuffle == 'True':
        random.shuffle(examples)
    return examples

def get_messages(examples):
    messages = []
    ex = "Here are some examples of Question-answering Natural Language Inference:\n\n"
    for example in examples:
        ex += f"Question: {example['question']}\nSentence: {example['sentence']}\nLabel: {example['label']}\n\n"
    messages.append({"role": "user", "content": ex})
    return messages

def get_response(outputs):
    output_dic = outputs[0]["generated_text"][-1]
    response = output_dic['content']
    # Extract only the valid label using regex
    match = re.search(r'\b(entailment|not_entailment)\b', response, re.IGNORECASE)
    if match:
        return match.group(0).lower()
    return response  # Return original response if no valid label is found

def get_class_num_pred(list_a):
    list_b = []
    e = []
    for j, i in enumerate(list_a):
        if 'entailment' == i.lower():
            list_b.append(0)
        elif 'not_entailment' == i.lower():
            list_b.append(1)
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
        elif 'not_entailment' == i.lower():
            list_b.append(1)
    return list_b

# Update paths for QNLI dataset
files = os.listdir('/home/anurag/nas/exemplers/llm_ex_files/prompt_qnli_tracin_top')
root = '/home/anurag/nas/exemplers/llm_ex_files/prompt_qnli_tracin_top'
preds_path = '/home/anurag/nas/exemplers/llm_ex_files/preds_qnli_tracin_top_phi'
os.makedirs(preds_path, exist_ok=True)
result_file_name = "phi_qnli_scores_tracin_top.csv"

results = {}
for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_file_add = os.path.join(root, prompt_file)
    prompt_data = pd.read_csv(prompt_file_add)
    test_data = pd.read_csv('/home/anurag/exemplers/subhradeep/llm_experiments/qnli_test.csv')
    
    test_questions = test_data['question'].tolist()
    test_sentences = test_data['sentence'].tolist()
    test_classes = test_data['label'].tolist()
    
    prompt_examples = create_examples(
        prompt_data['text1'].tolist(),
        prompt_data['text2'].tolist(),
        prompt_data['label'].tolist(),
        shuffle='True'
    )
    
    test_examples = create_examples(test_questions, test_sentences, test_classes)
    
    few_shot_messages = get_messages(prompt_examples)
    system_prompt = "You are an expert in question-answering and natural language inference. Given a question and a sentence, determine whether the sentence logically entails the question. Respond with only one word: “entailment” if it does, or “not_entailment” if it does not. Do not include any additional text or explanation.\n"
    few_shot_messages[0]["content"] = system_prompt + few_shot_messages[0]["content"]
    messages = few_shot_messages
    
    preds = []
    labels = []
    for i in tqdm(range(len(test_examples))):
        test_message = [{
            "role": "user",
            "content": f"{messages[0]['content']}Question: {test_examples[i]['question']}\nSentence: {test_examples[i]['sentence']}\nLabel:"
        }]
        outputs = pipe(
            test_message,
            max_new_tokens=32,
            pad_token_id=pipe.tokenizer.eos_token_id,
            top_k=10,
            top_p=0.95,
            do_sample=True,
            temperature=0.01,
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
        'Question': test_questions,
        'Sentence': test_sentences,
        'Label': labels,
        'Prediction': preds
    })
    result_df_path = os.path.join(preds_path, f"{prompt_file.split('.')[0]}_phi.csv")
    result_df.to_csv(result_df_path, index=False)
    print(f"{prompt_file}: Done!")

# Save results
scores_df = pd.DataFrame(results.items(), columns=['Prompt', 'F1'])
scores_df.to_csv(f"{preds_path}/{result_file_name}", index=False)