import os
import re
import random
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report

import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer

# ====== CONFIGURE THESE PATHS ======
root       = "/home/anurag/sidh/boolq_exemplars"
test_csv   = "/home/anurag/nas_anurag/exemplers/llm_test_files/boolq_test_mod.csv"
preds_path = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_boolq"
result_file_name = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_boolq/relatif_boolq_summary_results_phi.csv"
# ===================================

os.makedirs(preds_path, exist_ok=True)

MODEL_NAME = "phi"   # options: "llama", "gemma", "phi"
max_tokens = 10
hf_token = ""

def main():
    if MODEL_NAME == "llama":
        model_id = "meta-llama/Llama-3.3-70B-Instruct"
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cuda:0",
            quantization_config=quantization_config,
            token=hf_token,
        )
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    elif MODEL_NAME == "gemma":
        model_id = "google/gemma-2-9b-it"
        pipe = pipeline("text-generation", model=model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", token=hf_token)
    elif MODEL_NAME == "phi":
        model_id = "microsoft/phi-4"
        pipe = pipeline("text-generation", model=model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", token=hf_token)
    else:
        raise ValueError("Invalid MODEL_NAME. Choose from: 'llama', 'gemma', 'phi'")

    def normalize_label(val):
        if val == 1: return 'Yes'
        elif val == 0: return 'No'
        raise ValueError(f"Unknown label: {val}")

    def create_examples(questions, passages, labels, scores=None):
        random.seed(42)
        ex = []
        if scores is not None:
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            for i in sorted_indices:
                ex.append({'question': questions[i], 'passage': passages[i], 'label': normalize_label(labels[i]), 'influence_score': scores[i]})
        else:
            for q, p, y in zip(questions, passages, labels):
                ex.append({'question': q, 'passage': p, 'label': normalize_label(y)})
            random.shuffle(ex)
        return ex

    def get_messages(examples, include_scores=False):
        if include_scores:
            ex = "Few examples are given here. Each example is provided with an influence score:\n\n"
            for e in examples:
                ex += f"Passage: {e['passage']}\nQuestion: {e['question']}\nAnswer: {e['label']}\ninfluence_score: {e['influence_score']}\n\n"
        else:
            ex = "Here are some examples of question answering based on passages:\n\n"
            for e in examples:
                ex += f"Passage: {e['passage']}\nQuestion: {e['question']}\nAnswer: {e['label']}\n\n"
        return [{"role": "user", "content": ex}]

    def get_response(outputs):
        output_dic = outputs[0]["generated_text"][-1]
        response = output_dic['content']
        match = re.search(r'\b(Yes|No)\b', response, re.IGNORECASE)
        if match:
            return match.group(0).lower()
        return response

    files = [f for f in os.listdir(root) if f.endswith(".csv")]
    results = {}

    test_data = pd.read_csv(test_csv)
    test_questions = test_data['question'].tolist()
    test_passages = test_data['passage'].tolist()
    test_classes = test_data['answer'].tolist()

    system_prompt = "You are an expert in question answering based on passages. Your task is to determine if the question can be answered based on the passage. Respond with only 'Yes' or 'No' and nothing else.\n"

    for prompt_file in files:
        print(f"Processing: {prompt_file}")
        prompt_df = pd.read_csv(os.path.join(root, prompt_file))
        
        has_scores = 'scores' in prompt_df.columns
        prompt_examples = create_examples(
            prompt_df["question"].tolist(),
            prompt_df["passage"].tolist(),
            prompt_df["answer"].tolist(),
            prompt_df['scores'].tolist() if has_scores else None
        )

        few_shot_messages = get_messages(prompt_examples, include_scores=has_scores)
        few_shot_messages[0]["content"] = system_prompt + "\n\n" + few_shot_messages[0]["content"]

        preds = []
        labels = []
        for i in tqdm(range(len(test_questions))):
            test_msg = [{
                "role": "user",
                "content": f"{few_shot_messages[0]['content']}Passage: {test_passages[i]}\nQuestion: {test_questions[i]}\nAnswer:"
            }]

            outputs = pipe(test_msg, max_new_tokens=max_tokens, pad_token_id=pipe.tokenizer.eos_token_id, do_sample=False)
            response = get_response(outputs)
            preds.append(response)
            labels.append(test_classes[i])
            
        preds_num = []
        kept_true = []
        for j, p in enumerate(preds):
            plower = p.lower()
            if 'yes' in plower:
                preds_num.append(1)
                kept_true.append(labels[j])
            elif 'no' in plower:
                preds_num.append(0)
                kept_true.append(labels[j])

        if not preds_num: continue

        f1 = classification_report(kept_true, preds_num, output_dict=True, zero_division=0)["macro avg"]["f1-score"]
        print(f"prompt_file: {prompt_file}, F1: {f1:.4f}")
        results[prompt_file] = f1

        out_df = pd.DataFrame({
            "Question": test_questions[:len(preds)], "Passage": test_passages[:len(preds)], 
            "Label": labels, "Prediction": preds
        })
        out_df.to_csv(os.path.join(preds_path, f"{prompt_file}_{MODEL_NAME}.csv"), index=False)

    if results:
        pd.DataFrame(results.items(), columns=["Prompt", "F1"]).sort_values("F1", ascending=False).to_csv(result_file_name, index=False)
        print(f"Saved summary scores to: {result_file_name}")

if __name__ == "__main__":
    main()
