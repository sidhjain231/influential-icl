import os
import re
import random
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report

import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer

# ====== CONFIGURE THESE PATHS ======
root       = "/home/anurag/sidh/mnli_exemplars"
test_csv   = "/home/anurag/nas_anurag/exemplers/llm_test_files/mnli_test_mod.csv"
preds_path = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_mnli"
result_file_name = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_mnli/relatif_mnli_summary_results_gemma.csv"
# ===================================

os.makedirs(preds_path, exist_ok=True)

MODEL_NAME = "gemma"   # options: "llama", "gemma", "phi"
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
        if val == 0: return 'entailment'
        elif val == 1: return 'neutral'
        elif val == 2: return 'contradiction'
        raise ValueError(f"Unknown label: {val}")

    def create_examples(premises, hypotheses, labels, scores=None):
        random.seed(42)
        ex = []
        if scores is not None:
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            for i in sorted_indices:
                ex.append({'premise': premises[i], 'hypothesis': hypotheses[i], 'label': normalize_label(labels[i]), 'influence_score': scores[i]})
        else:
            for p, h, y in zip(premises, hypotheses, labels):
                ex.append({'premise': p, 'hypothesis': h, 'label': normalize_label(y)})
            random.shuffle(ex)
        return ex

    def get_messages(examples, include_scores=False):
        if include_scores:
            ex = "Few examples are given here. Each example is provided with an influence score:\n\n"
            for e in examples:
                ex += f"Premise: {e['premise']}\nHypothesis: {e['hypothesis']}\nLabel: {e['label']}\ninfluence_score: {e['influence_score']}\n\n"
        else:
            ex = "Here are some examples of Natural Language Inference:\n\n"
            for e in examples:
                ex += f"Premise: {e['premise']}\nHypothesis: {e['hypothesis']}\nLabel: {e['label']}\n\n"
        return [{"role": "user", "content": ex}]

    def get_response(outputs):
        output_dic = outputs[0]["generated_text"][-1]
        response = output_dic['content']
        match = re.search(r'\b(Entailment|Neutral|Contradiction)\b', response, re.IGNORECASE)
        if match:
            return match.group(0).lower()
        return response

    files = [f for f in os.listdir(root) if f.endswith(".csv")]
    results = {}

    test_data = pd.read_csv(test_csv)
    test_premises = test_data['text1'].tolist()
    test_hypotheses = test_data['text2'].tolist()
    test_classes = test_data['label'].tolist()

    system_prompt = "You are an expert in Natural Language Inference. Your task is to determine if the premise entails, \
        contradicts, or is neutral to the hypothesis. The answer must be one of three labels: 'Entailment', \
            'Neutral', or 'Contradiction'. Respond with only the label and nothing else.\n"

    for prompt_file in files:
        print(f"Processing: {prompt_file}")
        prompt_df = pd.read_csv(os.path.join(root, prompt_file))
        
        has_scores = 'scores' in prompt_df.columns
        prompt_examples = create_examples(
            prompt_df["text1"].tolist(),
            prompt_df["text2"].tolist(),
            prompt_df["label"].tolist(),
            prompt_df['scores'].tolist() if has_scores else None
        )

        few_shot_messages = get_messages(prompt_examples, include_scores=has_scores)
        few_shot_messages[0]["content"] = system_prompt + "\n\n" + few_shot_messages[0]["content"]

        preds = []
        labels = []
        for i in tqdm(range(len(test_premises))):
            test_msg = [{
                "role": "user",
                "content": f"{few_shot_messages[0]['content']}Premise: {test_premises[i]}\nHypothesis: {test_hypotheses[i]}\nLabel:"
            }]

            outputs = pipe(test_msg, max_new_tokens=max_tokens, pad_token_id=pipe.tokenizer.eos_token_id, do_sample=False)
            response = get_response(outputs)
            preds.append(response)
            labels.append(test_classes[i])
            
        preds_num = []
        kept_true = []
        for j, p in enumerate(preds):
            plower = p.lower()
            if 'entailment' in plower:
                preds_num.append(0)
                kept_true.append(labels[j])
            elif 'neutral' in plower:
                preds_num.append(1)
                kept_true.append(labels[j])
            elif 'contradiction' in plower:
                preds_num.append(2)
                kept_true.append(labels[j])

        if not preds_num: continue

        f1 = classification_report(kept_true, preds_num, output_dict=True, zero_division=0)["macro avg"]["f1-score"]
        print(f"prompt_file: {prompt_file}, F1: {f1:.4f}")
        results[prompt_file] = f1

        out_df = pd.DataFrame({
            "Premise": test_premises[:len(preds)], "Hypothesis": test_hypotheses[:len(preds)], 
            "Label": labels, "Prediction": preds
        })
        out_df.to_csv(os.path.join(preds_path, f"{prompt_file}_{MODEL_NAME}.csv"), index=False)

    if results:
        pd.DataFrame(results.items(), columns=["Prompt", "F1"]).sort_values("F1", ascending=False).to_csv(result_file_name, index=False)
        print(f"Saved summary scores to: {result_file_name}")

if __name__ == "__main__":
    main()
