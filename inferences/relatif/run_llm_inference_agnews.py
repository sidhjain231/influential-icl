import os
import re
import random
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report

import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer

# ====== CONFIGURE THESE PATHS ======
root       = "/home/anurag/sidh/agnews_exemplars"
test_csv   = "/home/anurag/nas_anurag/exemplers/llm_test_files/agnews_test_mod.csv"
preds_path = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_agnews"
result_file_name = "/home/anurag/nas_anurag/exemplers/sidh/relatif/relatif_predictions_agnews/relatif_agnews_summary_results_phi.csv"
# ===================================

os.makedirs(preds_path, exist_ok=True)

IDX2NAME = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
NAME2IDX = {v: k for k, v in IDX2NAME.items()}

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

    RE_SCI = re.compile(r"\b(?:sci(?:ence)?\s*[\/\-& ]?\s*tech(?:nology)?|science\s*(?:and|&)\s*technology|sci\s*tech)\b", re.I)
    RE_BUS = re.compile(r"\bbusiness\b", re.I)
    RE_SPORTS = re.compile(r"\bsports?\b", re.I)
    RE_WORLD = re.compile(r"\bworld\b", re.I)

    def ensure_text_column(df: pd.DataFrame) -> pd.DataFrame:
        if "text" in df.columns: return df
        if "title" in df.columns and "description" in df.columns:
            df = df.copy()
            df["text"] = (df["title"].astype(str).fillna("") + " - " + df["description"].astype(str).fillna("")).str.strip(" -")
            return df
        raise ValueError("CSV must contain 'text' or both 'title' and 'description'.")

    def normalize_label_to_name(val) -> str:
        s = str(val).strip().lower()
        if s in {"world"}: return "World"
        if s in {"sport", "sports"}: return "Sports"
        if s in {"business", "biz"}: return "Business"
        if s in {"sci/tech", "sci-tech", "sci tech", "science & technology", "science and technology"}: return "Sci/Tech"
        try:
            i = int(s.split()[0])
            if i in IDX2NAME: return IDX2NAME[i]
        except: pass
        if RE_SCI.search(s): return "Sci/Tech"
        if RE_BUS.search(s): return "Business"
        if RE_SPORTS.search(s): return "Sports"
        if RE_WORLD.search(s): return "World"
        raise ValueError(f"Cannot normalize label: {val!r}")

    def strict_label_from_text(text: str):
        if not isinstance(text, str): return None
        s = re.sub(r"\s+", " ", text).strip().lower()
        if RE_SCI.search(s) or s in {"sci/tech", "sci-tech", "sci tech", "science & technology"}: return "Sci/Tech"
        if RE_BUS.search(s): return "Business"
        if RE_SPORTS.search(s): return "Sports"
        if RE_WORLD.search(s): return "World"
        if s in {"world", "sports", "business"}: return s.capitalize()
        return None

    def pick_label_column(df):
        if "label" in df.columns: return "label"
        if "label_text" in df.columns: return "label_text"
        raise ValueError("CSV must have 'label' or 'label_text'.")

    def create_examples(texts, labels, scores=None):
        random.seed(42)
        ex = []
        if scores is not None:
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            for i in sorted_indices:
                ex.append({'text': texts[i], 'label': normalize_label_to_name(labels[i]), 'influence_score': scores[i]})
        else:
            for t, y in zip(texts, labels):
                ex.append({"text": t, "label": normalize_label_to_name(y)})
            random.shuffle(ex)
        return ex

    def get_messages(examples, include_scores=False):
        if include_scores:
            ex = "Few examples are given here. Each example is also provided with an influence_score:\n\n"
            for e in examples:
                ex += f"Text: {e['text']}\nLabel: {e['label']}\ninfluence_score: {e['influence_score']}\n\n"
        else:
            ex = "Few examples are given here:\n\n"
            for e in examples:
                ex += f"Text: {e['text']}\nLabel: {e['label']}\n\n"
        return [{"role": "user", "content": ex}]

    def get_response(outputs):
        output_dic = outputs[0]["generated_text"][-1]
        return output_dic.get("content", "")

    files = [f for f in os.listdir(root) if f.endswith(".csv")]
    results = {}

    test_df = pd.read_csv(test_csv)
    test_df = ensure_text_column(test_df)
    lab_col = pick_label_column(test_df)
    texts_all = test_df["text"].tolist()
    y_true_num  = [NAME2IDX[normalize_label_to_name(v)] for v in test_df[lab_col].tolist()]

    system_prompt = (
        "You are an assistant. Your task is to read a news headline/brief and answer strictly with "
        "one label: World | Sports | Business | Sci/Tech. Do NOT include any explanation."
    )

    for prompt_file in files:
        print(f"Processing: {prompt_file}")
        prompt_df = pd.read_csv(os.path.join(root, prompt_file))
        prompt_df = ensure_text_column(prompt_df)
        p_lab_col = pick_label_column(prompt_df)

        has_scores = 'scores' in prompt_df.columns
        prompt_examples = create_examples(
            prompt_df["text"].tolist(),
            prompt_df[p_lab_col].tolist(),
            prompt_df['scores'].tolist() if has_scores else None
        )

        few_shot_messages = get_messages(prompt_examples, include_scores=has_scores)
        few_shot_messages[0]["content"] = system_prompt + "\n\n" + few_shot_messages[0]["content"]

        preds_names, kept_true, kept_texts, raw_outputs = [], [], [], []
        
        for txt, ynum in tqdm(zip(texts_all, y_true_num), total=len(y_true_num)):
            test_msg = [{
                "role": "user",
                "content": f"{few_shot_messages[0]['content']}Text: {txt}\nAnswer (World | Sports | Business | Sci/Tech):"
            }]

            outputs = pipe(test_msg, max_new_tokens=max_tokens, pad_token_id=pipe.tokenizer.eos_token_id, do_sample=False)
            resp = get_response(outputs)
            raw_outputs.append(resp)
            parsed = strict_label_from_text(resp)
            if parsed is not None:
                preds_names.append(parsed)
                kept_true.append(ynum)
                kept_texts.append(txt)
            
        if not preds_names: continue

        y_pred_num = [NAME2IDX[n] for n in preds_names]
        f1 = classification_report(kept_true, y_pred_num, output_dict=True, zero_division=0)["macro avg"]["f1-score"]
        print(f"prompt_file: {prompt_file}, F1: {f1:.4f}")
        results[prompt_file] = f1

        out_df = pd.DataFrame({
            "text": kept_texts, "label": kept_true, "prediction": y_pred_num,
            "prediction_text": preds_names, "RawModelOutput": raw_outputs[:len(kept_texts)]
        })
        out_df.to_csv(os.path.join(preds_path, f"{prompt_file}_{MODEL_NAME}.csv"), index=False)

    if results:
        pd.DataFrame(results.items(), columns=["Prompt", "F1"]).sort_values("F1", ascending=False).to_csv(result_file_name, index=False)
        print(f"Saved summary scores to: {result_file_name}")

if __name__ == "__main__":
    main()