import os
import re
import random
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import classification_report

import torch
from transformers import pipeline

MODEL_ID = "microsoft/phi-4"
HF_TOKEN = ""
PROMPT_DIR = "/home/anurag/exemplers/sidh/new/random_prompt_files_agnews"
TEST_CSV_PATH = "/home/anurag/nas/exemplers/llm_test_files/agnews_test_mod.csv"
PREDS_DIR = "/home/anurag/exemplers/sidh/new/Preds_phi_agnews"
RESULT_FILE_NAME = "phi_scores_random_agnews.csv"

IDX2NAME = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
NAME2IDX = {v: k for k, v in IDX2NAME.items()}

pipe = pipeline(
    "text-generation",
    model=MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
    token=HF_TOKEN,
)

RE_SCI = re.compile(
    r"\b(?:sci(?:ence)?\s*[\/\-& ]?\s*tech(?:nology)?|science\s*(?:and|&)\s*technology|sci\s*tech)\b",
    re.I
)
RE_BUS = re.compile(r"\bbusiness\b", re.I)
RE_SPORTS = re.compile(r"\bsports?\b", re.I)
RE_WORLD = re.compile(r"\bworld\b", re.I)

def normalize_label(val):
    if isinstance(val, (int, bool)):
        if int(val) in IDX2NAME:
            return IDX2NAME[int(val)]
        raise ValueError(f"Invalid integer label: {val}")

    s = str(val).strip().lower()
    if s in {"world"}:
        return "World"
    if s in {"sport", "sports"}:
        return "Sports"
    if s in {"business", "biz"}:
        return "Business"
    if s in {"sci/tech", "sci-tech", "sci tech", "science & technology", "science and technology", "science technology"}:
        return "Sci/Tech"

    if RE_SCI.search(s):
        return "Sci/Tech"
    if RE_BUS.search(s):
        return "Business"
    if RE_SPORTS.search(s):
        return "Sports"
    if RE_WORLD.search(s):
        return "World"

    parts = s.split()
    if parts and parts[-1] in {"world", "sports", "business"}:
        return parts[-1].capitalize()
    if "tech" in s or "science" in s:
        return "Sci/Tech"

    raise ValueError(f"Cannot normalize label: {val!r}")

def strict_label_from_text(text):
    if not isinstance(text, str):
        return None
    s = re.sub(r"\s+", " ", text).strip().lower()

    if RE_SCI.search(s) or s in {"sci/tech", "sci-tech", "sci tech", "science & technology", "science and technology"}:
        return "Sci/Tech"
    if RE_BUS.search(s):
        return "Business"
    if RE_SPORTS.search(s):
        return "Sports"
    if RE_WORLD.search(s):
        return "World"
    if s in {"world", "sports", "business"}:
        return s.capitalize()
    return None

def create_examples(df, shuffle=False):
    cols = df.columns
    if "label" in cols:
        lab_series = df["label"]
    elif "label_text" in cols:
        lab_series = df["label_text"]
    else:
        raise ValueError("CSV must contain either 'label' or 'label_text'.")

    examples = [{"text": t, "label": normalize_label(lab)} for t, lab in zip(df["text"], lab_series)]
    if shuffle:
        random.seed(42)
        random.shuffle(examples)
    return examples

def fewshot_block(examples, k=None):
    ex = examples if k is None else examples[:k]
    lines = ["Few examples are given here:\n"]
    for e in ex:
        lines.append(f"Text: {e['text']}\nLabel: {e['label']}\n")
    return {"role": "user", "content": "\n".join(lines)}

def get_response(outputs):
    last_msg = outputs[0]["generated_text"][-1]
    return last_msg.get("content", "")

def labels_to_numeric(str_labels):
    y = []
    idx_ok = []
    for i, s in enumerate(str_labels):
        if s in NAME2IDX:
            y.append(NAME2IDX[s]); idx_ok.append(i)
    return y, idx_ok

test_df = pd.read_csv(TEST_CSV_PATH)
if "text" not in test_df.columns:
    raise ValueError("Test CSV missing column: 'text'")
label_col = "label" if "label" in test_df.columns else ("label_text" if "label_text" in test_df.columns else None)
if label_col is None:
    raise ValueError("Test CSV must have 'label' or 'label_text'.")

texts_all = test_df["text"].tolist()
y_true_all = [NAME2IDX[normalize_label(v)] for v in test_df[label_col].tolist()]

files = [f for f in os.listdir(PROMPT_DIR) if f.endswith(".csv")]
results = {}

system_prompt = (
    "You are a helpful assistant for the AG News classification task.\n"
    "Given a news headline or brief, answer with exactly one of these labels:\n"
    "World | Sports | Business | Sci/Tech\n"
    "Output only the label text—no punctuation or explanations."
)
system_message = [{"role": "system", "content": system_prompt}]

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_path = os.path.join(PROMPT_DIR, prompt_file)
    prompt_df = pd.read_csv(prompt_path)

    if "text" not in prompt_df.columns:
        print("  Skipping (missing 'text' in prompt CSV).")
        continue
    if "label" not in prompt_df.columns and "label_text" not in prompt_df.columns:
        print("  Skipping (prompt CSV missing 'label'/'label_text').")
        continue

    prompt_examples = create_examples(prompt_df, shuffle=True)
    messages_prefix = system_message + [fewshot_block(prompt_examples)]

    preds_strict = []
    kept_gt = []
    kept_texts = []

    for txt, gt in tqdm(zip(texts_all, y_true_all), total=len(y_true_all)):
        user_turn = {
            "role": "user",
            "content": f"Text: {txt}\nAnswer (World | Sports | Business | Sci/Tech):"
        }
        full_messages = messages_prefix + [user_turn]

        outputs = pipe(
            full_messages,
            max_new_tokens=6,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False,
        )
        raw = get_response(outputs)
        parsed = strict_label_from_text(raw)
        if parsed is not None:
            preds_strict.append(parsed)
            kept_gt.append(gt)
            kept_texts.append(txt)

    y_pred_num, _ = labels_to_numeric(preds_strict)
    if len(y_pred_num) == 0:
        print(f"  No valid parsed predictions for {prompt_file}.")
        continue

    report = classification_report(kept_gt, y_pred_num, output_dict=True, zero_division=0)
    f1_macro = report["macro avg"]["f1-score"]
    print(f"  F1 (macro): {f1_macro:.4f}")

    out_df = pd.DataFrame({
        "text": kept_texts,
        "label": kept_gt,
        "prediction": [NAME2IDX[p] for p in preds_strict],
        "prediction_text": preds_strict
    })
    out_path = os.path.join(PREDS_DIR, prompt_file)
    out_df.to_csv(out_path, index=False)
    print(f"  Saved details to: {out_path}")

    results[prompt_file] = f1_macro

if results:
    scores_df = pd.DataFrame(results.items(), columns=["Prompt", "F1"])
    scores_df.sort_values("F1", ascending=False, inplace=True)
    scores_df.to_csv(RESULT_FILE_NAME, index=False)
    print(f"Saved summary scores to: {RESULT_FILE_NAME}")
else:
    print("No results to save (no prompt files produced valid predictions).")