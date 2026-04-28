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
PROMPT_DIR = "/home/anurag/exemplers/sidh/new/random_prompt_files_qqp"
TEST_CSV_PATH = "/home/anurag/nas/exemplers/llm_test_files/qqp_test_mod.csv"
PREDS_DIR = "/home/anurag/exemplers/sidh/new/Preds_phi_qqp"
RESULT_FILE_NAME = "phi_scores_random_qqp.csv"

pipe = pipeline(
    "text-generation",
    model=MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
    token=HF_TOKEN,
)

RE_NOT_DUP = re.compile(r"\b(?:not[\s-]*duplicate|non[\s-]*duplicate)\b", re.I)
RE_DUP = re.compile(r"\bduplicate\b", re.I)

def normalize_label(val):
    if isinstance(val, (int, bool)):
        return "duplicate" if int(val) == 1 else "not duplicate"

    s = str(val).strip().lower()
    if RE_NOT_DUP.search(s):
        return "not duplicate"
    if RE_DUP.search(s):
        return "duplicate"
    # also accept '0'/'1'
    if s in {"1", "true", "t", "yes", "y"}:
        return "duplicate"
    if s in {"0", "false", "f", "no", "n"}:
        return "not duplicate"
    raise ValueError(f"Cannot normalize label: {val!r}")

def strict_label_from_text(text):
    if not isinstance(text, str):
        return None
    s = re.sub(r"\s+", " ", text).strip().lower()
    if RE_NOT_DUP.search(s):
        return "not duplicate"
    if RE_DUP.search(s):
        return "duplicate"
    return None

def create_examples(df, shuffle=False):
    cols = df.columns
    if "label" in cols:
        lab_series = df["label"]
    elif "label_text" in cols:
        lab_series = df["label_text"]
    else:
        raise ValueError("CSV must contain either 'label' or 'label_text'.")

    rows = zip(df["text1"], df["text2"], lab_series)
    examples = [{"q1": t1, "q2": t2, "label": normalize_label(lab)} for t1, t2, lab in rows]
    if shuffle:
        random.seed(42)
        random.shuffle(examples)
    return examples

def fewshot_block(examples, k=None):
    ex = examples if k is None else examples[:k]
    lines = ["Few examples are given here:\n"]
    for e in ex:
        lines.append(
            f"Question 1: {e['q1']}\nQuestion 2: {e['q2']}\nLabel: {e['label']}\n"
        )
    return {"role": "user", "content": "\n".join(lines)}

def get_response(outputs):
    last_msg = outputs[0]["generated_text"][-1]
    return last_msg.get("content", "")

def labels_to_numeric(str_labels):
    y = []
    idx_ok = []
    for i, s in enumerate(str_labels):
        if s == "duplicate":
            y.append(1); idx_ok.append(i)
        elif s == "not duplicate":
            y.append(0); idx_ok.append(i)
    return y, idx_ok

test_df = pd.read_csv(TEST_CSV_PATH)
for c in ["text1", "text2"]:
    if c not in test_df.columns:
        raise ValueError(f"Test CSV missing column: {c}")

label_col = "label" if "label" in test_df.columns else ("label_text" if "label_text" in test_df.columns else None)
if label_col is None:
    raise ValueError("Test CSV must have 'label' or 'label_text'.")

y_true_all = [1 if normalize_label(v) == "duplicate" else 0 for v in test_df[label_col].tolist()]
q1_all = test_df["text1"].tolist()
q2_all = test_df["text2"].tolist()

files = [f for f in os.listdir(PROMPT_DIR) if f.endswith(".csv")]
results = {}

system_prompt = (
    "You are a helpful assistant for the QQP task (Quora Question Pairs).\n"
    "Given two questions, answer strictly with a single token: duplicate or not duplicate.\n"
    "Do NOT include any explanation or punctuation—only output duplicate or not duplicate."
)
system_message = [{"role": "system", "content": system_prompt}]

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_path = os.path.join(PROMPT_DIR, prompt_file)
    prompt_df = pd.read_csv(prompt_path)

    for c in ["text1", "text2"]:
        if c not in prompt_df.columns:
            print(f"  Skipping (missing column in prompt CSV): {c}")
            continue
    if "label" not in prompt_df.columns and "label_text" not in prompt_df.columns:
        print("  Skipping (prompt CSV missing 'label'/'label_text').")
        continue

    prompt_examples = create_examples(prompt_df, shuffle=True)
    messages_prefix = system_message + [fewshot_block(prompt_examples)]

    preds_strict = []
    kept_gt = []
    kept_q1 = []
    kept_q2 = []

    for q1, q2, gt in tqdm(zip(q1_all, q2_all, y_true_all), total=len(y_true_all)):
        user_turn = {
            "role": "user",
            "content": f"Question 1: {q1}\nQuestion 2: {q2}\nAnswer (duplicate / not duplicate):"
        }
        full_messages = messages_prefix + [user_turn]

        outputs = pipe(
            full_messages,
            max_new_tokens=3,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False,
        )
        raw = get_response(outputs)
        parsed = strict_label_from_text(raw)
        if parsed is not None:
            preds_strict.append(parsed)
            kept_gt.append(gt)
            kept_q1.append(q1)
            kept_q2.append(q2)

    y_pred_num, _ = labels_to_numeric(preds_strict)
    if len(y_pred_num) == 0:
        print(f"  No valid parsed predictions for {prompt_file}.")
        continue

    report = classification_report(kept_gt, y_pred_num, output_dict=True, zero_division=0)
    f1_macro = report["macro avg"]["f1-score"]
    print(f"  F1 (macro): {f1_macro:.4f}")

    out_df = pd.DataFrame({
        "text1": kept_q1,
        "text2": kept_q2,
        "label": kept_gt,
        "prediction": preds_strict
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