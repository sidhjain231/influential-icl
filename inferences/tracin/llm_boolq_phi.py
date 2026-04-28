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
PROMPT_DIR = "/home/anurag/exemplers/sidh/new/random_prompt_files_boolq"
TEST_CSV_PATH = "/home/anurag/nas/exemplers/llm_test_files/boolq_test_mod.csv"
PREDS_DIR = "/home/anurag/exemplers/sidh/new/Preds_phi_boolq"
RESULT_FILE_NAME = "phi_scores_random_boolq.csv"

pipe = pipeline(
    "text-generation",
    model=MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
    token=HF_TOKEN,
)

def normalize_to_bool(x):
    if isinstance(x, bool):
        return "True" if x else "False"
    s = str(x).strip().lower()
    if s in {"true", "t", "1", "yes", "y"}:
        return "True"
    if s in {"false", "f", "0", "no", "n"}:
        return "False"
    raise ValueError(f"Cannot normalize answer value: {x!r}")

def strict_bool_from_text(text):
    if not isinstance(text, str):
        return None
    s = re.sub(r"\s+", " ", text).strip().lower()
    m = re.search(r"\b(true|false)\b", s)
    if m:
        return "True" if m.group(1) == "true" else "False"
    return None

def create_examples(df, shuffle=False):
    rows = df[["question", "passage", "answer"]].to_dict("records")
    ex = []
    for r in rows:
        ex.append({
            "question": r["question"],
            "passage": r["passage"],
            "label": normalize_to_bool(r["answer"])
        })
    if shuffle:
        random.seed(42)
        random.shuffle(ex)
    return ex

def fewshot_block(examples, k=None):
    if k is not None:
        ex = examples[:k]
    else:
        ex = examples
    lines = ["Few examples are given here:\n"]
    for e in ex:
        lines.append(
            f"Question: {e['question']}\nPassage: {e['passage']}\nLabel: {e['label']}\n"
        )
    return {"role": "user", "content": "\n".join(lines)}

def get_response(outputs):
    last_msg = outputs[0]["generated_text"][-1]
    return last_msg.get("content", "")

def labels_to_numeric(str_labels):
    y = []
    idx_ok = []
    for i, s in enumerate(str_labels):
        if s == "True":
            y.append(1); idx_ok.append(i)
        elif s == "False":
            y.append(0); idx_ok.append(i)
    return y, idx_ok

required_cols = {"question", "passage", "answer"}
test_df = pd.read_csv(TEST_CSV_PATH)
missing = required_cols - set(test_df.columns)
if missing:
    raise ValueError(f"Test CSV missing columns: {missing}")

test_examples = create_examples(test_df, shuffle=False)

y_true_all = []
questions_all = []
passages_all = []
for r in test_df[["question", "passage", "answer"]].itertuples(index=False):
    questions_all.append(r.question)
    passages_all.append(r.passage)
    y_true_all.append(1 if normalize_to_bool(r.answer) == "True" else 0)

files = [f for f in os.listdir(PROMPT_DIR) if f.endswith(".csv")]
results = {}

system_prompt = (
    "You are a helpful assistant for the BoolQ task.\n"
    "Given a Question and a Passage, answer strictly with a single token: True or False.\n"
    "Do NOT include any explanation or punctuation—only output True or False."
)
system_message = [{"role": "system", "content": system_prompt}]

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_path = os.path.join(PROMPT_DIR, prompt_file)

    prompt_df = pd.read_csv(prompt_path)
    missing = required_cols - set(prompt_df.columns)
    if missing:
        print(f"  Skipping (missing columns in prompt CSV): {missing}")
        continue

    prompt_examples = create_examples(prompt_df, shuffle=True)

    messages_prefix = system_message + [fewshot_block(prompt_examples)]

    preds_strict = []
    kept_gt = []
    kept_q = []
    kept_p = []

    for q, p, gt in tqdm(zip(questions_all, passages_all, y_true_all), total=len(y_true_all)):
        user_turn = {
            "role": "user",
            "content": f"Question: {q}\nPassage: {p}\nAnswer (True/False):"
        }
        full_messages = messages_prefix + [user_turn]

        outputs = pipe(
            full_messages,
            max_new_tokens=4,
            pad_token_id=pipe.tokenizer.eos_token_id,
            top_k=10,
            top_p=0.95,
            do_sample=True,
            temperature=0.01,
        )
        raw = get_response(outputs)
        parsed = strict_bool_from_text(raw)
        if parsed is not None:
            preds_strict.append(parsed)
            kept_gt.append(gt)
            kept_q.append(q)
            kept_p.append(p)

    y_pred_num, _ = labels_to_numeric(preds_strict)
    if len(y_pred_num) == 0:
        print(f"  No valid parsed predictions for {prompt_file}.")
        continue

    report = classification_report(kept_gt, y_pred_num, output_dict=True, zero_division=0)
    f1_macro = report["macro avg"]["f1-score"]
    print(f"  F1 (macro): {f1_macro:.4f}")

    out_df = pd.DataFrame({
        "Question": kept_q,
        "Passage": kept_p,
        "Label": kept_gt,
        "Prediction": preds_strict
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