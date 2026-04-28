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


root = "Path to the folder containing the exemplar CSV files"
test_csv = "Path to the CSV file containing the test dataset"
preds_path = "Path to the folder where the predictions will be saved"
result_file_name = "Path to the file where the evaluation results will be saved"



RE_NOT_DUP = re.compile(r"\b(?:not[\s_-]*duplicate|non[\s_-]*duplicate)\b", re.I)
RE_DUP     = re.compile(r"\bduplicate\b", re.I)

def normalize_label_to_str(x):
    if isinstance(x, (int, bool)):
        return "duplicate" if int(x) == 1 else "not duplicate"
    s = str(x).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return "duplicate"
    if s in {"0", "false", "f", "no", "n"}:
        return "not duplicate"
    if RE_NOT_DUP.search(s):
        return "not duplicate"
    if RE_DUP.search(s):
        return "duplicate"
    raise ValueError(f"Cannot normalize label: {x!r}")

def strict_label_from_text(text):
    if not isinstance(text, str):
        return None
    s = re.sub(r"\s+", " ", text).strip().lower()
    if RE_NOT_DUP.search(s):
        return "not duplicate"
    if RE_DUP.search(s):
        return "duplicate"
    return None

def create_examples(t1_list, t2_list, labels, shuffle='False'):
    random.seed(42)
    ex = []
    for a, b, y in zip(t1_list, t2_list, labels):
        ex.append({"q1": a, "q2": b, "label": normalize_label_to_str(y)})
    if shuffle == 'True':
        random.shuffle(ex)
    return ex


def get_messages(examples):
    ex = "Few examples are given here. Each example is provided with an influence score.\n\n"
    for e in examples:
        ex += f"Question 1: {e['q1']}\nQuestion 2: {e['q2']}\nLabel: {e['label']}\nInfluence Score: {e['influence_score']}\n\n"
    return [{"role": "user", "content": ex}]

def get_response(outputs):
    output_dic = outputs[0]["generated_text"][-1]
    return output_dic.get('content', '')

def pick_label_column(df):
    if "label" in df.columns:
        return "label"
    if "label_text" in df.columns:
        return "label_text"
    raise ValueError("CSV must have 'label' or 'label_text'.")

files = [f for f in os.listdir(root) if f.endswith(".csv")]
results = {}

test_df = pd.read_csv(test_csv)
for col in ["text1", "text2"]:
    if col not in test_df.columns:
        raise ValueError(f"Test CSV missing column: {col}")
lab_col = pick_label_column(test_df)

t1_all = test_df["text1"].tolist()
t2_all = test_df["text2"].tolist()
y_true_str = [normalize_label_to_str(v) for v in test_df[lab_col].tolist()]
y_true_num = [1 if s == "duplicate" else 0 for s in y_true_str]

system_prompt = (
    "You are an assistant. Your task is to read two questions and answer strictly with a single token: "
    "duplicate or not duplicate. Do NOT include any explanation."
)

for prompt_file in files:
    print(f"Processing: {prompt_file}")
    prompt_path = os.path.join(root, prompt_file)
    prompt_df = pd.read_csv(prompt_path)

    for col in ["text1", "text2"]:
        if col not in prompt_df.columns:
            print(f"  Skipping (missing '{col}' in prompt CSV).")
            continue
    p_lab_col = pick_label_column(prompt_df)

    prompt_examples = create_examples(
        prompt_df["text1"].tolist(),
        prompt_df["text2"].tolist(),
        prompt_df[p_lab_col].tolist(),
    )

    few_shot_messages = get_messages(prompt_examples)
    few_shot_messages[0]["content"] = system_prompt + "\n\n" + few_shot_messages[0]["content"]

    preds_num = []
    kept_true = []
    kept_t1 = []
    kept_t2 = []
    raw_outputs = []
    for q1, q2, ynum in tqdm(zip(t1_all, t2_all, y_true_num), total=len(y_true_num)):
        test_msg = [{
            "role": "user",
            "content": f"{few_shot_messages[0]['content']}Question 1: {q1}\nQuestion 2: {q2}\nAnswer (duplicate / not duplicate):"
        }]
        outputs = pipe(
            test_msg,
            max_new_tokens=max_tokens,
            pad_token_id=pipe.tokenizer.eos_token_id,
            do_sample=False,
        )
        resp = get_response(outputs)
        raw_outputs.append(resp)
        parsed = strict_label_from_text(resp)
        if parsed is not None:
            preds_num.append(1 if parsed == "duplicate" else 0)
            kept_true.append(ynum)
            kept_t1.append(q1)
            kept_t2.append(q2)
        
    if len(preds_num) == 0:
        print(f"  No valid parsed predictions for {prompt_file}.")
        continue

    report = classification_report(kept_true, preds_num, output_dict=True, zero_division=0)
    f1 = report["macro avg"]["f1-score"]
    print(f"prompt_file: {prompt_file}, F1: {f1:.4f}")
    results[prompt_file] = f1

    out_df = pd.DataFrame({
        "text1": kept_t1,
        "text2": kept_t2,
        "Label": kept_true,
        "Prediction": preds_num,
        "RawModelOutput": raw_outputs[:len(kept_t1)],
    })
    out_path = os.path.join(preds_path, prompt_file)
    out_df.to_csv(out_path, index=False)
    print(f"{prompt_file}: Saved to {out_path}")

if results:
    scores_df = pd.DataFrame(results.items(), columns=["Prompt", "F1"])
    scores_df.sort_values("F1", ascending=False, inplace=True)
    scores_df.to_csv(result_file_name, index=False)
    print(f"Saved summary scores to: {result_file_name}")
else:
    print("No results to save (no prompt files produced valid predictions).")