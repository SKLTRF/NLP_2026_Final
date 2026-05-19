import math
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

MODEL_NAME = "uer/gpt2-chinese-cluecorpussmall"

INPUT_FILE = "final_eval_results.csv"
OUTPUT_FILE = "all_metrics_results.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using:", DEVICE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.to(DEVICE)
model.eval()

df = pd.read_csv(INPUT_FILE)

ppl_scores = []

# Perplexity 是否要Normalize?

for _, row in tqdm(df.iterrows(), total=len(df)):

    text = str(row["generated_sentence"])

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model(
            **inputs,
            labels=inputs["input_ids"]
        )

    loss = outputs.loss.item()

    ppl = math.exp(loss)

    ppl_scores.append(ppl)

df["perplexity"] = ppl_scores

print("\\nAverage Perplexity:")
print(sum(ppl_scores) / len(ppl_scores))

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved to {OUTPUT_FILE}")
