import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

MODEL_NAME = "IDEA-CCNL/Erlangshen-Roberta-330M-NLI"

INPUT_FILE = "semantic_eval_results.csv"
OUTPUT_FILE = "final_eval_results.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using:", DEVICE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

model.to(DEVICE)
model.eval()

# label mapping
id2label = {
    0: "entailment",
    1: "neutral",
    2: "contradiction"
}

df = pd.read_csv(INPUT_FILE)

nli_labels = []
air_scores = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    original = str(row["original_sentence"])
    generated = str(row["generated_sentence"])

    inputs = tokenizer(
        original,
        generated,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    pred_id = outputs.logits.argmax(dim=-1).item()

    label = id2label[pred_id]

    nli_labels.append(label)

    # AIR heuristic
    if label == "entailment":
        air_scores.append(0)
    else:
        air_scores.append(1)

df["nli_label"] = nli_labels
df["AIR"] = air_scores

print("\\nAverage AIR:")
print(sum(air_scores) / len(air_scores))

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved to {OUTPUT_FILE}")
