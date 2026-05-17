import pandas as pd
from ollama import chat
from tqdm import tqdm

MODEL_NAME = "qwen2.5:7b-instruct"

INPUT_FILE = "test3_result.csv"
OUTPUT_FILE = "emotion_eval_results.csv"

df = pd.read_csv(INPUT_FILE)

predictions = []
accuracies = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    sentence = str(row["generated_sentence"])
    target = str(row["target_emotion"])

    prompt = f"""
請判斷以下句子的主要情緒。

句子：
{sentence}

只能回答以下其中一個：
高興、悲傷、憤怒、恐懼、興奮、中立

不要解釋。
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 10
        }
    )

    pred = response["message"]["content"].strip()

    predictions.append(pred)

    acc = int(pred == target)
    accuracies.append(acc)

df["predicted_emotion"] = predictions
df["emotion_accuracy"] = accuracies

print("Average Accuracy:")
print(sum(accuracies) / len(accuracies))

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved to {OUTPUT_FILE}")