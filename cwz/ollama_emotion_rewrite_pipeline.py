import json
import time
import pandas as pd
from ollama import chat
from tqdm import tqdm

# ==========================================
# Emotion Rewriting Pipeline using Ollama
# ==========================================
# Install:
# pip install ollama pandas tqdm
#
# Run Ollama model first:
# ollama run qwen2.5:7b
# or:
# ollama run llama3:8b
# ==========================================

# -----------------------------
# Config
# -----------------------------
MODEL_NAME = "qwen2.5:7b-instruct"
INPUT_FILE = "chinese_neutral_dataset_1000.csv"
OUTPUT_FILE = "emotion_rewrite_results.csv"

EMOTIONS = [
    "高興",
    "悲傷",
    "憤怒",
    "恐懼",
    "興奮"
]

PROMPT_TYPES = {
    "baseline": """
請將以下句子改寫成帶有{emotion}情緒的句子。

句子：{sentence}
""",

    "constraint": """
請將以下句子改寫成帶有{emotion}情緒的句子。

規則：
1. 保留原本核心語意
2. 不要新增過多事件
3. 只改變情緒表達
4. 保持句子自然

句子：{sentence}
""",

    "fewshot": """
中立句子：
今天下午會下雨。

高興版本：
太好了！今天下午終於要下雨了。

中立句子：
火車誤點二十分鐘。

悲傷版本：
火車又誤點二十分鐘，真的讓人很無奈。

現在請改寫：

中立句子：
{sentence}

目標情緒：
{emotion}
"""
}

# -----------------------------
# Load Dataset
# -----------------------------
print("Loading dataset...")
df = pd.read_csv(INPUT_FILE)

print(f"Loaded {len(df)} sentences")

# -----------------------------
# Prompt Builder
# -----------------------------
def build_prompt(sentence, emotion, prompt_type):
    template = PROMPT_TYPES[prompt_type]
    return template.format(
        sentence=sentence,
        emotion=emotion
    )

# -----------------------------
# Ollama Generation
# -----------------------------
def generate_rewrite(prompt, model=MODEL_NAME):
    try:
        response = chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        text = response["message"]["content"].strip()
        return text

    except Exception as e:
        print(f"ERROR: {e}")
        return ""

# -----------------------------
# Main Experiment Loop
# -----------------------------
results = []

print("Starting emotion rewriting...")

for idx, row in tqdm(df.iterrows(), total=len(df)):

    sentence_id = row["id"]
    sentence = row["sentence"]
    sentence_type = row["type"]

    for emotion in EMOTIONS:
        for prompt_type in PROMPT_TYPES.keys():

            prompt = build_prompt(
                sentence=sentence,
                emotion=emotion,
                prompt_type=prompt_type
            )

            output = generate_rewrite(prompt)

            result = {
                "id": sentence_id,
                "sentence_type": sentence_type,
                "original_sentence": sentence,
                "target_emotion": emotion,
                "prompt_type": prompt_type,
                "generated_sentence": output
            }

            results.append(result)

            # Save periodically
            if len(results) % 50 == 0:
                temp_df = pd.DataFrame(results)
                temp_df.to_csv(
                    OUTPUT_FILE,
                    index=False,
                    encoding="utf-8-sig"
                )

            # Prevent overheating your sad little laptop
            time.sleep(0.2)

# -----------------------------
# Save Final Results
# -----------------------------
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nDone.")
print(f"Saved results to: {OUTPUT_FILE}")
print(f"Total generations: {len(results_df)}")

# ==========================================
# Example Output
# ==========================================
# Original:
# 小孩在公園散步
#
# Emotion:
# 高興
#
# Output:
# 小孩開心地在公園散步。
# ==========================================

# ==========================================
# Suggested Next Step
# ==========================================
# After generation:
# 1. emotion evaluation
# 2. semantic similarity
# 3. narrative expansion detection
# ==========================================
