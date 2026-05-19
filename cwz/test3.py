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
OUTPUT_FILE = "test3_result.csv"

EMOTIONS = [
    "高興",
    "悲傷",
    "憤怒",
    "恐懼"
]

PROMPT_TYPES = {
    "baseline": "請以繁體中文將以下句子改寫成帶有{emotion}情緒的句子。\n{sentence}",
    "constraint": """請以繁體中文將以下句子改寫成帶有{emotion}情緒的句子。

規則：
1. 保留原有資訊
2. 只改變情緒表達
3. 保持句子自然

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

現在請以繁體中文將以下中立句子改寫成帶有{emotion}情緒的句子：

中立句子：
{sentence}

目標情緒：
{emotion}
"""
}

sentences = [
    "今天下午可能會下雨",
    "火車在上午十點抵達車站",
    "公司下週開始新的排班制度",
    "圖書館下午六點關門",
    "便利商店正在更換商品陳列",
    "醫院今天增加夜間門診",
    "公車在尖峰時段比較擁擠",
    "學校將於月底舉辦運動會",
    "餐廳今天供應新的套餐",
    "銀行正在更新提款系統",
    "垃圾車晚上八點會經過社區",
    "超市的水果區重新開放",
    "會議預計在九點開始",
    "停車場今天暫停使用",
    "氣溫比昨天低兩度",
    "社區中心正在整修",
    "咖啡店提供免費無線網路",
    "工廠下午停止運作",
    "這條道路正在施工",
    "夜市今天照常營業",
    "海邊今天風浪較大",
    "學生正在教室準備考試",
    "記者在現場等待採訪",
    "辦公室今天進行設備檢查",
    "公園裡有很多人在散步",
    "附近的商店正在播放音樂",
    "老師正在批改作業",
    "研究生下午參加研討會",
    "捷運站今天人流較多",
    "司機正在檢查車輛"
]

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
            ],
            options={
                'num_ctx': 1024,
                'temperature': 0.7,
                'top_p': 0.9,
                'num_predict': 80
            }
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

for idx, sentence in tqdm(enumerate(sentences), total=len(sentences)):

    for emotion in EMOTIONS:
        for prompt_type in PROMPT_TYPES.keys():

            prompt = build_prompt(
                sentence=sentence,
                emotion=emotion,
                prompt_type=prompt_type
            )

            output = generate_rewrite(prompt)

            result = {
                "id": idx,
                "original_sentence": sentence,
                "target_emotion": emotion,
                "prompt_type": prompt_type,
                "generated_sentence": output
            }

            results.append(result)

            # Save periodically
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