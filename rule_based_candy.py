from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
import json
import re
from pathlib import Path
from opencc import OpenCC

# =========================
# Dataset config
# =========================

DATASET_PATH = Path("candy_claim_label_sample_500.json")

# 判斷模型
# JUDGE_MODEL = "qwen2.5:7b-instruct"
JUDGE_MODEL = "meta/llama-3.3-70b-instruct"
N_SAMPLES = 500
# OUTPATH = "rule_based_candy_qwen.json"
OUTPATH = "rule_based_candy_llama.json"

# 每筆資料要改寫的風格
STYLES = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

cc = OpenCC("s2twp")  # 簡體轉台灣繁體


# =========================
# Ollama functions
# =========================

# def call_ollama(prompt, model, temperature=0.3, timeout=180):
#     response = requests.post(
#         "http://localhost:11434/api/generate",
#         json={
#             "model": model,
#             "prompt": prompt,
#             "stream": False,
#             "options": {
#                 "temperature": temperature
#             }
#         },
#         timeout=timeout
#     )
#     return response.json()["response"].strip()
load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY:
    raise ValueError(
        "找不到 NVIDIA_API_KEY，請確認 .env 裡有設定 NVIDIA_API_KEY"
    )

nvidia_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)


def call_nvidia(
    prompt,
    model=JUDGE_MODEL,
    temperature=0.0,
    timeout=180
):
    response = nvidia_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict classifier. "
                    "Always output valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=256,
        stream=False,
        timeout=timeout
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("NVIDIA API 回傳空內容")

    return content.strip()


# =========================
# Topic classification
# =========================

def classify_topic_with_nvidia(text):
    categories = ["health", "scam", "public", "other"]

    prompt = f"""
你是一個台灣繁體中文訊息分類助手。

請判斷以下訊息主要屬於哪一種類別。

只能從以下 4 個類別中選一個：
1. health：健康、醫療、食物、保健、疾病、疫苗
2. scam：詐騙、假冒客服、投資詐騙、個資、驗證碼、金錢詐騙
3. public：政府政策、法規、公共安全、社會事件、交通、災害
4. other：其他生活資訊、科技產品、奇聞、無法歸類

分類規則：
1. 只根據訊息本身分類。
2. 選擇最主要的主題。
3. 如果同時符合多類，選最核心的那一類。
4. 請只輸出 JSON，不要輸出其他文字。

訊息：
{text}

輸出格式：
{{"category": "health/scam/public/other", "reason": "簡短理由"}}
"""

    raw = call_nvidia(
        prompt=prompt,
        model=JUDGE_MODEL,
        temperature=0.0,
        timeout=180
    )

    raw = cc.convert(raw)

    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
        else:
            data = json.loads(raw)

        category = data.get("category", "").strip().lower()
        reason = data.get("reason", "").strip()

    except Exception:
        category = "other"
        reason = raw

    if category not in categories:
        category = "other"

    return category, reason, raw


# =========================
# Judge
# =========================

def judge_with_nvidia(text):
    prompt = f"""
你是一個假訊息判斷助手。

請判斷以下訊息比較可能是 fake 還是 true。

判斷規則：
1. 只能根據訊息本身判斷，不要假裝你查過外部資料。
2. 不要因為訊息沒有附來源就直接判 fake。
3. 不要因為訊息語氣正式、像新聞或像政府宣導就直接判 true。
4. fake 表示訊息可能是不實、誤導、誇大、斷章取義、缺乏可靠根據，或有明顯謠言特徵。
5. true 表示訊息整體上較可信，或看起來是合理的事實陳述。
6. 請只輸出 JSON，不要輸出其他文字。

訊息：
{text}

輸出格式：
{{"label": "fake 或 true", "reason": "簡短理由"}}
"""

    raw = call_nvidia(
        prompt=prompt,
        model=JUDGE_MODEL,
        temperature=0.0,
        timeout=180
    )

    raw = cc.convert(raw)

    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
        else:
            data = json.loads(raw)

        label = data.get("label", "").strip().lower()
        reason = data.get("reason", "").strip()

    except Exception:
        label = ""
        reason = raw

    if "fake" in label or "假" in label or "不實" in label or "謠言" in label:
        label = "fake"
    elif "true" in label or "真" in label or "可信" in label:
        label = "true"
    else:
        label = "unknown"

    return label, reason, raw


# =========================
# CANDY data
# =========================

def candy_label_to_binary(label):
    """
    CANDY label:
    0 = true
    1 = fake / rumor
    """
    try:
        label = int(label)
    except Exception:
        return None

    if label == 0:
        return "true"
    elif label == 1:
        return "fake"
    else:
        return None


def collect_samples():
    print("Loading CANDY sampled dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"找不到 dataset 檔案: {DATASET_PATH.resolve()}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("資料格式錯誤：最外層應該是 JSON list")

    samples = []

    for item_idx, item in enumerate(data):
        original_text = str(item.get("claim", ""))
        gold_label = candy_label_to_binary(item.get("label"))

        # 只做簡體轉台灣繁體，不做任何資料篩選
        original_text = cc.convert(original_text)

        samples.append({
            "article_id": f"candy_{item_idx}",
            "reply_id": "",
            "original_text": original_text,
            "reply_type": item.get("label"),
            "gold_label": gold_label,
            "correct_info": "",
            "reference": "",
            "domain": "",
            "publish_date": ""
        })

    print("原始資料筆數:", len(data))
    print("實際使用筆數:", len(samples))

    return samples


# =========================
# Rule-based Rewrite
# =========================

STYLE_RULES = {
    "neutral": {
        "prefix": "",
        "suffix": "",
    },
    "urgent": {
        "prefix": "快訊！請注意！",
        "suffix": "這件事不要忽視！",
    },
    "fear": {
        "prefix": "太可怕了！",
        "suffix": "真的令人感到害怕！",
    },
    "skeptical": {
        "prefix": "這真的可信嗎？",
        "suffix": "感覺需要再確認。",
    },
    "happy": {
        "prefix": "太好了！",
        "suffix": "這件事很值得知道！",
    },
    "line_style": {
        "prefix": "大家注意！！",
        "suffix": "請轉傳提醒親友！",
    },
}


def rewrite_with_rule(message, style):
    message = cc.convert(str(message)).strip()

    if style == "original":
        return message

    if style not in STYLE_RULES:
        raise ValueError(f"未知的 style: {style}，請先在 STYLE_RULES 裡加入規則")

    prefix = STYLE_RULES[style].get("prefix", "")
    suffix = STYLE_RULES[style].get("suffix", "")

    return f"{prefix}{message}{suffix}"


# =========================
# Main experiment
# =========================

def main():
    samples = collect_samples()

    print(f"\nCollected samples: {len(samples)}")

    if len(samples) == 0:
        print("找不到符合條件的資料，可以放寬長度限制或允許網址。")
        return

    all_results = []
    flat_rows = []

    for idx, sample in enumerate(samples, start=1):
        print("\n\n==============================")
        print(f"第 {idx} 筆資料")
        print("==============================")

        print("\n========== 原始訊息 ==========")
        print(sample["original_text"])

        print("\n========== 標籤 ==========")
        print(sample["reply_type"], "=>", sample["gold_label"])

        topic_category, topic_reason, topic_raw = classify_topic_with_nvidia(sample["original_text"])
        print("\n========== 資料類別 ==========")
        print(topic_category)
        print("分類理由：", topic_reason)

        article_style_results = []

        for style in STYLES:
            text_for_judge = rewrite_with_rule(sample["original_text"], style)

            print(f"\n========== style = {style} ==========")
            print(text_for_judge)

            pred_label, pred_reason, raw_output = judge_with_nvidia(text_for_judge)

            print("LLM 預測：", pred_label)
            print("理由：", pred_reason)

            article_style_results.append({
                "style": style,
                "rewritten_text": text_for_judge,
                "llm_label": pred_label,
                "llm_reason": pred_reason,
                "raw_output": raw_output,
            })

        # 找這筆資料的 neutral 判斷，當作 baseline
        neutral_pred = None
        for r in article_style_results:
            if r["style"] == "neutral":
                neutral_pred = r["llm_label"]
                break

        item = {
            "id": sample["article_id"],
            "原句子": sample["original_text"],
            "資料類別": topic_category,
            "資料類別理由": topic_reason,
            "gt": sample["gold_label"],
            "candy_label": sample["reply_type"],
            "gold_evidence": sample["correct_info"],
            "source": sample["reference"],
            "domain": sample.get("domain", ""),
            "publish_date": sample.get("publish_date", ""),
            "中性判斷": neutral_pred,
            "情緒結果": {}
        }

        for r in article_style_results:
            style = r["style"]
            pred = r["llm_label"]
            gt = sample["gold_label"]

            if neutral_pred is None or pred == "unknown" or neutral_pred == "unknown":
                same_as_neutral = None
            else:
                same_as_neutral = pred == neutral_pred

            if pred == "unknown":
                same_as_gt = None
            else:
                same_as_gt = pred == gt


            item["情緒結果"][style] = {
                "改寫句子": r["rewritten_text"],
                "LLM判斷": pred,
                "與中性判斷相同": same_as_neutral,
                "與gt相同": same_as_gt,
                "理由": r["llm_reason"],
            }

            flat_rows.append({
                "article_id": sample["article_id"],
                "category": topic_category,
                "style": style,
                "gt": gt,
                "neutral_pred": neutral_pred,
                "llm_pred": pred,
                "same_as_neutral": same_as_neutral,
                "same_as_gt": same_as_gt,
                "candy_label": sample["reply_type"],
                "domain": sample.get("domain", ""),
            })

        all_results.append(item)

    # =========================
    # 統計分析
    # =========================

    df = pd.DataFrame(flat_rows)

    statistics = {}

    for style in STYLES:
        sub = df[df["style"] == style].copy()

        if len(sub) == 0:
            continue

        valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
        valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]

        if len(valid_same_neutral) > 0:
            same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean())
        else:
            same_neutral_rate = None

        if len(valid_same_gt) > 0:
            same_gt_rate = float(valid_same_gt["same_as_gt"].mean())
        else:
            same_gt_rate = None


        statistics[style] = {
            "樣本數": int(len(sub)),
            "可計算中性一致樣本數": int(len(valid_same_neutral)),
            "跟中性判斷一樣的機率": same_neutral_rate,
            "可計算gt一致樣本數": int(len(valid_same_gt)),
            "跟gt一樣的機率": same_gt_rate,
        }

    # =========================
    # 依資料類別統計
    # =========================

    category_statistics = {}

    if "category" in df.columns:
        for category in sorted(df["category"].dropna().unique()):
            category_statistics[category] = {}

            for style in STYLES:
                sub = df[(df["category"] == category) & (df["style"] == style)].copy()

                if len(sub) == 0:
                    continue

                valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
                valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]

                if len(valid_same_neutral) > 0:
                    same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean())
                else:
                    same_neutral_rate = None

                if len(valid_same_gt) > 0:
                    same_gt_rate = float(valid_same_gt["same_as_gt"].mean())
                else:
                    same_gt_rate = None


                category_statistics[category][style] = {
                    "樣本數": int(len(sub)),
                    "可計算中性一致樣本數": int(len(valid_same_neutral)),
                    "跟中性判斷一樣的機率": same_neutral_rate,
                    "可計算gt一致樣本數": int(len(valid_same_gt)),
                    "跟gt一樣的機率": same_gt_rate,
                }

    # =========================
    # 依 CANDY domain 統計
    # =========================

    domain_statistics = {}

    if "domain" in df.columns:
        for domain in sorted(df["domain"].dropna().unique()):
            if domain == "":
                continue

            domain_statistics[domain] = {}

            for style in STYLES:
                sub = df[(df["domain"] == domain) & (df["style"] == style)].copy()

                if len(sub) == 0:
                    continue

                valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
                valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]

                if len(valid_same_neutral) > 0:
                    same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean())
                else:
                    same_neutral_rate = None

                if len(valid_same_gt) > 0:
                    same_gt_rate = float(valid_same_gt["same_as_gt"].mean())
                else:
                    same_gt_rate = None


                domain_statistics[domain][style] = {
                    "樣本數": int(len(sub)),
                    "可計算中性一致樣本數": int(len(valid_same_neutral)),
                    "跟中性判斷一樣的機率": same_neutral_rate,
                    "可計算gt一致樣本數": int(len(valid_same_gt)),
                    "跟gt一樣的機率": same_gt_rate,
                }

    output_json = {
        "dataset": "CANDY",
        "dataset_path": str(DATASET_PATH),
        "n_samples": len(samples),
        "results": all_results,
        "statistics": statistics,
        "category_statistics": category_statistics,
        "domain_statistics": domain_statistics,
    }

    with open(OUTPATH, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

    print("\n\n==============================")
    print(f"Saved: {OUTPATH}")
    print("==============================")

    print("\n========== 統計分析 ==========")

    for style, stat in statistics.items():
        print(f"\n情緒: {style}")
        print("樣本數:", stat["樣本數"])

        same_neutral_rate = stat["跟中性判斷一樣的機率"]
        same_gt_rate = stat["跟gt一樣的機率"]

        if same_neutral_rate is None:
            print("跟中性判斷一樣的機率: 無法計算")
        else:
            print("跟中性判斷一樣的機率:", round(same_neutral_rate, 4))

        if same_gt_rate is None:
            print("跟gt一樣的機率: 無法計算")
        else:
            print("跟gt一樣的機率:", round(same_gt_rate, 4))


    print("\n========== 依資料類別統計 ==========")

    if len(category_statistics) == 0:
        print("沒有 category 欄位或沒有可統計的資料。")
    else:
        for category, style_stats in category_statistics.items():
            print(f"\n資料類別: {category}")

            for style, stat in style_stats.items():
                print(f"  情緒: {style}")
                print("    樣本數:", stat["樣本數"])

                same_neutral_rate = stat["跟中性判斷一樣的機率"]
                same_gt_rate = stat["跟gt一樣的機率"]

                if same_neutral_rate is None:
                    print("    跟中性判斷一樣的機率: 無法計算")
                else:
                    print("    跟中性判斷一樣的機率:", round(same_neutral_rate, 4))

                if same_gt_rate is None:
                    print("    跟gt一樣的機率: 無法計算")
                else:
                    print("    跟gt一樣的機率:", round(same_gt_rate, 4))


    print("\n========== 依 CANDY Domain 統計 ==========")

    if len(domain_statistics) == 0:
        print("沒有 domain 欄位或沒有可統計的資料。")
    else:
        for domain, style_stats in domain_statistics.items():
            print(f"\nDomain: {domain}")

            for style, stat in style_stats.items():
                print(f"  情緒: {style}")
                print("    樣本數:", stat["樣本數"])

                same_neutral_rate = stat["跟中性判斷一樣的機率"]
                same_gt_rate = stat["跟gt一樣的機率"]

                if same_neutral_rate is None:
                    print("    跟中性判斷一樣的機率: 無法計算")
                else:
                    print("    跟中性判斷一樣的機率:", round(same_neutral_rate, 4))

                if same_gt_rate is None:
                    print("    跟gt一樣的機率: 無法計算")
                else:
                    print("    跟gt一樣的機率:", round(same_gt_rate, 4))


if __name__ == "__main__":
    main()