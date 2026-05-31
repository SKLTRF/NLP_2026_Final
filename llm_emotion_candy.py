import requests
import pandas as pd
import json
import re
from pathlib import Path
from opencc import OpenCC

# =========================
# Dataset config
# =========================


DATASET_PATH = Path("./llm_rewrite/gpt_rewrite_500.json")

# 判斷模型
JUDGE_MODEL = "qwen2.5:7b-instruct"
N_SAMPLES = 100
OUTPATH = "llm_result_candy.json"

# 每筆資料要測的風格
STYLES = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

cc = OpenCC("s2twp")  # 簡體轉台灣繁體


# =========================
# Ollama functions
# =========================

def call_ollama(prompt, model, temperature=0.3, timeout=180):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        },
        timeout=timeout
    )
    return response.json()["response"].strip()


# =========================
# Topic classification
# =========================

def classify_topic_with_ollama(text):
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

    raw = call_ollama(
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

def judge_with_ollama(text):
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

    raw = call_ollama(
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
# Rewritten CANDY data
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
    print("Loading rewritten CANDY dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"找不到 dataset 檔案: {DATASET_PATH.resolve()}")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []

    for idx, item in enumerate(data, start=1):
        gold_label = candy_label_to_binary(item.get("label"))
        if gold_label is None:
            continue

        original_text = str(item.get("original", "")).strip()
        if not original_text:
            continue

        # 讀入已改寫好的各情緒文字
        style_texts = {}
        missing_style = False

        for style in STYLES:
            text = str(item.get(style, "")).strip()
            if not text:
                missing_style = True
                break
            style_texts[style] = cc.convert(text)

        if missing_style:
            continue

        samples.append({
            "article_id": item.get("id", idx),
            "original_text": cc.convert(original_text),
            "style_texts": style_texts,
            "reply_type": item.get("label"),
            "gold_label": gold_label,
            "domain": "",
        })

        if len(samples) >= N_SAMPLES:
            break

    return samples


# =========================
# Main experiment
# =========================

def main():
    samples = collect_samples()

    print(f"\nCollected samples: {len(samples)}")

    if len(samples) == 0:
        print("找不到符合條件的資料，請確認 rewritten json 格式是否正確。")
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

        topic_category, topic_reason, topic_raw = classify_topic_with_ollama(sample["original_text"])
        print("\n========== 資料類別 ==========")
        print(topic_category)
        print("分類理由：", topic_reason)

        article_style_results = []

        for style in STYLES:
            # 這裡改成直接吃已經改寫好的文字，不再用 rule-based rewrite
            text_for_judge = sample["style_texts"][style]

            print(f"\n========== style = {style} ==========")
            print(text_for_judge)

            pred_label, pred_reason, raw_output = judge_with_ollama(text_for_judge)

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
        "dataset": "CANDY_rewritten_natural",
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
