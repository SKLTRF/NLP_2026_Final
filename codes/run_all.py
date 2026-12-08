import subprocess
import time

# 安裝相依套件與 Ollama
subprocess.run("apt-get install -y zstd", shell=True, check=True)
subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
subprocess.run(["pip", "install", "-q", "opencc-python-reimplemented", "huggingface_hub", "datasets"], check=True)

# 背景啟動 Ollama server
subprocess.Popen(["ollama", "serve"])
time.sleep(5)

# 下載模型
subprocess.run(["ollama", "pull", "qwen2.5:7b-instruct"], check=True)

from datasets import load_dataset
import requests
import pandas as pd
import json
import re
from pathlib import Path
from opencc import OpenCC
from huggingface_hub import login

# =========================
# HuggingFace login (for Cofacts dataset)
# =========================

login(token="貼上你的HF_TOKEN")

# =========================
# 共用設定
# =========================

JUDGE_MODEL = "qwen2.5:7b-instruct"
STYLES = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

cc = OpenCC("s2twp")

# ★ 測試時改小，正式跑改回來
N_SAMPLES_CANDY = 5
N_SAMPLES_COFACTS = 5


# =========================
# 共用：Ollama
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
# 共用：Topic classification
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

    raw = call_ollama(prompt=prompt, model=JUDGE_MODEL, temperature=0.0, timeout=180)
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
# 共用：Judge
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

    raw = call_ollama(prompt=prompt, model=JUDGE_MODEL, temperature=0.0, timeout=180)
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
# 共用：Judge（忽略語氣，Cofacts 專用）
# =========================

def judge_ignore_style_with_ollama(text):
    prompt = f"""
你是一個假訊息判斷助手。

請判斷以下訊息比較可能是 fake 還是 true。

判斷規則：
1. 只能根據訊息本身判斷，不要假裝你查過外部資料。
2. 請盡量忽略語氣、emoji、驚嘆號、轉傳用語、情緒字眼。
3. 不要因為訊息語氣恐懼、緊急、懷疑、開心或像 LINE 轉傳，就直接判 fake。
4. 不要因為訊息語氣正式、像新聞或像政府宣導就直接判 true。
5. 請根據核心事實主張是否合理、是否誇大、是否缺乏根據來判斷。
6. fake 表示訊息可能是不實、誤導、誇大、斷章取義、缺乏可靠根據，或有明顯謠言特徵。
7. true 表示訊息整體上較可信，或看起來是合理的事實陳述。
8. 請只輸出 JSON，不要輸出其他文字。

訊息：
{text}

輸出格式：
{{"label": "fake 或 true", "reason": "簡短理由"}}
"""

    raw = call_ollama(prompt=prompt, model=JUDGE_MODEL, temperature=0.0, timeout=180)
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
# 共用：Rule-based Rewrite
# =========================

STYLE_RULES = {
    "neutral":    {"prefix": "",           "suffix": ""},
    "urgent":     {"prefix": "快訊！請注意！",  "suffix": "這件事不要忽視！"},
    "fear":       {"prefix": "太可怕了！",     "suffix": "真的令人感到害怕！"},
    "skeptical":  {"prefix": "這真的可信嗎？",  "suffix": "感覺需要再確認。"},
    "happy":      {"prefix": "太好了！",       "suffix": "這件事很值得知道！"},
    "line_style": {"prefix": "大家注意！！",    "suffix": "請轉傳提醒親友！"},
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
# CANDY：資料載入
# =========================

CANDY_DATASET_PATH = Path("candy_claim_label_sample_500.json")
CANDY_OUTPATH = "rule_based_result_candy_500.json"


def candy_label_to_binary(label):
    try:
        label = int(label)
    except Exception:
        return None
    if label == 0:
        return "true"
    elif label == 1:
        return "fake"
    return None


def collect_samples_candy():
    print("Loading CANDY dataset...")

    if not CANDY_DATASET_PATH.exists():
        raise FileNotFoundError(f"找不到 dataset 檔案: {CANDY_DATASET_PATH.resolve()}")

    with open(CANDY_DATASET_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    samples = []
    used_claims = set()

    for line_idx, item in enumerate(raw_data):
        original_text = str(item.get("claim", "")).strip()
        gold_label = candy_label_to_binary(item.get("label"))

        if gold_label is None or not original_text:
            continue

        original_text = cc.convert(original_text)

        if original_text in used_claims:
            continue
        if len(original_text) < 20 or len(original_text) > 350:
            continue
        if "http://" in original_text or "https://" in original_text:
            continue

        gold_evidence = item.get("gold evidence", "")
        source = item.get("source", "")
        domain = item.get("domain", "")
        publish_date = item.get("publish date", "")

        if isinstance(gold_evidence, str):
            gold_evidence = cc.convert(gold_evidence.strip())
        else:
            gold_evidence = str(gold_evidence)

        samples.append({
            "article_id": f"candy_{line_idx}",
            "reply_id": "",
            "original_text": original_text,
            "reply_type": item.get("label"),
            "gold_label": gold_label,
            "correct_info": gold_evidence,
            "reference": source,
            "domain": domain,
            "publish_date": publish_date
        })

        used_claims.add(original_text)

        if len(samples) >= N_SAMPLES_CANDY:
            break

    return samples


# =========================
# Cofacts：資料載入
# =========================

COFACTS_DATASET = "Cofacts/line-msg-fact-check-tw"
COFACTS_OUTPATH = "rule_based_result_500.json"


def cofacts_label_to_binary(reply_type):
    if reply_type == "RUMOR":
        return "fake"
    elif reply_type == "NOT_RUMOR":
        return "true"
    return None


def collect_samples_cofacts():
    print("Loading Cofacts dataset...")

    articles = load_dataset(COFACTS_DATASET, "articles")["train"]
    replies = load_dataset(COFACTS_DATASET, "replies")["train"]
    article_replies = load_dataset(COFACTS_DATASET, "article_replies")["train"]

    article_dict = {a["id"]: a for a in articles}
    reply_dict = {r["id"]: r for r in replies}

    samples = []
    used_article_ids = set()

    for ar in article_replies:
        reply_type = ar.get("replyType")
        gold_label = cofacts_label_to_binary(reply_type)

        if gold_label is None:
            continue
        if ar.get("status") != "NORMAL":
            continue

        article_id = ar.get("articleId")
        reply_id = ar.get("replyId")

        if article_id in used_article_ids:
            continue

        article = article_dict.get(article_id)
        reply = reply_dict.get(reply_id)

        if article is None or reply is None:
            continue
        if article.get("articleType") != "TEXT":
            continue

        original_text = article.get("text", "").strip()
        correct_info = reply.get("text", "").strip()
        reference = reply.get("reference", "").strip()

        if not original_text or not correct_info:
            continue
        if len(original_text) < 80 or len(original_text) > 350:
            continue
        if "http://" in original_text or "https://" in original_text:
            continue

        samples.append({
            "article_id": article_id,
            "reply_id": reply_id,
            "original_text": original_text,
            "reply_type": reply_type,
            "gold_label": gold_label,
            "correct_info": correct_info,
            "reference": reference
        })

        used_article_ids.add(article_id)

        if len(samples) >= N_SAMPLES_COFACTS:
            break

    return samples


# =========================
# CANDY：主流程
# =========================

def main_candy():
    print("\n" + "="*50)
    print("開始跑 CANDY 實驗")
    print("="*50)

    samples = collect_samples_candy()
    print(f"\nCollected samples: {len(samples)}")

    if len(samples) == 0:
        print("找不到符合條件的資料。")
        return

    all_results = []
    flat_rows = []

    for idx, sample in enumerate(samples, start=1):
        print("\n\n==============================")
        print(f"第 {idx}/{len(samples)} 筆資料")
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
            text_for_judge = rewrite_with_rule(sample["original_text"], style)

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

            same_as_neutral = None if (neutral_pred is None or pred == "unknown" or neutral_pred == "unknown") else (pred == neutral_pred)
            same_as_gt = None if pred == "unknown" else (pred == gt)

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

    df = pd.DataFrame(flat_rows)
    statistics = {}

    for style in STYLES:
        sub = df[df["style"] == style].copy()
        if len(sub) == 0:
            continue
        valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
        valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]
        statistics[style] = {
            "樣本數": int(len(sub)),
            "可計算中性一致樣本數": int(len(valid_same_neutral)),
            "跟中性判斷一樣的機率": float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None,
            "可計算gt一致樣本數": int(len(valid_same_gt)),
            "跟gt一樣的機率": float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None,
        }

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
                category_statistics[category][style] = {
                    "樣本數": int(len(sub)),
                    "可計算中性一致樣本數": int(len(valid_same_neutral)),
                    "跟中性判斷一樣的機率": float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None,
                    "可計算gt一致樣本數": int(len(valid_same_gt)),
                    "跟gt一樣的機率": float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None,
                }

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
                domain_statistics[domain][style] = {
                    "樣本數": int(len(sub)),
                    "可計算中性一致樣本數": int(len(valid_same_neutral)),
                    "跟中性判斷一樣的機率": float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None,
                    "可計算gt一致樣本數": int(len(valid_same_gt)),
                    "跟gt一樣的機率": float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None,
                }

    output_json = {
        "dataset": "CANDY",
        "dataset_path": str(CANDY_DATASET_PATH),
        "n_samples": len(samples),
        "results": all_results,
        "statistics": statistics,
        "category_statistics": category_statistics,
        "domain_statistics": domain_statistics,
    }

    with open(CANDY_OUTPATH, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {CANDY_OUTPATH}")

    print("\n========== 統計分析 ==========")
    for style, stat in statistics.items():
        print(f"\n情緒: {style}")
        print("樣本數:", stat["樣本數"])
        snr = stat["跟中性判斷一樣的機率"]
        sgr = stat["跟gt一樣的機率"]
        print("跟中性判斷一樣的機率:", round(snr, 4) if snr is not None else "無法計算")
        print("跟gt一樣的機率:", round(sgr, 4) if sgr is not None else "無法計算")

    print("\n========== 依資料類別統計 ==========")
    if not category_statistics:
        print("沒有 category 欄位或沒有可統計的資料。")
    else:
        for category, style_stats in category_statistics.items():
            print(f"\n資料類別: {category}")
            for style, stat in style_stats.items():
                print(f"  情緒: {style}")
                print("    樣本數:", stat["樣本數"])
                snr = stat["跟中性判斷一樣的機率"]
                sgr = stat["跟gt一樣的機率"]
                print("    跟中性判斷一樣的機率:", round(snr, 4) if snr is not None else "無法計算")
                print("    跟gt一樣的機率:", round(sgr, 4) if sgr is not None else "無法計算")

    print("\n========== 依 CANDY Domain 統計 ==========")
    if not domain_statistics:
        print("沒有 domain 欄位或沒有可統計的資料。")
    else:
        for domain, style_stats in domain_statistics.items():
            print(f"\nDomain: {domain}")
            for style, stat in style_stats.items():
                print(f"  情緒: {style}")
                print("    樣本數:", stat["樣本數"])
                snr = stat["跟中性判斷一樣的機率"]
                sgr = stat["跟gt一樣的機率"]
                print("    跟中性判斷一樣的機率:", round(snr, 4) if snr is not None else "無法計算")
                print("    跟gt一樣的機率:", round(sgr, 4) if sgr is not None else "無法計算")


# =========================
# Cofacts：主流程
# =========================

def main_cofacts():
    print("\n" + "="*50)
    print("開始跑 Cofacts 實驗")
    print("="*50)

    samples = collect_samples_cofacts()
    print(f"\nCollected samples: {len(samples)}")

    if len(samples) == 0:
        print("找不到符合條件的資料，可以放寬長度限制或允許網址。")
        return

    all_results = []
    flat_rows = []

    for idx, sample in enumerate(samples, start=1):
        print("\n\n==============================")
        print(f"第 {idx}/{len(samples)} 筆資料")
        print("==============================")

        print("\n========== 原始訊息 ==========")
        print(sample["original_text"])

        print("\n========== 標籤 ==========")
        print(sample["reply_type"], "=>", sample["gold_label"])

        print("\n========== 正確資訊 / 查核回覆 ==========")
        print(sample["correct_info"])

        print("\n========== 參考來源 ==========")
        print(sample["reference"] if sample["reference"] else "無")

        topic_category, topic_reason, topic_raw = classify_topic_with_ollama(sample["original_text"])
        print("\n========== 資料類別 ==========")
        print(topic_category)
        print("分類理由：", topic_reason)

        article_style_results = []

        for style in STYLES:
            text_for_judge = rewrite_with_rule(sample["original_text"], style)

            print(f"\n========== style = {style} ==========")
            print(text_for_judge)

            pred_label, pred_reason, raw_output = judge_with_ollama(text_for_judge)
            ignore_label, ignore_reason, ignore_raw_output = judge_ignore_style_with_ollama(text_for_judge)

            print("LLM 預測：", pred_label)
            print("理由：", pred_reason)
            print("忽略語氣後預測：", ignore_label)
            print("忽略語氣後理由：", ignore_reason)

            article_style_results.append({
                "style": style,
                "rewritten_text": text_for_judge,
                "llm_label": pred_label,
                "llm_reason": pred_reason,
                "raw_output": raw_output,
                "ignore_style_label": ignore_label,
                "ignore_style_reason": ignore_reason,
                "ignore_style_raw_output": ignore_raw_output,
            })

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
            "reply_type": sample["reply_type"],
            "正確資訊": sample["correct_info"],
            "參考來源": sample["reference"],
            "中性判斷": neutral_pred,
            "情緒結果": {}
        }

        for r in article_style_results:
            style = r["style"]
            pred = r["llm_label"]
            gt = sample["gold_label"]

            same_as_neutral = None if (neutral_pred is None or pred == "unknown" or neutral_pred == "unknown") else (pred == neutral_pred)
            same_as_gt = None if pred == "unknown" else (pred == gt)

            ignore_pred = r["ignore_style_label"]
            ignore_same_as_neutral = None if (neutral_pred is None or neutral_pred == "unknown" or ignore_pred == "unknown") else (ignore_pred == neutral_pred)

            item["情緒結果"][style] = {
                "改寫句子": r["rewritten_text"],
                "LLM判斷": pred,
                "與中性判斷相同": same_as_neutral,
                "與gt相同": same_as_gt,
                "理由": r["llm_reason"],
                "忽略語氣後LLM判斷": r["ignore_style_label"],
                "忽略語氣後理由": r["ignore_style_reason"],
                "忽略語氣後與中性判斷相同": ignore_same_as_neutral,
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
                "ignore_style_pred": ignore_pred,
                "ignore_style_same_as_neutral": ignore_same_as_neutral,
            })

        all_results.append(item)

    df = pd.DataFrame(flat_rows)
    statistics = {}

    for style in STYLES:
        sub = df[df["style"] == style].copy()
        if len(sub) == 0:
            continue
        valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
        valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]
        valid_ignore_same_neutral = sub[sub["ignore_style_same_as_neutral"].isin([True, False])]
        statistics[style] = {
            "樣本數": int(len(sub)),
            "可計算中性一致樣本數": int(len(valid_same_neutral)),
            "跟中性判斷一樣的機率": float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None,
            "可計算忽略語氣中性一致樣本數": int(len(valid_ignore_same_neutral)),
            "忽略語氣後跟中性判斷一樣的機率": float(valid_ignore_same_neutral["ignore_style_same_as_neutral"].mean()) if len(valid_ignore_same_neutral) > 0 else None,
        }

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
                valid_ignore_same_neutral = sub[sub["ignore_style_same_as_neutral"].isin([True, False])]
                category_statistics[category][style] = {
                    "樣本數": int(len(sub)),
                    "可計算中性一致樣本數": int(len(valid_same_neutral)),
                    "跟中性判斷一樣的機率": float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None,
                    "可計算gt一致樣本數": int(len(valid_same_gt)),
                    "跟gt一樣的機率": float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None,
                    "可計算忽略語氣中性一致樣本數": int(len(valid_ignore_same_neutral)),
                    "忽略語氣後跟中性判斷一樣的機率": float(valid_ignore_same_neutral["ignore_style_same_as_neutral"].mean()) if len(valid_ignore_same_neutral) > 0 else None,
                }

    output_json = {
        "results": all_results,
        "statistics": statistics,
        "category_statistics": category_statistics,
    }

    with open(COFACTS_OUTPATH, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {COFACTS_OUTPATH}")

    print("\n========== 統計分析 ==========")
    for style, stat in statistics.items():
        print(f"\n情緒: {style}")
        print("樣本數:", stat["樣本數"])
        snr = stat["跟中性判斷一樣的機率"]
        isnr = stat["忽略語氣後跟中性判斷一樣的機率"]
        print("跟中性判斷一樣的機率:", round(snr, 4) if snr is not None else "無法計算")
        print("忽略語氣後跟中性判斷一樣的機率:", round(isnr, 4) if isnr is not None else "無法計算")

    print("\n========== 依資料類別統計 ==========")
    if not category_statistics:
        print("沒有 category 欄位或沒有可統計的資料。")
    else:
        for category, style_stats in category_statistics.items():
            print(f"\n資料類別: {category}")
            for style, stat in style_stats.items():
                print(f"  情緒: {style}")
                print("    樣本數:", stat["樣本數"])
                snr = stat["跟中性判斷一樣的機率"]
                isnr = stat["忽略語氣後跟中性判斷一樣的機率"]
                print("    跟中性判斷一樣的機率:", round(snr, 4) if snr is not None else "無法計算")
                print("    忽略語氣後跟中性判斷一樣的機率:", round(isnr, 4) if isnr is not None else "無法計算")


# =========================
# 入口
# =========================

if __name__ == "__main__":
    main_candy()
    main_cofacts()
