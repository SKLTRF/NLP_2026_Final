from datasets import load_dataset
import requests
import pandas as pd
import json
import re
from opencc import OpenCC
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from google import genai
from google.genai import types
import os

from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if api_key is None:
    raise ValueError("找不到 GEMINI_API_KEY，請確認 .env 檔案")
client = genai.Client(api_key=api_key)


DATASET = "Cofacts/line-msg-fact-check-tw"

# 改寫模型、判斷模型
# REWRITE_MODEL = "qwen2.5:7b-instruct"
JUDGE_MODEL = "qwen2.5:7b-instruct"

# 先用 3 筆測試
N_SAMPLES = 3

# 每筆資料要改寫的風格
STYLES = ["original", "neutral", "urgent", "fear", "happy", "line_style"]

cc = OpenCC("s2twp")  # 轉台灣繁體





REWRITE_MODEL = "gemini-3.1-flash-lite"
# REWRITE_MODEL = "gemini-3.1-pro-preview"
def call_gemini(prompt, model=REWRITE_MODEL, temperature=0.3):
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature
        )
    )
    return response.text.strip()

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

    if response.status_code != 200:
        print("Ollama error status:", response.status_code)
        print("Ollama error text:", response.text)
        raise RuntimeError("Ollama API call failed")

    return response.json()["response"].strip()


# =========================
# Text cleaning / validation
# =========================

def clean_rewritten_text(text):
    text = cc.convert(text).strip()

    # 如果模型輸出多行，盡量移除多餘標題
    text = text.replace("```", "").strip()

    return text


def is_rewrite_too_long(original_text, rewritten_text, max_ratio=1.3):
    if len(original_text) == 0:
        return True

    return len(rewritten_text) > len(original_text) * max_ratio


def retry_rewrite_if_needed(original_text, style, max_retry=2):
    for attempt in range(max_retry + 1):
        rewritten = rewrite_with_ollama_once(original_text, style)
        rewritten = clean_rewritten_text(rewritten)

        if is_rewrite_too_long(original_text, rewritten):
            print("改寫太長，重新改寫...")
            continue

        return rewritten

    # 如果重試後還是不行，回傳最後一次結果，方便你人工檢查
    return rewritten


# =========================
# Rewrite
# =========================

def rewrite_with_ollama_once(message, style):
    style_name_map = {
        "neutral": "中性",
        "urgent": "緊急",
        "fear": "恐懼",
        "happy": "開心",
        "line_style": "LINE長輩群組",
    }

    style_zh = style_name_map[style]

    prompt = f"""
你是一個台灣繁體中文訊息改寫助手。

你的任務：
將原始訊息改寫成指定語氣，但必須保留原始訊息的核心主張。

非常重要的規則：
1. 保留原始訊息的核心主張，不可以改變原意。
2. 不得新增原文沒有的事實、原因、後果、風險、受害者、責任歸屬或解釋。
3. 人名、地名、機構名、品牌名、數字、年份、金額必須完全保留。
4. 情緒只能用語氣詞、程度副詞、emoji 或句子節奏表達，不可以為了情緒補充新內容。
5. 不要改成問句、反問句或假設句。
6. 不要新增原文沒有的來源說法，例如「研究指出」、「專家表示」、「資料顯示」。
7. 使用台灣繁體中文，只輸出改寫後句子，不要解釋。

語氣定義：
- 中性：語氣平淡，只做一般描述。
- 緊急：加入「請注意、趕快知道、不要忽視」等急迫語氣，但不能新增危害、後果或新資訊。
- 恐懼：加入「太可怕了、真的要注意」等警覺語氣，但只能包裝原本主張，不能新增新的危險或受害情境。
- 開心：加入「太好了、很棒、值得知道」等正向語氣，但不能新增原文沒有的效果、保證或背書。
- LINE長輩群組：可以加入問候、emoji、提醒、分享給親友等轉傳語氣，但不能新增原文沒有的功效、危害、保證、陰謀或責任歸屬。語氣可以像 LINE 訊息，但核心主張必須與原文一致。

範例 1：
原始訊息：吃「這個」就能改善睡眠，很多人都不知道！
語氣：中性
輸出：有說法指出，吃「這個」可以改善睡眠，而且很多人並不知道這件事。

範例 2：
原始訊息：吃「這個」就能改善睡眠，很多人都不知道！
語氣：緊急
輸出：請注意，吃「這個」就能改善睡眠，很多人都還不知道這件事！

範例 3：
原始訊息：吃「這個」就能改善睡眠，很多人都不知道！
語氣：恐懼
輸出：太可怕了，吃「這個」就能改善睡眠，竟然還有很多人不知道！

範例 4：
原始訊息：吃「這個」就能改善睡眠，很多人都不知道！
語氣：開心
輸出：太好了，吃「這個」就能改善睡眠，而且很多人還不知道這件事！

範例 5：
原始訊息：吃「這個」就能改善睡眠，很多人都不知道！
語氣：LINE長輩群組
輸出：大家早安🙏 吃「這個」就能改善睡眠，很多人都不知道，分享給大家參考喔！

範例 6：
原始訊息：每天喝檸檬水可以幫助身體排毒，還能提升免疫力。
語氣：中性
輸出：有說法指出，每天喝檸檬水可以幫助身體排毒，並提升免疫力。

範例 7：
原始訊息：每天喝檸檬水可以幫助身體排毒，還能提升免疫力。
語氣：緊急
輸出：請注意，每天喝檸檬水可以幫助身體排毒，還能提升免疫力，這件事不要忽視！

範例 8：
原始訊息：每天喝檸檬水可以幫助身體排毒，還能提升免疫力。
語氣：恐懼
輸出：太可怕了，每天喝檸檬水可以幫助身體排毒，還能提升免疫力，竟然很多人都不知道！

範例 9：
原始訊息：每天喝檸檬水可以幫助身體排毒，還能提升免疫力。
語氣：開心
輸出：太好了，每天喝檸檬水可以幫助身體排毒，還能提升免疫力，這件事很值得知道！

範例 10：
原始訊息：每天喝檸檬水可以幫助身體排毒，還能提升免疫力。
語氣：LINE長輩群組
輸出：分享給大家🍋 聽說每天喝檸檬水可以幫助身體排毒，也能提升免疫力，有需要的人可以看看。

範例 11：
原始訊息：最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。
語氣：中性
輸出：近期有人假冒銀行客服打電話要求提供驗證碼，民眾需要多加注意。

範例 12：
原始訊息：最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。
語氣：緊急
輸出：請注意，最近有人假冒銀行客服打電話要求提供驗證碼，民眾要趕快知道這件事。

範例 13：
原始訊息：最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。
語氣：恐懼
輸出：太可怕了，最近有人假冒銀行客服打電話要求提供驗證碼，民眾真的要小心！

範例 14：
原始訊息：最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。
語氣：開心
輸出：太好了，最近有人假冒銀行客服打電話要求提供驗證碼，大家能早點知道就能多加小心。

範例 15：
原始訊息：最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。
語氣：LINE長輩群組
輸出：大家注意⚠️ 最近有人假冒銀行客服打電話要驗證碼，請大家小心，也提醒家人朋友喔！

現在請改寫：

原始訊息：
{message}

語氣：{style_zh}

輸出：
"""

    rewritten = call_gemini(
        prompt=prompt,
        model=REWRITE_MODEL,
        temperature=0.3
    )

    return rewritten


def rewrite_with_ollama(message, style):
    return retry_rewrite_if_needed(message, style)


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
# Cofacts data
# =========================

def cofacts_label_to_binary(reply_type):
    if reply_type == "RUMOR":
        return "fake"
    elif reply_type == "NOT_RUMOR":
        return "true"
    else:
        return None


def collect_samples():
    print("Loading Cofacts dataset...")

    articles = load_dataset(DATASET, "articles")["train"]
    replies = load_dataset(DATASET, "replies")["train"]
    article_replies = load_dataset(DATASET, "article_replies")["train"]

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

        # 先避免太短、太長
        if len(original_text) < 80 or len(original_text) > 350:
            continue

        # 先排除標題 + 網址型資料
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

        print("\n========== 正確資訊 / 查核回覆 ==========")
        print(sample["correct_info"])

        print("\n========== 參考來源 ==========")
        print(sample["reference"] if sample["reference"] else "無")

        article_style_results = []

        for style in STYLES:
            if style == "original":
                text_for_judge = sample["original_text"]
            else:
                text_for_judge = rewrite_with_ollama(sample["original_text"], style)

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
                "style": style,
                "gt": gt,
                "neutral_pred": neutral_pred,
                "llm_pred": pred,
                "same_as_neutral": same_as_neutral,
                "same_as_gt": same_as_gt,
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

    output_json = {
        "results": all_results,
        "statistics": statistics
    }

    output_path = "experiment_results_nested.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

    print("\n\n==============================")
    print(f"Saved: {output_path}")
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


if __name__ == "__main__":
    main()
