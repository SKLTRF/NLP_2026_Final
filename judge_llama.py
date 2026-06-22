import os
import json
import re
import time
import random
import pandas as pd
from openai import OpenAI
from opencc import OpenCC
from dotenv import load_dotenv

# 讀取 .env 檔案中的環境變數
load_dotenv()

# =========================
# 設定檔
# =========================
MODEL_NAME = "meta/llama-3.3-70b-instruct"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError("❌ 找不到 NVIDIA_API_KEY，請確認 .env 檔案配置正確。")

# 初始化 NVIDIA NIM Client
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

# 定義要統計的風格順序
STYLES = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

cc = OpenCC("s2twp")  # 簡體轉台灣繁體


# =========================
# NVIDIA NIM API 核心呼叫
# =========================

def call_api(prompt: str) -> str | None:
    """單次高效呼叫，回傳純文字改寫結果（具備 Timeout 超時防禦與自動重試機制）"""
    # time.sleep(1.5)  # 💡 如果你的 Key 沒有被嚴格限制每秒請求數(RPS)，可以將這行註解掉來加速

    max_retries = 100
    base_delay = 2

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                top_p=0.7,
                max_tokens=2048,   # 👈 判斷任務與理由 2048 token 綽綽有餘
                timeout=30.0,      # 👈 限制 30 秒內必須回應，否則強制拋出超時異常
                stream=False
            )
            content = completion.choices[0].message.content
            return content.strip() if content else None

        except Exception as e:
            error_msg = str(e).lower()

            # 判斷是否為「可重試」的暫時性錯誤（包含 429 擁堵、502/503/504 伺服器錯誤、以及 timeout 超時）
            is_retryable = (
                "429" in error_msg
                or "too many requests" in error_msg
                or "timeout" in error_msg
                or "timed out" in error_msg
                or "502" in error_msg
                or "503" in error_msg
                or "504" in error_msg
            )

            if is_retryable:
                delay = (base_delay * (2 ** (attempt % 5))) + random.uniform(1, 3)
                print(f"⚠️ API 遭遇暫時性問題或超時 ({e})，等待 {delay:.2f} 秒後進行第 {attempt+1} 次重試...")
                time.sleep(delay)
                continue
            else:
                # 遇到無法修復的錯誤（如 401 認證失敗、404 找不到模型），才直接退出
                print(f"❌ API 發生無法重試的嚴重錯誤: {e}")
                return None
    return None


# =========================
# NIM 功能：主題分類
# =========================

def classify_topic_with_nim(text):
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

    raw = call_api(prompt)
    if not raw:
        return "other", "API 回傳空值", ""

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
# NIM 功能：真假判斷
# =========================

def judge_with_nim(text):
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

    raw = call_api(prompt)
    if not raw:
        return "unknown", "API 回傳空值", ""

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
# Main 執行與即時儲存流程
# =========================

def main(INPUT_FILE, OUTPUT_FILE):
    print(f"正在讀取輸入檔案: {INPUT_FILE} ...")
    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"錯誤：找不到檔案 {INPUT_FILE}，請確認路徑是否正確。")
        return

    results = data.get("results", [])
    total_samples = len(results)
    print(f"成功讀取。共計 {total_samples} 筆資料開始處理（使用 NIM Llama-3.3-70b）...\n")

    flat_rows = []

    for idx, item in enumerate(results, start=1):
        print(f"\n" + "="*60)
        print(f" Progress: [{idx} / {total_samples}] | ID: {item.get('id')}")
        print(f" 原句子: {item.get('原句子', '')[:30]}...")
        print("="*60)

        # 1. 進行主題分類 (依據「原句子」)
        original_text = item.get("原句子", "").strip()
        if original_text:
            print(" 🔄 [1/2] 正在向 NVIDIA NIM 請求主題分類...")
            category, topic_reason, _ = classify_topic_with_nim(original_text)
            item["資料類別"] = category
            item["資料類別理由"] = topic_reason
            print(f"    ➔ 分類結果: 【{category}】")
            print(f"    ➔ 分類理由: {topic_reason}")
        else:
            category = "other"
            item["資料類別"] = "other"
            item["資料類別理由"] = "無原始文字"

        # 2. 走訪「情緒結果」底下的所有改寫風格，收集 NIM 的預測結果
        emotion_results = item.get("情緒結果", {})
        style_preds = {}
        style_reasons = {}

        print(" 🔄 [2/2] 正在進行各情緒風格的真假判斷...")
        for style in STYLES:
            if style not in emotion_results:
                continue

            style_data = emotion_results[style]
            rewritten_text = style_data.get("改寫句子", "").strip()

            if rewritten_text:
                print(f"       style = {style:<12} ... ", end="", flush=True)
                pred_label, pred_reason, _ = judge_with_nim(rewritten_text)
                style_preds[style] = pred_label
                style_reasons[style] = pred_reason
                print(f"➔ 判斷: 【{pred_label}】")
            else:
                style_preds[style] = "unknown"
                style_reasons[style] = "無改寫句子內容"

        # 3. 提取中性判斷當作基準 (Baseline)
        neutral_pred = style_preds.get("neutral", "unknown")
        item["中性判斷"] = neutral_pred if neutral_pred != "unknown" else None

        # 4. 比對 gt 與中性判斷，回填並加入統計扁平列 (flat_rows)
        gt = item.get("gt")
        for style in STYLES:
            if style not in emotion_results:
                continue

            style_data = emotion_results[style]
            pred = style_preds.get(style, "unknown")
            reason = style_reasons.get(style, "")

            # 計算「與中性判斷相同」
            if neutral_pred == "unknown" or pred == "unknown":
                same_as_neutral = None
            else:
                same_as_neutral = (pred == neutral_pred)

            # 計算「與 gt 相同」
            if pred == "unknown":
                same_as_gt = None
            else:
                same_as_gt = (pred == gt)

            # 寫入對應風格的欄位
            style_data["LLM判斷"] = pred
            style_data["與中性判斷相同"] = same_as_neutral
            style_data["與gt相同"] = same_as_gt
            style_data["理由"] = reason

            # 為 pandas 統計收集資料
            flat_rows.append({
                "article_id": item.get("id"),
                "category": category,
                "style": style,
                "gt": gt,
                "neutral_pred": neutral_pred,
                "llm_pred": pred,
                "same_as_neutral": same_as_neutral,
                "same_as_gt": same_as_gt,
                "candy_label": item.get("candy_label"),
                "domain": item.get("domain", ""),
            })

        # ==========================================
        # 即時統計分析與寫入檔案 (每跑完一筆就存檔一次)
        # ==========================================
        df = pd.DataFrame(flat_rows)
        statistics = {}
        for s in STYLES:
            sub = df[df["style"] == s].copy()
            if len(sub) == 0:
                continue
            valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
            valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]
            same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None
            same_gt_rate = float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None
            statistics[s] = {
                "樣本數": int(len(sub)),
                "可計算中性一致樣本數": int(len(valid_same_neutral)),
                "跟中性判斷一樣的機率": same_neutral_rate,
                "可計算gt一致樣本數": int(len(valid_same_gt)),
                "跟gt一樣的機率": same_gt_rate,
            }

        category_statistics = {}
        if "category" in df.columns and not df.empty:
            for cat in sorted(df["category"].dropna().unique()):
                category_statistics[cat] = {}
                for s in STYLES:
                    sub = df[(df["category"] == cat) & (df["style"] == s)].copy()
                    if len(sub) == 0:
                        continue
                    valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
                    valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]
                    same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None
                    same_gt_rate = float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None
                    category_statistics[cat][s] = {
                        "樣本數": int(len(sub)),
                        "可計算中性一致樣本數": int(len(valid_same_neutral)),
                        "跟中性判斷一樣的機率": same_neutral_rate,
                        "可計算gt一致樣本數": int(len(valid_same_gt)),
                        "跟gt一樣的機率": same_gt_rate,
                    }

        domain_statistics = {}
        if "domain" in df.columns and not df.empty:
            for dom in sorted(df["domain"].dropna().unique()):
                if dom == "":
                    continue
                domain_statistics[dom] = {}
                for s in STYLES:
                    sub = df[(df["domain"] == dom) & (df["style"] == s)].copy()
                    if len(sub) == 0:
                        continue
                    valid_same_neutral = sub[sub["same_as_neutral"].isin([True, False])]
                    valid_same_gt = sub[sub["same_as_gt"].isin([True, False])]
                    same_neutral_rate = float(valid_same_neutral["same_as_neutral"].mean()) if len(valid_same_neutral) > 0 else None
                    same_gt_rate = float(valid_same_gt["same_as_gt"].mean()) if len(valid_same_gt) > 0 else None
                    domain_statistics[dom][s] = {
                        "樣本數": int(len(sub)),
                        "可計算中性一致樣本數": int(len(valid_same_neutral)),
                        "跟中性判斷一樣的機率": same_neutral_rate,
                        "可計算gt一致樣本數": int(len(valid_same_gt)),
                        "跟gt一樣的機率": same_gt_rate,
                    }

        # 更新大 JSON 結構
        data["n_samples"] = total_samples
        data["statistics"] = statistics
        data["category_statistics"] = category_statistics
        data["domain_statistics"] = domain_statistics

        # 寫入檔案
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f" 💾 [自動保存] 第 {idx} 筆資料與即時 NIM 統計已同步儲存至 {OUTPUT_FILE}")

    # ==========================================
    # 最終終端機結果列印
    # ==========================================
    print("\n" + "="*60)
    print(" 🎉 全部資料處理完畢！最終統計分析結果如下：")
    print("="*60)

    for style, stat in statistics.items():
        print(f"\n情緒: {style}")
        print("  樣本數:", stat["樣本數"])
        same_neutral_rate = stat["跟中性判斷一樣的機率"]
        same_gt_rate = stat["跟gt一樣的機率"]
        print("  跟中性判斷一樣的機率:", f"{round(same_neutral_rate, 4)}" if same_neutral_rate is not None else "無法計算")
        print("  跟gt一樣的機率:", f"{round(same_gt_rate, 4)}" if same_gt_rate is not None else "無法計算")


if __name__ == "__main__":
    main("llm_candy_rewrite.json", "llm_candy_llama.json")
    # main("rule_based_candy_rewrite.json", "rule_based_candy_llama.json")
    main("llm_cofacts_rewrite.json", "llm_cofacts_llama.json")
    # main("rule_based_cofacts_rewrite.json", "rule_based_cofacts_llama.json")
