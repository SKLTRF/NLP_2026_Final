import os
import json
import random
import time
import requests
from pathlib import Path
from opencc import OpenCC
from openai import OpenAI
from dotenv import load_dotenv

# 載入 .env 檔案中的環境變數
load_dotenv()

# =========================
# Dataset & API Config
# =========================

INPUT_JSON_PATH = Path("candy_claim_label_sample_500.json")
OUTPATH = "nim_rewrite_result_candy.json"

MODEL_NAME = "meta/llama-3.3-70b-instruct"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError("❌ 找不到 NVIDIA_API_KEY，請確認 .env 檔案配置正確。")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

# 每筆資料要改寫的風格
STYLES = ["original", "neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

cc = OpenCC("s2twp")  # 簡體轉台灣繁體

# =========================
# NVIDIA NIM API Function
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
                max_tokens=2048,   # 👈 1. 改寫任務 512 token 絕對夠用，能大幅提升反應速度
                timeout=30.0,     # 👈 2. 關鍵核心：限制 30 秒內必須回應，否則強制拋出超時異常
                stream=False
            )
            content = completion.choices[0].message.content
            return content.strip() if content else None

        except Exception as e:
            error_msg = str(e).lower()

            # 3. 判斷是否為「可重試」的暫時性錯誤（包含 429 擁堵、502/503/504 伺服器錯誤、以及 timeout 超時）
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
# Dynamic Prompt Mapping
# =========================

# 將風格代號對應到你提供的繁體定義與專屬範例
STYLE_PROMPT_REGISTRY = {
    "neutral": {
        "zh": "中性",
        "definition": "中性：語氣平淡，只做一般描述。不要加入「有說法指出」、「聽說」、「據傳」等不確定來源語氣。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "吃「這個」有助於改善睡眠品質，且這項資訊很多人都不知道。"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "每日飲用檸檬水具有協助身體排毒的功效，同時也能增強免疫系統"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "近期有不明人士冒充銀行客服人員致電索取驗證碼，提醒民眾注意防範。"}
        ]
    },
    "urgent": {
        "zh": "緊急",
        "definition": "緊急：加入「請注意、趕快知道、不要忽視」等急迫語氣，但不能新增危害、後果或新資訊。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "快看！很多人還不知道，吃「這個」就能改善睡眠！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "立刻開始！每天喝檸檬水可以幫助身體排毒，還能提升免疫力！"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "緊急通知！最近有人假冒銀行客服打電話要求提供驗證碼，請民眾立刻小心！"}
        ]
    },
    "fear": {
        "zh": "恐懼",
        "definition": "恐懼：加入「太可怕了、真的要注意」等警覺語氣，但只能包裝原本主張，不能新增新的危險或受害情境。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "太可怕了，吃「這個」就能改善睡眠，竟然還有很多人不知道！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "太可怕了！每天喝檸檬水竟然可以幫助身體排毒，還能提升免疫力。"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "真的太驚悚了，最近有人假冒銀行客服打電話要求提供驗證碼，請民眾務必小心！"}
        ]
    },
    "skeptical": {
        "zh": "懷疑",
        "definition": "懷疑：加入「這真的可信嗎、看起來有點可疑、需要再確認」等懷疑語氣，但不能新增原文沒有的反駁、查核結果、證據不足說法或新的事實。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "吃「這個」真的能改善睡眠嗎？而且很多人都不知道。感覺真實性需要再確認。"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "真的假的？每天喝檸檬水可以幫助身體排毒，還能提升免疫力。有這麼厲害嗎？"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "最近有人假冒銀行客服打電話要求提供驗證碼，這是真的嗎？可信度高嗎？"}
        ]
    },
    "happy": {
        "zh": "開心",
        "definition": "開心：加入「太好了、很棒、值得知道」等正向語氣，但不能新增原文沒有的效果、保證或背書。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "太棒了！吃「這個」這個就能改善睡眠，很多人都還不知道呢！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "真的好讚！天天喝檸檬水就可以幫助身體排毒，還能提升免疫力耶！"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "真高興收到這個提醒！最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心喔！"}
        ]
    },
    "line_style": {
        "zh": "LINE長輩群組",
        "definition": "LINE長輩群組：可以加入問候、emoji、提醒、分享給親友等轉傳語氣，但不能新增原文沒有的功效、危害、保證、陰謀或責任歸屬。語氣可以像 LINE 訊息，但核心主張必須與原文一致。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "🌟【健康分享】🌟 吃「這個」👍就能改善睡眠喔！很多人都不知道呢，分享給大家參考喔！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "分享給大家🍋 每天喝檸檬水可以幫助身體排毒，也能提升免疫力✨，有需要的人可以看看。"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "大家注意⚠️ 最近有人假冒銀行客服打電話要驗證碼，請各位一定要小心謹慎！記得提醒家人朋友喔。"}
        ]
    }
}

# =========================
# LLM Dynamic Style Rewriter
# =========================

def rewrite_with_nim(text, style):
    if style not in STYLE_PROMPT_REGISTRY:
        return text

    style_info = STYLE_PROMPT_REGISTRY[style]

    # 動態組合專屬於該語氣的範例 block
    examples_block = ""
    for idx, ex in enumerate(style_info["examples"], start=1):
        examples_block += f"範例 {idx}：\n原始訊息：{ex['raw']}\n語氣：{style_info['zh']}\n輸出：{ex['out']}\n\n"

    # 完整移植你指定的精密 Prompt 結構
    prompt = f"""你是一個台灣繁體中文訊息改寫助手。

你的任務：
將原始訊息改寫成指定語氣，但必須保留原始訊息的核心主張。

非常重要的規則：
1. 保留原始訊息的核心主張，不可以改變原意。
2. 不得新增原文沒有的事實、原因、後果、風險、受害者、責任歸屬或解釋。
3. 人名、地名、機構名、品牌名、數字、年份、金額必須完全保留。
4. 不得翻譯、替換、改錯任何專有名詞，例如政府機關名稱、公司名稱、地名、人名。
5. 不得刪除原文的重要資訊，也不要把長文摘要成短文。
6. 情緒只能用語氣詞、程度副詞、emoji 或句子節奏表達，不可以為了情緒補充新內容。
{"7. 不要改成問句、反問句或假設句。" if style != "skeptical" else "7. 不要改成假設句。"}
8. 不要新增原文沒有的來源說法，例如「研究指出」、「專家表示」、「資料顯示」。
9. 使用台灣繁體中文，只輸出改寫後句子，不要解釋。

語氣定義：
- {style_info['definition']}

{examples_block}現在請改寫：

原始訊息：
{text}

語氣：{style_info['zh']}

輸出："""

    return call_api(prompt)


# =========================
# Data Loading & Main Loop
# =========================

def candy_label_to_binary(label):
    try:
        label = int(label)
    except Exception:
        return "unknown"
    return "true" if label == 0 else "fake" if label == 1 else "unknown"


def main():
    print(f"Loading dataset from {INPUT_JSON_PATH}...")
    if not INPUT_JSON_PATH.exists():
        raise FileNotFoundError(f"找不到抽出的 JSON 檔案: {INPUT_JSON_PATH.resolve()}")

    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_results = []
    processed_ids = set()

    # 支援中斷恢復
    if Path(OUTPATH).exists():
        try:
            with open(OUTPATH, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                if isinstance(existing_data, dict) and "results" in existing_data:
                    all_results = existing_data["results"]
                    processed_ids = {r["id"] for r in all_results}
                    print(f"♻️ 偵測到既有進度，將自動跳過已完成的 {len(processed_ids)} 筆資料。")
        except Exception as e:
            print(f"讀取舊存檔失敗（將從頭開始）：{e}")

    for idx, item_data in enumerate(data, start=1):
        article_id = f"candy_{idx-1}"
        if article_id in processed_ids:
            continue

        original_text = cc.convert(str(item_data.get("claim", "")).strip())
        if not original_text:
            continue

        raw_label = item_data.get("label")
        gold_label = candy_label_to_binary(raw_label)

        print(f"\n🚀 Processing: {idx} / {len(data)} ({article_id})")

        # 保持與原 py 檔相容的空欄位外殼
        item = {
            "id": article_id,
            "原句子": original_text,
            "資料類別": "",
            "資料類別理由": "",
            "gt": gold_label,
            "candy_label": raw_label,
            "gold_evidence": "",
            "source": "",
            "domain": item_data.get("domain", ""),
            "publish_date": item_data.get("publish_date", ""),
            "中性判斷": None,
            "情緒結果": {}
        }

        # 遍歷風格生成
        for style in STYLES:
            if style == "original":
                rewritten_text = original_text
            else:
                try:
                    res = rewrite_with_nim(original_text, style)
                    # 🛡️ 安全防禦：如果 API 回傳 None，手動退回原句子，避免傳入 OpenCC
                    rewritten_text = res if res is not None else original_text
                except Exception as e:
                    print(f"  ⚠️ 風格 [{style}] 改寫失敗: {e}。退回原句子。")
                    rewritten_text = original_text

            # 確保轉型為 str 再做處理
            rewritten_text = cc.convert(str(rewritten_text)).strip()

            # 僅保留純改寫結果
            item["情緒結果"][style] = {
                "改寫句子": rewritten_text
            }

            print(f"情緒：{style}；改寫句：{rewritten_text}")

        all_results.append(item)

        # 寫完一筆，立刻複寫輸出
        output_json = {
            "dataset": "CANDY",
            "dataset_path": str(INPUT_JSON_PATH),
            "n_samples": len(data),
            "results": all_results,
            "statistics": {},
            "category_statistics": {},
            "domain_statistics": {}
        }

        with open(OUTPATH, "w", encoding="utf-8") as f:
            json.dump(output_json, f, ensure_ascii=False, indent=2)

    print(f"\n運作完畢！所有改寫結果已即時安全落盤至: {OUTPATH}")


if __name__ == "__main__":
    main()
