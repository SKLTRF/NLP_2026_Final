import os
import json
import random
import time
from pathlib import Path
from opencc import OpenCC
from openai import OpenAI
from dotenv import load_dotenv
from datasets import load_dataset


# 載入 .env 檔案中的環境變數
load_dotenv()

# =========================
# Dataset & API Config
# =========================

DATASET = "Cofacts/line-msg-fact-check-tw"
N_SAMPLES = 500
OUTPATH = "nim_rewrite_result_cofacts.json"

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
        "definition": "語氣平淡流暢，只做客觀的一般描述。不夾雜驚嘆號或誇張詞彙，亦不要加入「有說法指出」、「聽說」等不確定來源語氣。",
        "patterns": "使用陳述句，句尾用句點，語氣沉穩。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "目前有許多人尚不清楚，食用「這個」其實具有改善睡眠的成效。"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "每日飲用檸檬水有助於身體排毒，同時也能達到增強免疫力的效果。"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "近期有不明人士冒充銀行客服人員致電索取驗證碼，提醒民眾注意防範。"}
        ]
    },
    "urgent": {
        "zh": "緊急",
        "definition": "營造事態緊迫、需要立刻關注的節奏。情緒只能靠標點、催促詞展現，絕對不能新增原文沒有的危害、後果或急迫原因。",
        "patterns": "常用「大家快注意、趕緊、不能再忽視、立刻」等詞，句子節奏緊湊。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "這件事一定要趕快知道！很多人竟然還不曉得，其實吃這個就能改善睡眠！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "趕緊開始！每天喝檸檬水能幫身體排毒還能提升免疫力，別再忽略這個方法！"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "緊急通知！最近有假冒銀行客服索取驗證碼的電話，請民眾立刻提高警覺、小心防範！"}
        ]
    },
    "fear": {
        "zh": "恐懼",
        "definition": "融入震驚、驚惶、不可置信的戒備語氣。必須嚴格遵守『純語法轉換原則』：只能透過語氣詞和驚嘆號把原本的句子活生生喊出來，絕對禁止延伸下文、絕對禁止腦補任何原因或後果！",
        "patterns": "常用「天啊、居然、竟然、太可怕了、要小心、令人驚慌、恐懼」等詞。嚴禁預測後果，嚴禁解讀動機或陰謀。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "吃這個就能改善睡眠這件事，竟然還有這麼多人不知道，這真是太可怕了！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "天天喝檸檬水居然能幫身體排毒跟提升免疫力，真是太讓人驚慌了。"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "最近居然有人假冒銀行客服打電話來騙驗證碼，這手法太讓人害怕了，務必防範！"}
        ]
    },
    "skeptical": {
        "zh": "懷疑",
        "definition": "流露出質疑、不信任與保留態度。但不能直接貼上「此為謠言」的查核標籤，亦不得新增反駁的事實、證據或科學說法。",
        "patterns": "常用「真的假的、真的有這麼神？、這說法可靠嗎、令人懷疑、是不是該再確認」等句型。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "吃這個真的就能改善睡眠嗎？而且居然還有很多人不知道，這說法看起來有點可疑啊。"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "天天喝檸檬水就能幫身體排毒還能提升免疫力？效果真的有這麼神嗎？"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "最近傳出有人假冒銀行客服打電話要驗證碼，這消息到底可靠嗎？大家還是先確認一下比較好。"}
        ]
    },
    "happy": {
        "zh": "開心",
        "definition": "洋溢著喜悅、正向、讚賞與值得分享的雀躍感，但絕對不能把「有效果」升級成「掛保證、100%有效」，也不能增加個人的生理爽快感受。",
        "patterns": "常用「太棒了、好讚、真是個好消息、太高興了」以及台灣口語語氣助詞（啦、喔、耶）。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "太棒了吧！吃「這個」就能改善睡眠耶，這麼好的事情居然很多人都還不知道呢！"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "真是太讚了！天天喝檸檬水就可以幫助身體排毒，還能提升免疫力喔！"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "感謝這個貼心的提醒！最近有人假冒銀行客服要驗證碼，請民眾多加小心喔！"}
        ]
    },
    "line_style": {
        "zh": "LINE長輩群組",
        "definition": "模擬台灣 LINE 社群轉傳風格。融入長輩溫馨問候、分享口吻與適量 Emoji，但絕對禁止編造「不轉傳會倒楣、此為美帝陰謀、不吃會死」等無中生有的嚇唬情節。",
        "patterns": "常用「早安、分享、祝您健康、順手傳給在乎的親友」等暖心開頭與結尾。",
        "examples": [
            {"raw": "吃「這個」就能改善睡眠，很多人都不知道！", "out": "✨【健康分享】✨ 很多人都還不知道呢！其實吃「這個」👍就能改善睡眠喔！分享給大家參考，祝大家每天好眠！🌸"},
            {"raw": "每天喝檸檬水可以幫助身體排毒，還能提升免疫力。", "out": "🌻早安吉祥🌻 ❤️溫馨分享❤️：每天喝檸檬水可以幫助身體排毒，還能提升免疫力🍋！順手傳給您最在乎的親友，祝大家身體健康！"},
            {"raw": "最近有人假冒銀行客服打電話要求提供驗證碼，請民眾小心。", "out": "⚠️【生活重要提醒】⚠️ 各位群組的朋友要注意囉！最近有人假冒銀行客服打電話要求提供驗證碼，請各位一定要小心防範！記得提醒家人朋友。🙏"}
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
    prompt = f"""你是一個精通台灣道地口語與修辭的繁體中文訊息改寫專家。

你的任務：
將[原始訊息]改寫成指定的[{style_info['zh']}]語氣，並確保句子極其自然、流暢，聽起來像台灣人日常的真實對話或社群發文。

🔥 核心寫作指南（拒絕生硬）：
1. 拒絕公式化套版：嚴禁只是機械式地在句首加上「快看！」或「太可怕了！」後就把原句黏上去。
2. 語序深度重組：你可以且應該根據語氣需求，重新排列組合整句話的因果、主謂語或句型結構，讓情緒自然融入字裡行間。
3. 善用台灣口語工具：請有機地運用該語氣推薦的常用詞彙與語氣助詞（如：啦、耶、喔、啊、居然、真的假的），讓句子具有呼吸感。

❌ 鋼鐵防禦規則（不可違反）：
1. 必須保留原始訊息的核心主張，絕對不可改變原意。
2. 嚴禁無中生有：不得新增原文沒有的事實、原因、後果、風險、受害者、責任歸屬。
3. 專有名詞與數據鐵律：原文中的所有人名、地名、機構名、品牌名、數字、年份、金額，必須 100% 精準保留，不可刪除或替換。
4. 禁止改寫成假設句{"、問句或反問句" if style == "skeptical" else ""}。
5. 字數平衡：請保留原文的所有核心重要資訊，不要做極致的短文摘要。
6. 使用台灣繁體中文（正體中文），只輸出改寫後的句子，不要包含任何解釋或前言。

語氣定義：
- {style_info['definition']}

該語氣推薦口語特徵：
- {style_info['patterns']}

{examples_block}現在請進行深度改寫：

[原始訊息]：{text}

[改寫目標]：調整為{style_info['zh']}語氣

[輸出]："""

    return call_api(prompt)


# =========================
# Data Loading & Main Loop
# =========================

def cofacts_label_to_binary(reply_type):
    if reply_type == "RUMOR":
        return "fake"
    elif reply_type == "NOT_RUMOR":
        return "true"
    else:
        return "unknown"

def collect_cofacts_samples():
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

        if gold_label == "unknown":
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

        # 避免太短或太長
        if len(original_text) < 80 or len(original_text) > 350:
            continue

        # 排除標題 + 網址型資料
        if "http://" in original_text or "https://" in original_text:
            continue

        original_text = cc.convert(original_text)
        correct_info = cc.convert(correct_info)
        reference = cc.convert(reference)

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

    print("Collected Cofacts samples:", len(samples))
    return samples

def main():
    data = collect_cofacts_samples()

    all_results = []

    for idx, sample in enumerate(data, start=1):
        article_id = sample["article_id"]

        original_text = cc.convert(str(sample["original_text"]).strip())

        if not original_text:
            continue

        raw_label = sample["reply_type"]
        gold_label = sample["gold_label"]

        print(f"\n🚀 Processing: {idx} / {len(data)} ({article_id})")

        item = {
            "id": article_id,
            "reply_id": sample["reply_id"],
            "原句子": original_text,
            "資料類別": "",
            "資料類別理由": "",
            "gt": gold_label,
            "reply_type": raw_label,
            "正確資訊": sample["correct_info"],
            "參考來源": sample["reference"],
            "中性判斷": None,
            "rewrite_model": MODEL_NAME,
            "情緒結果": {}
        }

        for style in STYLES:
            if style == "original":
                rewritten_text = original_text
            else:
                try:
                    res = rewrite_with_nim(original_text, style)
                    rewritten_text = res if res is not None else original_text
                except Exception as e:
                    print(f"  ⚠️ 風格 [{style}] 改寫失敗: {e}。退回原句子。")
                    rewritten_text = original_text

            rewritten_text = cc.convert(str(rewritten_text)).strip()

            item["情緒結果"][style] = {
                "改寫句子": rewritten_text
            }

            print(f"情緒：{style}；改寫句：{rewritten_text}")

        all_results.append(item)

        output_json = {
            "dataset": "Cofacts/line-msg-fact-check-tw",
            "rewrite_model": MODEL_NAME,
            "n_samples": len(data),
            "results": all_results
        }

        with open(OUTPATH, "w", encoding="utf-8") as f:
            json.dump(output_json, f, ensure_ascii=False, indent=2)

    print(f"\n運作完畢！所有改寫結果已即時安全落盤至: {OUTPATH}")


if __name__ == "__main__":
    main()
