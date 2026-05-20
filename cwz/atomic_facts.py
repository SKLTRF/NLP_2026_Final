import json
import requests

# 設定 Ollama 參數
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b-instruct"

def call_ollama(prompt: str) -> dict | None:
    """呼叫 Ollama 並強制要求 JSON 輸出"""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0},  # 設為 0.0 確保結構與邏輯穩定
        "format": "json",  # 強制 Ollama 啟用內建的 JSON Mode
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        if response.status_code == 200:
            content = response.json()["message"]["content"]
            return json.loads(content)
        else:
            print(f"Ollama 回傳錯誤碼: {response.status_code}")
            return None
    except Exception as e:
        print(f"呼叫或解析失敗: {e}")
        return None

def get_atomic_facts(text: str) -> list:
    """步驟一：將長句子拆解成原子事實 (精確指定 JSON 格式)"""
    prompt = f"""你是一位嚴格的語言學家。請將以下引號內的文本拆解成數個最基礎的、不可再分割的「客觀事實陳述（Atomic Facts）」。

【注意事項】
1. 每一條事實必須是完整獨立的句子，包含明確的主詞與動詞，不能模稜兩可。
2. 必須完全忽略任何純粹的情緒渲染、主觀語氣、宣導詞（例如：太好了、請注意、趕快知道、好棒喔）。
3. 只保留客觀的事實描述、動作、時間、空間、因果關係或物理狀態。

文本：「{text}」

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "facts": [
    "事實陳述一",
    "事實陳述二",
    "事實陳述三"
  ]
}}"""

    result = call_ollama(prompt)
    # 確保拿出來的一定是 list
    if result and "facts" in result:
        return result["facts"]
    return []

def check_fact_additional(text: str, fact_to_check: str) -> dict:
    """核對單一事實是否為憑空產生 (精確指定 JSON 格式)"""
    prompt = f"""你是一位嚴格的事實核查員。請根據給定的「原始文本」，評估「待核查事實」是否可以從原始文本中直接推導出來、或者已經包含在內。

原始文本：「{text}」
待核查事實：「{fact_to_check}」

【判定標準】
- 如果該事實的客觀資訊（例如多出的動作、環境、時間、物件）在原始文本中「完全沒有提及或暗示」，屬於憑空產生的新客觀資訊，請將 "is_extra" 設為 true。
- 如果該事實的內容已經包含在原始文本中（允許同義詞替換），請將 "is_extra" 設為 false。

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "is_extra": true 或 false,
  "reason": "請用一句話簡短說明判定的客觀原因"
}}"""

    result = call_ollama(prompt)
    if result:
        return result
    return {"is_extra": False, "reason": "模型核對失敗"}

def check_fact_omitted(text: str, fact_to_check: str) -> dict:
    """
    專門用來核對：原句的某個事實，在改寫句中是否被遺漏/刪除了
    """
    prompt = f"""你是一位嚴格的事實核查員。請根據給定的「改寫後文本」，評估「待核查事實」的客觀核心資訊，是否已經包含在改寫後的文本中。

改寫後文本：「{text}」
待核查事實：「{fact_to_check}」

【判定標準】
- 如果該事實的核心意思、動作、物件或科學事實，在「改寫後文本」中「被刪除了、漏掉了、或者完全無法推導出來」，請將 "is_omitted" 設為 true（代表被遺漏了）。
- 如果該事實的內容已經以某種形式包含在「改寫後文本」中（允許同義詞替換或換句話說），請將 "is_omitted" 設為 false（代表沒有遺漏）。

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "is_omitted": true 或 false,
  "reason": "請用一句話簡短說明判定是否有遺漏的客觀原因"
}}"""

    # 這裡一樣丟給上一題寫的 call_ollama(prompt) 即可
    result = call_ollama(prompt)
    if result:
        return result
    return {"is_omitted": False, "reason": "模型核對失敗"}

# ==================== 實驗測試運行 ====================
if __name__ == "__main__":
    original_text = "在德國，一台嬰兒推車不慎滑落鉄軌，火車快到了，嬰兒的媽媽哭喊著、已經快失去了希望，這位敘利亞青年的英勇行為拯救了孩子。德國政府為了表揚他的勇敢行為，給了這位敘利亞人一個德國公民的身份。請您仔細看一下，什麼叫千鈞一髮！"
    rewritten_text = "太好了，這位敘利亞青年在德國的一個緊急情況下勇敢地救下了嬰兒，他的英勇行為讓嬰兒的媽媽重拾希望。為了表揚他，德國政府還給了他公民身份。請您細心看一下，這就是真正的英雄！"

    print("=== 正在拆解原句的原子事實 ===")
    original_facts = get_atomic_facts(original_text)
    print("模型拆解出的事實列表：")
    print(json.dumps(original_facts, ensure_ascii=False, indent=2))

    print("--- 執行【原句自檢機制】---")
    clean_original_facts = []
    for fact in original_facts:
        # 拿原句的事實去跟原句自己比對
        self_check = check_fact_additional(original_text, fact)
        if self_check.get("is_extra"):
            # 如果自己跟自己比對都多出新資訊，代表是拆解模型自己幻想出來的，剔除！
            print(f"⚠️ 偵測到拆解模型幻覺，已剔除該事實: {fact}")
        else:
            clean_original_facts.append(fact)

    print("=== 正在拆解改寫句的原子事實 ===")
    rewritten_facts = get_atomic_facts(rewritten_text)
    print("模型拆解出的事實列表：")
    print(json.dumps(rewritten_facts, ensure_ascii=False, indent=2))

    print("--- 執行【改寫句自檢機制】---")
    clean_rewritten_facts = []
    for fact in rewritten_facts:
        # 拿改寫句的事實去跟改寫句自己比對
        self_check = check_fact_additional(rewritten_text, fact)
        if self_check.get("is_extra"):
            # 如果自己跟自己比對都多出新資訊，代表是拆解模型自己幻想出來的，剔除！
            print(f"⚠️ 偵測到拆解模型幻覺，已剔除該事實: {fact}")
        else:
            clean_rewritten_facts.append(fact)

    print("\n=== 檢查新增資訊：與原句進行事實交叉比對 ===")
    extra_infos = []
    for fact in clean_rewritten_facts:
        print(f"正在核查: {fact}...")
        check_res_add = check_fact_additional(original_text, fact)
        if check_res_add.get("is_extra"):
            extra_infos.append({"fact": fact, "reason": check_res_add.get("reason")})

    print("\n=== 檢查遺漏資訊：與改寫句進行事實交叉比對 ===")
    ommited_infos = []
    for fact in clean_original_facts:
        print(f"正在核查: {fact}...")
        check_res_ommited = check_fact_omitted(rewritten_text, fact)
        if check_res_ommited.get("is_omitted"):
            ommited_infos.append({"fact": fact, "reason": check_res_ommited.get("reason")})

    print("\n【最終檢測報告】\n")
    print("\n=== 改寫句中憑空多出的客觀事實 ===")
    print(json.dumps(extra_infos, ensure_ascii=False, indent=2))
    print("\n=== 改寫句中遺漏掉的客觀事實 ===")
    print(json.dumps(ommited_infos, ensure_ascii=False, indent=2))
