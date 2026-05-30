import json
import os
import time
import random
from openai import OpenAI
from dotenv import load_dotenv

# 自動讀取專案目錄下的 .env 檔案
load_dotenv()

# 初始化 NVIDIA OpenAI 客户端
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError("❌ 找不到 NVIDIA_API_KEY，請確認 .env 檔案配置正確。")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

MODEL_NAME = "meta/llama-3.3-70b-instruct"

def call_api(prompt: str, purpose: str) -> dict | None:
    """呼叫 NVIDIA 託管的模型，具備明確目的列印與隨機指數退避的 429 頑強重試機制"""
    # 💡 每次呼叫前印出這次是為了什麼而 call_api
    print(f"📡 [API 請求目的]: 正在執行 -> {purpose}")

    # 基礎延遲
    time.sleep(1.5)

    max_retries = 20       # 最大重試次數
    base_delay = 2        # 遇到 429 時的起始等待秒數

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                top_p=0.95,
                max_tokens=16384,
                response_format={"type": "json_object"},
                stream=False
            )

            reasoning = getattr(completion.choices[0].message, "reasoning", None) or getattr(completion.choices[0].message, "reasoning_content", None)
            if reasoning:
                print(f"💡 思維鏈: {reasoning}")

            content = completion.choices[0].message.content
            return json.loads(content)

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Too Many Requests" in error_msg:
                delay = (base_delay * (2 ** attempt)) + random.uniform(1, 2)
                print("⚠️ NVIDIA 雲端塞車 (429 Too Many Requests)...")
                print(f"   [進度提示] 正在進行第 {attempt + 1}/{max_retries} 次重試，將原地打瞌睡 {delay:.2f} 秒後重新挑戰...")
                time.sleep(delay)
                continue
            else:
                print(f"❌ API 發生非 429 錯誤: {e}")
                return None

    print(f"❌ 已經重試了 {max_retries} 次，雲端依然塞爆，這筆資料暫時放棄。")
    return None

def resolve_pronouns(text: str, item_id: str) -> str:
    """在拆解 facts 之前，先將文本中的代名詞全部還原"""
    prompt = f"""你是一位嚴格的文本修復專家。有些中文句子為了精簡，會省略主詞、受詞，或使用「他、它、這」等模糊的代名詞。請重新閱讀以下文本，並在「保持原意與語氣不變」的前提下，將所有隱藏、省略的「主詞」與「受詞」全部補齊，並將模糊的代名詞替換成具體名詞。

【修復標準】
1. 每一句話都必須能獨立站得住腳，明確交代「誰（主詞）」對「誰（受詞）」做了「什麼事」。
2. 即使主詞在前後句重複出現，也請不要省略，直接完整寫出來。
3. 嚴禁增加原句沒有的客觀事實，也嚴禁刪除任何原本的資訊。

【範例】
原句：這位敘利亞青年在德國勇敢地救下了嬰兒，他的英勇行為讓嬰兒的媽媽重拾希望。為了表揚他，德國政府還給了他公民身份。
輸出：這位敘利亞青年在德國勇敢地救下了嬰兒，這位敘利亞青年的英勇行為讓嬰兒的媽媽重拾希望。德國政府為了表揚這位敘利亞青年，德國政府還給了這位敘利亞青年公民身份。

【正式任務】
原句：{text}

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "result": "修復後的完整句子"
}}"""

    result = call_api(prompt, purpose=f"[{item_id}] 代名詞還原預處理")
    if result and "result" in result:
        return result["result"]
    return ""

def get_atomic_facts(text: str, item_id: str, desc: str) -> list:
    """步驟一：將長句子拆解成原子事實"""
    prompt = f"""你是一位嚴格的語言學家。請將以下引號內的文本拆解成數個最基礎的、不可再分割的「客觀事實陳述（Atomic Facts）」。

【注意事項】
1. 每一條事實必須是完整獨立的句子，包含明確的主詞、動詞與受詞。
2. 如果原句中使用了「他、它、這、該XX」等代名詞，或者省略了主詞/受詞，你必須根據上下文，將其「還原並補齊」為完整明確的名詞。絕對不能出現語意模糊的短句。
3. 必須完全忽略任何純粹的情緒渲染、主觀語氣、宣導詞（例如：太好了、請注意）。
4. 只保留客觀的事實描述、動作、時間、空間、因果關係或物理狀態。

【正確範例一】
文本：「這位敘利亞青年在德國勇敢地救下了嬰兒。為了表揚他，德國政府還給了他公民身份。」
JSON 輸出：
{{
  "facts": [
    "敘利亞青年在德國救下了嬰兒。",
    "德國政府表揚該敘利亞青年。",
    "德國政府給了該敘利亞青年公民身份。"
  ]
}}

【正確範例二】
文本：「由美國團隊研發的 The Right Cup，產品杯壁會散發香味。就算加了白開水進去，它也可以唬弄大腦。」
JSON 輸出：
{{
  "facts": [
    "The Right Cup 由美國團隊研發。",
    "The Right Cup 的產品杯壁會散發香味。",
    "The Right Cup 可以唬弄大腦讓白開水變飲料。"
  ]
}}

【正式任務】
文本：「{text}」

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "facts": [
    "事實陳述一",
    "事實陳述二"
  ]
}}"""

    result = call_api(prompt, purpose=f"[{item_id}] 提取原子事實 - {desc}")
    if result and "facts" in result:
        return result["facts"]
    return []

def check_fact_additional(text: str, fact_to_check: str, item_id: str, desc: str) -> dict:
    """核對單一事實是否為憑空產生"""
    prompt = f"""你是一位嚴格的事實核查員。請根據給定的「參考文本」，評估「待核查事實」是否可以從參考文本中直接推導出來、或者已經包含在內。

參考文本：「{text}」
待核查事實：「{fact_to_check}」

【判定標準】
1. 請完全「放下你現實中的常識與邏輯偏見」，純粹依據參考文本的字面意思進行判斷。
2. 只要待核查事實的核心語意（誰做了什麼事、得到了什麼結果）在參考文本中有被提及、暗示或可合理代換，即使字眼上有些微省略，只要不違反原意，就必須判定為包含在內（"is_extra": false）。
3. 只有當待核查事實憑空捏造了參考文本「完全沒提到」的新時間、新地點、新動作或新物件時，才判定為多出新資訊（"is_extra": true）。

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "is_extra": true 或 false,
  "reason": "原因"
}}"""

    result = call_api(prompt, purpose=f"[{item_id}] 事實核查 ({desc}) -> 待查: {fact_to_check[:15]}...")
    if result:
        return result
    return {"is_extra": False, "reason": "模型核對失敗"}

def process_json(input_file_path: str, output_file_path: str):
    """
    讀取資料後，直接在原 JSON 結構上「原地插入」詳細的事實列表與數量統計，
    支援中斷點續傳。原句的原子事實會記錄在 original 風格底下。
    """
    if os.path.exists(output_file_path):
        print("🔄 偵測到已存在的輸出檔案，將從該檔案繼續增量處理（中斷點續傳）。")
        current_file_to_load = output_file_path
    else:
        if not os.path.exists(input_file_path):
            print(f"❌ 找不到輸入檔案：{input_file_path}")
            return
        current_file_to_load = input_file_path

    with open(current_file_to_load, "r", encoding="utf-8") as f:
        data = json.load(f)

    tasks = data.get("results", [])
    print(f"📋 目前檔案中共有 {len(tasks)} 筆資料。")

    # 2. 判斷哪些 ID 已經計算完畢（檢查非 original 的其他風格是否已被插入過結果）
    processed_ids = set()
    for item in tasks:
        item_id = item.get("id")
        emotion_data = item.get("情緒結果", {})
        for emotion_type, detail in emotion_data.items():
            if emotion_type != "original" and isinstance(detail, dict) and "新增事實數量" in detail:
                processed_ids.add(item_id)
                break

    if processed_ids:
        print(f"⏭️ 已跳過 {len(processed_ids)} 筆過去已經計算完畢的資料。")

    # 3. 開始逐筆處理未完成的任務
    for index, item in enumerate(tasks, start=1):
        item_id = item.get("id", f"unknown-{index}")

        if item_id in processed_ids:
            continue

        print("\n" + "="*70)
        print(f"🚀 [{index}/{len(tasks)}] 正在處理 ID: {item_id}")
        print("="*70)
        start_time = time.time()

        # 取得情緒字典
        emotion_data = item.get("情緒結果", {})

        # --- 處理原句 (與 original 風格比對) ---
        original_text = item.get("原句子", "")
        print(f"\n📝【原句內容】: {original_text}")

        # 1. 拆解原句事實
        original_facts = get_atomic_facts(original_text, item_id, desc="原句子")
        clean_original_facts = original_facts
        # clean_original_facts = []
        # for fact in original_facts:
        #     check_res = check_fact_additional(original_text, fact, item_id, desc="原句自檢")
        #     if not check_res.get("is_extra"):
        #         clean_original_facts.append(fact)
        #     else:
        #         print(f"   ⚠️ 偵測到原句拆解幻覺，已剔除: {fact}")

        print(f"✅ 原句有效原子事實 ({len(clean_original_facts)} 條):")
        for f_fact in clean_original_facts:
            print(f"   • {f_fact}")

        # 💡 核心優化：將原句原子事實，原地塞入 "original" 底下
        if "original" in emotion_data and isinstance(emotion_data["original"], dict):
            emotion_data["original"]["原子事實列表"] = clean_original_facts
            emotion_data["original"]["新增事實數量"] = 0
            emotion_data["original"]["新增事實內容"] = []
            emotion_data["original"]["遺漏事實數量"] = 0
            emotion_data["original"]["遺漏事實內容"] = []
            print("💾 已成功將原句事實寫入 [original] 風格底層。")

        # --- 處理各個情緒改寫句 ---
        for emotion_type, detail in emotion_data.items():
            if not isinstance(detail, dict):
                continue

            # 跳過 original 本身，因為它不需要跟自己交叉比對增減
            if emotion_type == "original":
                continue

            rewritten_text = detail.get("改寫句子", "")
            if not rewritten_text:
                continue

            print(f"\n🎬 ----------------【分析風格: {emotion_type}】----------------")
            print(f"   【改寫內容】: {rewritten_text}")

            # 2. 提取改寫句原子事實並自檢
            rewritten_facts = get_atomic_facts(rewritten_text, item_id, desc=f"風格句-{emotion_type}")
            clean_rewritten_facts = rewritten_facts
            # clean_rewritten_facts = []
            # for fact in rewritten_facts:
            #     check_res = check_fact_additional(rewritten_text, fact, item_id, desc=f"{emotion_type}風格自檢")
            #     if not check_res.get("is_extra"):
            #         clean_rewritten_facts.append(fact)
            #     else:
            #         print(f"      ⚠️ 偵測到改寫句拆解幻覺，已剔除: {fact}")

            print(f"   ✅ 改寫句有效原子事實 ({len(clean_rewritten_facts)} 條):")
            for r_fact in clean_rewritten_facts:
                print(f"      • {r_fact}")

            # 3. 交叉比對：計算【新增資訊】(拿風格句的事實，去核對原句/original)
            extra_facts_list = []
            print("   🔄 正在核查是否有 [新增資訊] (對照 original)...")
            for fact in clean_rewritten_facts:
                check_res = check_fact_additional(original_text, fact, item_id, desc=f"{emotion_type} vs original (查新增)")
                if check_res.get("is_extra"):
                    extra_facts_list.append(fact)
                    print(f"      ➕ 發現新增事實: {fact}")

            # 4. 交叉比對：計算【遺漏資訊】(拿原句/original的事實，去核對風格句)
            omitted_facts_list = []
            print(f"   🔄 正在核查是否有 [遺漏資訊] (對照 {emotion_type})...")
            for fact in clean_original_facts:
                check_res = check_fact_additional(rewritten_text, fact, item_id, desc=f"original vs {emotion_type} (查遺漏)")
                if check_res.get("is_extra"):
                    omitted_facts_list.append(fact)
                    print(f"      ❌ 發現遺漏事實: {fact}")

            # 💡 [原地插入欄位] 直接在同一層級寫入
            detail["原子事實列表"] = clean_rewritten_facts
            detail["新增事實數量"] = len(extra_facts_list)
            detail["新增事實內容"] = extra_facts_list
            detail["遺漏事實數量"] = len(omitted_facts_list)
            detail["遺漏事實內容"] = omitted_facts_list

            print(f"   📊【{emotion_type} 統計】增: {len(extra_facts_list)} 條, 漏: {len(omitted_facts_list)} 條")

        # 4. 每跑完一筆 ID，立刻覆蓋寫入檔案
        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        elapsed_time = time.time() - start_time
        print(f"\n💾 [存檔成功] ID {item_id} 已原地更新至新 JSON。耗時: {elapsed_time:.2f} 秒\n")

    print(f"\n🎉 所有任務處理完成！最終結果已安全儲存在: {output_file_path}")

if __name__ == "__main__":
    INPUT_JSON = "experiment_results_with_similarity.json"
    OUTPUT_JSON = "output_facts.json"

    process_json(INPUT_JSON, OUTPUT_JSON)
