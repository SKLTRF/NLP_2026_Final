import json
import os
import time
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

def call_api(prompt: str) -> dict | None:
    """呼叫 NVIDIA 託管的模型，具備 JSON 強制輸出與 429 自動重試機制"""
    # 💡 基礎基礎防禦延遲（可以降回 1 秒，因為後面有強大的重試機制頂著）
    time.sleep(1)

    max_retries = 10       # 最大重試次數
    base_delay = 4        # 遇到 429 時的起始等待秒數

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

            # 提取思維鏈
            reasoning = getattr(completion.choices[0].message, "reasoning", None) or getattr(completion.choices[0].message, "reasoning_content", None)
            if reasoning:
                print(f"💡 思維鏈: {reasoning}")

            content = completion.choices[0].message.content
            return json.loads(content)

        except Exception as e:
            error_msg = str(e)
            # 偵測是否為 429 頻率限制錯誤
            if "429" in error_msg or "Too Many Requests" in error_msg:
                # 計算退避時間：第 0 次重試等 4s, 第 1 次等 8s, 第 2 次等 16s...
                delay = base_delay * (2 ** attempt)
                print("⚠️ 觸發 NVIDIA NIM 頻率限制 (429)。")
                print(f"   [重試提示] 正在進行第 {attempt + 1}/{max_retries} 次重試，將等待 {delay} 秒後再次挑戰...")
                time.sleep(delay)
                continue # 跳到下一次迴圈重新呼叫 API
            else:
                # 如果是其他類型的錯誤（例如 401 密鑰錯、JSON 解析失敗等），就直接報錯，不浪費時間重試
                print(f"❌ NVIDIA API 發生非 429 錯誤或解析失敗: {e}")
                return None

    print(f"❌ 已達到最大重試次數 ({max_retries})，依然無法解決 429 限制。")
    return None

def resolve_pronouns(text: str) -> str:
    """
    在拆解 facts 之前，先將文本中的代名詞全部還原
    """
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
  "result": ""
}}"""

    result = call_api(prompt)
    if result and "result" in result:
        return result["result"]
    return ""

def get_atomic_facts(text: str) -> list:
    """步驟一：將長句子拆解成原子事實 (精確指定 JSON 格式)"""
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
(注意：不可以寫成 "德國政府給了敘利亞公民身份"，必須把「他」明確還原成「該敘利亞青年」)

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
(注意：不可以寫成 "它可以唬弄大腦"，必須把「它」明確還原成 "The Right Cup")

【正式任務】
文本：「{text}」

【請嚴格依據以下 JSON 格式輸出，不要包含任何額外的解釋文字】
{{
  "facts": [
    "事實陳述一",
    "事實陳述二"
  ]
}}"""

    result = call_api(prompt)
    # 確保拿出來的一定是 list
    if result and "facts" in result:
        return result["facts"]
    return []

def check_fact_additional(text: str, fact_to_check: str) -> dict:
    """核對單一事實是否為憑空產生 (精確指定 JSON 格式)"""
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

    result = call_api(prompt)
    if result:
        return result
    return {"is_extra": False, "reason": "模型核對失敗"}

def process_json(input_file_path: str, output_file_path: str):
    """
    讀取資料後，直接在原 JSON 結構上「原地插入」詳細的事實列表與數量統計，
    並即時覆蓋寫入輸出檔案，支援中斷點續傳。
    """
    # 1. 決定資料來源：如果已經有跑過一半的輸出檔，就從輸出檔繼續跑；否則讀取輸入檔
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

    # 2. 判斷哪些 ID 已經被我們「插入過事實統計」了
    processed_ids = set()
    for item in tasks:
        item_id = item.get("id")
        emotion_data = item.get("情緒結果", {})
        for detail in emotion_data.values():
            if isinstance(detail, dict) and "新增事實數量" in detail:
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

        # --- [過程印出] 處理原句 ---
        original_text = item.get("原句子", "")
        print(f"\n📝【原句內容】: {original_text}")
        print("🔍 正在提取原句原子事實...")

        original_facts = get_atomic_facts(original_text)
        clean_original_facts = []
        for fact in original_facts:
            if not check_fact_additional(original_text, fact).get("is_extra"):
                clean_original_facts.append(fact)
            else:
                print(f"   ⚠️ 偵測到原句拆解幻覺，已剔除: {fact}")

        print(f"✅ 原句有效原子事實 ({len(clean_original_facts)} 條):")
        for f_fact in clean_original_facts:
            print(f"   • {f_fact}")

        # --- 處理各個情緒改寫句 ---
        emotion_data = item.get("情緒結果", {})

        for emotion_type, detail in emotion_data.items():
            if not isinstance(detail, dict):
                continue

            if emotion_type == "original":
                continue

            rewritten_text = detail.get("改寫句子", "")
            if not rewritten_text:
                continue

            print(f"\n🎬 ----------------【分析風格: {emotion_type}】----------------")
            print(f"   【改寫內容】: {rewritten_text}")
            print("   🔍 正在提取改寫句原子事實...")

            # 提取改寫句原子事實並自檢
            rewritten_facts = get_atomic_facts(rewritten_text)
            clean_rewritten_facts = []
            for fact in rewritten_facts:
                if not check_fact_additional(rewritten_text, fact).get("is_extra"):
                    clean_rewritten_facts.append(fact)
                else:
                    print(f"      ⚠️ 偵測到改寫句拆解幻覺，已剔除: {fact}")

            print(f"   ✅ 改寫句有效原子事實 ({len(clean_rewritten_facts)} 條):")
            for r_fact in clean_rewritten_facts:
                print(f"      • {r_fact}")

            # 交叉比對：計算【新增資訊】
            extra_facts_list = []
            print("   🔄 正在核查是否有 [新增資訊] (對照原句)...")
            for fact in clean_rewritten_facts:
                check_res = check_fact_additional(original_text, fact)
                if check_res.get("is_extra"):
                    extra_facts_list.append(fact)
                    print(f"      ➕ 發現新增事實: {fact}")

            # 交叉比對：計算【遺漏資訊】
            omitted_facts_list = []
            print("   🔄 正在核查是否有 [遺漏資訊] (對照改寫句)...")
            for fact in clean_original_facts:
                check_res = check_fact_additional(rewritten_text, fact)
                if check_res.get("is_extra"):
                    omitted_facts_list.append(fact)
                    print(f"      ❌ 發現遺漏事實: {fact}")

            # 💡 [原地插入欄位] 直接在同一層級寫入所有過程與結果
            detail["原子事實列表"] = clean_rewritten_facts
            detail["新增事實數量"] = len(extra_facts_list)
            detail["新增事實內容"] = extra_facts_list
            detail["遺漏事實數量"] = len(omitted_facts_list)
            detail["遺漏事實內容"] = omitted_facts_list

            print(f"   📊【{emotion_type} 統計】增: {len(extra_facts_list)} 條, 漏: {len(omitted_facts_list)} 條")

        # 4. 每跑完一筆 ID，立刻把「整份被原地修改後的資料」覆蓋寫入檔案
        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        elapsed_time = time.time() - start_time
        print(f"\n💾 [存檔成功] ID {item_id} 已原地更新至新 JSON。耗時: {elapsed_time:.2f} 秒\n")

    print(f"\n🎉 所有任務處理完成！最終結果已安全儲存在: {output_file_path}")

def test():
    original_text = "今天下午可能會下雨"
    rewritten_text = "太氣人了！今天下午還可能下雨，明明之前天氣預報就說不會下雨，結果偏要跟我作對！"

    # print("=== 對原句進行代名詞預處理 ===")
    # tmp_original_text = resolve_pronouns(original_text)
    # print("預處理後的原句文本：\n", tmp_original_text)
    # if len(tmp_original_text) > 0:
    #     original_text = tmp_original_text

    # print("=== 對改寫句進行代名詞預處理 ===")
    # tmp_rewritten_text = resolve_pronouns(rewritten_text)
    # print("預處理後的改寫句文本：\n", tmp_rewritten_text)
    # if len(tmp_rewritten_text) > 0:
    #     rewritten_text = tmp_rewritten_text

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
        check_res_ommited = check_fact_additional(rewritten_text, fact)
        if check_res_ommited.get("is_extra"):
            ommited_infos.append({"fact": fact, "reason": check_res_ommited.get("reason")})

    print("\n【最終檢測報告】\n")
    print("\n=== 改寫句中憑空多出的客觀事實 ===")
    print(json.dumps(extra_infos, ensure_ascii=False, indent=2))
    print("\n=== 改寫句中遺漏掉的客觀事實 ===")
    print(json.dumps(ommited_infos, ensure_ascii=False, indent=2))

# ==================== 實際運行測試 ====================
if __name__ == "__main__":
    # 請確保你的原始檔案放在同一個目錄下，或者填寫正確路徑
    INPUT_JSON = "experiment_results_with_similarity.json"   # 你提供的那份帶有各種情緒改寫的原始 JSON
    OUTPUT_JSON = "output_facts.json" # 計算完增減數量後，要輸出的新 JSON

    # 執行主程式
    process_json(INPUT_JSON, OUTPUT_JSON)
