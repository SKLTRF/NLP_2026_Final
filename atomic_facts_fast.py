import json
import os
import time
import random
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
if not NVIDIA_API_KEY:
    raise ValueError("❌ 找不到 NVIDIA_API_KEY，請確認 .env 檔案配置正確。")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

MODEL_NAME = "meta/llama-3.3-70b-instruct"

def call_api(prompt: str, purpose: str) -> dict | None:
    """單次高效呼叫，具備明確目的列印與隨機指數退避的 429 頑強重試機制"""
    print(f"📡 [API 請求目的]: 正在執行 -> {purpose}")
    time.sleep(1.5)

    max_retries = 20
    base_delay = 2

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
            content = completion.choices[0].message.content
            return json.loads(content)
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Too Many Requests" in error_msg:
                delay = (base_delay * (2 ** attempt)) + random.uniform(1, 2)
                print(f"⚠️ NVIDIA 雲端塞車 (429)，等待 {delay:.2f} 秒後重試...")
                time.sleep(delay)
                continue
            else:
                print(f"❌ API 發生非 429 錯誤: {e}")
                return None
    return None

def process_json_fast(input_file_path: str, output_file_path: str):
    """
    一箭雙雕Few-Shot增強版：利用包含『新增』與『遺漏時間項（下午）』的完整範例，引導大模型進行嚴格比對。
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

    # 判斷是否已經處理過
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

    for index, item in enumerate(tasks, start=1):
        item_id = item.get("id", f"unknown-{index}")
        if item_id in processed_ids:
            continue

        print("\n" + "="*70)
        print(f"🚀 [{index}/{len(tasks)}] 正在處理 ID: {item_id} (Few-Shot 完美防禦模式)")
        print("="*70)
        start_time = time.time()

        original_text = item.get("原句子", "")
        emotion_data = item.get("情緒結果", {})

        # 構建給大模型的「多風格包」
        styles_to_analyze = {}
        for emotion_type, detail in emotion_data.items():
            if emotion_type == "original" or not isinstance(detail, dict):
                continue
            rewritten_text = detail.get("改寫句子", "")
            if rewritten_text:
                styles_to_analyze[emotion_type] = rewritten_text

        # 💡 完美增強版 Prompt ( Few-Shot 內含精確的「遺漏下午」示範 )
        prompt = f"""你是一位擁有極精密邏輯、嚴謹無比的語言學家暨事實核查專家。
你的任務是將一組「原句子」與多個「情緒改寫句子」進行原子事實（Atomic Facts）的提取，並精確比對它們之間的資訊增減。

請嚴格遵循以下最高指導原則：
1. 【原子事實定義】：每一條事實必須是不可再分割的客觀陳述。必須是完整的句子（包含明確的主詞、動詞、受詞）。
2. 【徹底剔除情緒】：必須完全忽略任何主觀語氣、情緒渲染、感嘆詞或抱怨。例如「太可惡了」、「天啊」、「太棒了」等絕對不能變成事實。只保留物理狀態、客觀動作、因果關係、明確時間/空間或屬性。
3. 【還原代名詞與主詞】：如果句子省略了主詞，或使用了「它、他、這、該產品」，必須根據上下文「還原補齊」為具體名詞。絕不允許含糊不清的短句。
4. 【精準交叉比對（看核心語意，查微小細節）】：
   - 【新增事實】：改寫句中有提及，但原句子中「完全沒有提及、也無法合理推導出」的客觀新資訊。
   - 【遺漏事實】：原句子中有提及的關鍵事實、時間、地點或狀態，但在改寫句中「完全被漏掉、沒有以任何形式交代」的客觀資訊。

---

【🌟 核心範例展示 (FEW-SHOT)】

原句子：「今天下午可能會下雨。」
各個改寫風格的句子：
{{
  "sadness": "好煩喔...今天下午竟然可能下雨，明明週末要出遊，結果老天爺偏要跟我作對！",
  "joy": "哇太棒了！今天可能會下雨耶，這樣就不用排隊澆花囉！"
}}

精準提取與交叉對齊之 JSON 輸出：
{{
  "original_facts": [
    "今天下午可能會下雨。"
  ],
  "styles_analysis": {{
    "sadness": {{
      "原子事實列表": [
        "今天下午可能會下雨。",
        "說話者計畫在週末出遊。"
      ],
      "新增事實內容": [
        "說話者計畫在週末出遊。"
      ],
      "遺漏事實內容": []
    }},
    "joy": {{
      "原子事實列表": [
        "今天可能會下雨。",
        "說話者今天不需要排隊澆花。"
      ],
      "新增事實內容": [
        "說話者今天不需要排隊澆花。"
      ],
      "遺漏事實內容": [
        "下雨發生的具體時間是在「下午」。"
      ]
    }}
  }}
}}
(範例解析說明：
1. sadness 風格保留了時間「下午」，但憑空多出了客觀事實「週末出遊」，因此判定為新增事實。
2. joy 風格雖然提到了下雨，但它把原句中關鍵的限定時間「下午」給弄丟了，僅模糊地說「今天可能會下雨」，這造成了資訊的精確度受損，因此在遺漏事實中精準揪出遺漏了時間「下午」。)

---

【正式執行任務】
請對以下真實數據進行同樣嚴謹的分析：

原句子：「{original_text}」

各個改寫風格的句子：
{json.dumps(styles_to_analyze, ensure_ascii=False, indent=2)}

請完全依照以下指定的 JSON 格式輸出，不要包含任何解釋文字或 Markdown 標籤，確保可以被 json.loads 解析：
{{
  "original_facts": [
    "原句原子事實1",
    "原句原子事實2"
  ],
  "styles_analysis": {{
    "填入風格名稱(例如 fear)": {{
      "原子事實列表": ["該風格的客觀原子事實1", "該風格的客觀原子事實2"],
      "新增事實內容": ["多出的客觀新事實1"],
      "遺漏事實內容": ["漏掉的原句客觀事實或關鍵細節1"]
    }}
  }}
}}"""

        # 僅需呼叫 1 次 API
        analysis_result = call_api(prompt, purpose=f"[{item_id}] Few-Shot 嚴格事實交叉審查")

        if not analysis_result:
            print(f"❌ ID {item_id} 處理失敗，跳過本筆。")
            continue

        # 解析並原地塞回原本的 JSON 結構
        clean_original_facts = analysis_result.get("original_facts", [])
        styles_analysis = analysis_result.get("styles_analysis", {})

        # 1. 寫入 original 底下
        if "original" in emotion_data and isinstance(emotion_data["original"], dict):
            emotion_data["original"]["原子事實列表"] = clean_original_facts
            emotion_data["original"]["新增事實數量"] = 0
            emotion_data["original"]["新增事實內容"] = []
            emotion_data["original"]["遺漏事實數量"] = 0
            emotion_data["original"]["遺漏事實內容"] = []

        # 2. 寫入其他風格底下
        for emotion_type, detail in emotion_data.items():
            if emotion_type == "original" or not isinstance(detail, dict):
                continue

            style_res = styles_analysis.get(emotion_type, {})

            detail["原子事實列表"] = style_res.get("原子事實列表", [])
            detail["新增事實內容"] = style_res.get("新增事實內容", [])
            detail["新增事實數量"] = len(detail["新增事實內容"])
            detail["遺漏事實內容"] = style_res.get("遺漏事實內容", [])
            detail["遺漏事實數量"] = len(detail["遺漏事實內容"])

        # 覆蓋存檔
        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        elapsed_time = time.time() - start_time
        print(f"💾 [存檔成功] ID {item_id} 嚴格比對完畢！耗時: {elapsed_time:.2f} 秒\n")

    print(f"\n🎉 所有任務處理完成！最終結果已安全儲存在: {output_file_path}")

if __name__ == "__main__":
    INPUT_JSON = "experiment_results_with_similarity.json"
    OUTPUT_JSON = "output_facts.json"

    process_json_fast(INPUT_JSON, OUTPUT_JSON)
