import json

# ==========================================
# 設定檔（請根據你的真實檔名修改）
# ==========================================
SOURCE_FILE = "candy500/llama3.3-70b-instruct_rewrite_result_with_similarity.json"  # 含有「相似度」的來源檔案
TARGET_FILE = "candy500/llama3.3-70b-instruct_judge_result.json"      # 含有「LLM判斷」的目標檔案
OUTPUT_FILE = "candy500/llama3.3-70b-instruct_judge_result_with_similarity.json"          # 合併後的輸出檔案


def merge_similarity_fields():
    # 1. 讀取來源檔案
    print(f"🔄 正在讀取來源檔案: {SOURCE_FILE} ...")
    try:
        with open(SOURCE_FILE, "r", encoding="utf-8") as f:
            source_data = json.load(f)
    except FileNotFoundError:
        print(f"❌ 錯誤：找不到來源檔案 {SOURCE_FILE}")
        return

    # 2. 讀取目標檔案
    print(f"🔄 正在讀取目標檔案: {TARGET_FILE} ...")
    try:
        with open(TARGET_FILE, "r", encoding="utf-8") as f:
            target_data = json.load(f)
    except FileNotFoundError:
        print(f"❌ 錯誤：找不到目標檔案 {TARGET_FILE}")
        return

    # 3. 建立來源資料的快速查找矩陣 { "candy_0": 情緒結果_dict }
    print("⚡ 正在建立 ID 對照索引...")
    source_index = {}
    for item in source_data.get("results", []):
        item_id = item.get("id")
        if item_id:
            source_index[item_id] = item.get("情緒結果", {})

    # 4. 開始比對並複製欄位
    print("🚀 開始精準複製「與原句相似度」與「與中性相似度」...")
    match_count = 0

    for target_item in target_data.get("results", []):
        target_id = target_item.get("id")

        # 如果在來源檔中找到了相同的 ID
        if target_id in source_index:
            target_emotion = target_item.get("情緒結果", {})
            source_emotion = source_index[target_id]

            # 遍歷所有的風格 (original, neutral, urgent, fear 等)
            for style, source_style_data in source_emotion.items():
                if style in target_emotion:
                    # 複製「與原句相似度」
                    if "與原句相似度" in source_style_data:
                        target_emotion[style]["與原句相似度"] = source_style_data["與原句相似度"]

                    # 複製「與中性相似度」
                    if "與中性相似度" in source_style_data:
                        target_emotion[style]["與中性相似度"] = source_style_data["與中性相似度"]

            match_count += 1

    # 5. 儲存全新合併後的檔案
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(target_data, f, ensure_ascii=False, indent=2)

    print("\n" + "="*50)
    print(f"🎉 欄位複製完成！")
    print(f"📊 成功比對並更新樣本數: {match_count} / {len(target_data.get('results', []))} 筆")
    print(f"💾 完整結果已儲存至: {OUTPUT_FILE}")
    print("="*50)


if __name__ == "__main__":
    merge_similarity_fields()
