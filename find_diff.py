import json
import os

# 1. 設定檔案路徑
json_path = 'candy/rule_based_result_candy_similarity.json'
output_path = 'diff_neutral_results.json'

if not os.path.exists(json_path):
    print(f"❌ 找不到檔案：{json_path}，請確認路徑是否正確。")
    exit()

# 2. 讀取 JSON 資料
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

diff_list = []

print("=== 開始精準比對中性句與原句 ===")

# 3. 走訪所有樣本
for sample in data.get('results', []):
    sample_id = sample.get('id')
    emotions = sample.get('情緒結果', {})

    # 檢查是否有中性句的資料
    if 'neutral' in emotions:
        neutral_details = emotions['neutral']
        similarity = neutral_details.get('與原句相似度', None)

        if similarity is not None:
            # 核心邏輯：相似度小於 1.0 代表文字不完全相同
            if float(similarity) < 1.0:

                # 🎯 這裡已完美精準對接你的 JSON 欄位名稱
                original_text = sample.get('原句子', '【未定義原句子欄位】')
                neutral_text = neutral_details.get('改寫句子', '【未定義改寫句子欄位】')

                # 紀錄不一樣的資料
                diff_list.append({
                    'id': sample_id,
                    'similarity': float(similarity),
                    'original_text': original_text,
                    'neutral_text': neutral_text
                })

# 4. 輸出文字報告
print("\n" + "="*50)
print(f"📊 統計結果：發現共有 {len(diff_list)} 筆資料的中性句與原句不同。")
print("="*50 + "\n")

for idx, item in enumerate(diff_list, 1):
    print(f"[{idx}] 樣本 ID: {item['id']} (與原句相似度: {item['similarity']:.4f})")
    print(f"    🔸 原句: {item['original_text']}")
    print(f"    🔹 中性: {item['neutral_text']}")
    print("-" * 60)

# 5. 儲存成新的 JSON 檔案
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(diff_list, f, ensure_ascii=False, indent=4)

print(f"\n🎉 詳細相異資料已成功儲存至: {output_path}")
