import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# 設定模型與檔案路徑
MODEL_NAME = "shibing624/text2vec-base-chinese"
INPUT_JSON_FILE = "experiment_results_nested.json"
OUTPUT_JSON_FILE = "experiment_results_with_similarity.json"  # 建議另存新檔，免得洗掉原始資料

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# 讀取 JSON 檔案
print(f"Reading {INPUT_JSON_FILE}...")
with open(INPUT_JSON_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# 定義要比較的情緒類別
emotions = ["neutral", "urgent", "fear", "happy", "line_style"]

# 用來計算各個情緒平均相似度的計數器
emotion_sim_totals = {emo: 0.0 for emo in emotions}
total_samples = 0

print("Calculating semantic similarities...")
# 遍歷 JSON 中的每一個結果並直接修改內部結構
for item in tqdm(data["results"]):
    source_text = str(item["原句子"])  # 基準點：最原始的句子

    # 先將「原句子」轉換為向量
    source_emb = model.encode(source_text)

    # 取得該情緒分支的 dictionary
    emotion_results = item.get("情緒結果", {})

    for emo in emotions:
        # 確保該情緒分支存在，且裡面有「改寫句子」
        if emo in emotion_results and "改寫句子" in emotion_results[emo]:
            generated_text = str(emotion_results[emo]["改寫句子"])

            if generated_text:
                # 將改寫後的句子轉換為向量
                gen_emb = model.encode(generated_text)
                # 計算餘弦相似度
                sim = cosine_similarity([source_emb], [gen_emb])[0][0]
                sim_score = round(float(sim), 4)

                # 直接在原本的 JSON 結構中，該情緒的字典裡加上「語意相似度」欄位
                emotion_results[emo]["語意相似度"] = sim_score

                # 累加分數以便後續計算平均值
                emotion_sim_totals[emo] += sim
            else:
                emotion_results[emo]["語意相似度"] = None
        else:
            # 如果該情緒根本沒有生成資料，也可以給予 None 或跳過
            if emo in emotion_results:
                emotion_results[emo]["語意相似度"] = None

    total_samples += 1

# 輸出更新後的 JSON 檔案
with open(OUTPUT_JSON_FILE, "w", encoding="utf-8") as f:
    # ensure_ascii=False 可以讓中文正常顯示不變成 \uXXXX，indent=2 保持美觀縮排
    json.dump(data, f, ensure_ascii=False, indent=2)

# 螢幕列印平均結果
print("\n" + "="*30)
print("Average Semantic Similarity Results:")
print("="*30)
if total_samples > 0:
    for emo in emotions:
        avg_sim = emotion_sim_totals[emo] / total_samples
        print(f"平均相似度 [{emo}]: {avg_sim:.4f}")
print("="*30)

print(f"Saved completed results to {OUTPUT_JSON_FILE}")
