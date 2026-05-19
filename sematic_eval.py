import csv
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# 設定模型與檔案路徑
MODEL_NAME = "shibing624/text2vec-base-chinese"
INPUT_JSON_FILE = "experiment_results_nested.json"
OUTPUT_CSV_FILE = "semantic_eval_results.csv"

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# 讀取 JSON 檔案
print(f"Reading {INPUT_JSON_FILE}...")
with open(INPUT_JSON_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# 用來儲存最終要寫入 CSV 的資料列表
output_rows = []

# 定義要比較的情緒類別
emotions = ["original", "neutral", "urgent", "fear", "happy", "line_style"]

# 用來計算各個情緒平均相似度的計數器
emotion_sim_totals = {emo: 0.0 for emo in emotions}
total_samples = 0

print("Calculating semantic similarities...")
# 遍歷 JSON 中的每一個結果
for item in tqdm(data["results"]):
    id_ = item["id"]
    source_text = str(item["原句子"])  # 基準點：最原始的句子

    # 先將「原句子」轉換為向量
    source_emb = model.encode(source_text)

    # 建立這一列的基礎資料
    row_data = {
        "id": id_,
        "original_text": source_text
    }

    # 依序計算各個情緒改寫句子的相似度
    emotion_results = item.get("情緒結果", {})
    for emo in emotions:
        # 取得該情緒分支下的改寫句子
        generated_text = str(emotion_results.get(emo, {}).get("改寫句子", ""))

        if generated_text:
            # 將改寫後的句子轉換為向量
            gen_emb = model.encode(generated_text)
            # 計算餘弦相似度 (數學公式正確，請安心使用)
            sim = cosine_similarity([source_emb], [gen_emb])[0][0]

            # 儲存結果（四捨五入到小數點後 4 位，方便閱讀）
            row_data[f"{emo}_text"] = generated_text
            row_data[f"{emo}_similarity"] = round(float(sim), 4)

            # 累加分數以便後續計算平均值
            emotion_sim_totals[emo] += sim
        else:
            row_data[f"{emo}_text"] = ""
            row_data[f"{emo}_similarity"] = None

    output_rows.append(row_data)
    total_samples += 1

# 輸出 CSV 檔案
fieldnames = ["id", "original_text"]
for emo in emotions:
    fieldnames.extend([f"{emo}_text", f"{emo}_similarity"])

with open(OUTPUT_CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(output_rows)

# 螢幕列印平均結果
print("\n" + "="*30)
print("Average Semantic Similarity Results:")
print("="*30)
if total_samples > 0:
    for emo in emotions:
        avg_sim = emotion_sim_totals[emo] / total_samples
        print(f"均方根/平均 [{emo}]: {avg_sim:.4f}")
print("="*30)

print(f"Saved completed results to {OUTPUT_CSV_FILE}")
