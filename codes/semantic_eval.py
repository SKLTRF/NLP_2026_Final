import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# 設定模型與檔案路徑
MODEL_NAME = "shibing624/text2vec-base-chinese"

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# 定義要比較的情緒類別
emotions = ["neutral", "urgent", "fear", "skeptical", "happy", "line_style"]


def main(INPUT_JSON_FILE, OUTPUT_JSON_FILE):
    # 讀取 JSON 檔案
    print(f"Reading {INPUT_JSON_FILE}...")
    with open(INPUT_JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 用來計算各個情緒平均相似度的計數器（拆成兩種指標）
    emotion_sim_source_totals = {emo: 0.0 for emo in emotions}
    emotion_sim_neutral_totals = {emo: 0.0 for emo in emotions}
    # 紀錄成功計算中性相似度的樣本數（防呆，避免部分資料缺少中性句導致除以零）
    neutral_counts = {emo: 0 for emo in emotions}

    total_samples = 0

    print("Calculating dual semantic similarities...")
    # 遍歷 JSON 中的每一個結果
    for item in tqdm(data["results"]):
        source_text = str(item["原句子"])  # 基準點 1：原始句子
        source_emb = model.encode(source_text)

        # 取得該情緒分支的 dictionary
        emotion_results = item.get("情緒結果", {})

        # 【核心修改】: 先行提取並計算「中性句」的 Embedding 作為基準點 2
        neutral_emb = None
        if "neutral" in emotion_results and "改寫句子" in emotion_results["neutral"]:
            neutral_text = str(emotion_results["neutral"]["改寫句子"])
            if neutral_text:
                neutral_emb = model.encode(neutral_text)

        # 開始遍歷各個情緒分支
        for emo in emotions:
            if emo in emotion_results and "改寫句子" in emotion_results[emo]:
                generated_text = str(emotion_results[emo]["改寫句子"])

                if generated_text:
                    # 將改寫後的句子轉換為向量
                    gen_emb = model.encode(generated_text)

                    # ---- 指標 1：計算與「原句」的餘弦相似度 ----
                    sim_source = cosine_similarity([source_emb], [gen_emb])[0][0]
                    emotion_results[emo]["與原句相似度"] = round(float(sim_source), 4)
                    emotion_sim_source_totals[emo] += sim_source

                    # ---- 指標 2：計算與「中性句」的餘弦相似度 ----
                    if neutral_emb is not None:
                        sim_neutral = cosine_similarity([neutral_emb], [gen_emb])[0][0]
                        emotion_results[emo]["與中性相似度"] = round(float(sim_neutral), 4)
                        emotion_sim_neutral_totals[emo] += sim_neutral
                        neutral_counts[emo] += 1
                    else:
                        # 如果該樣本不幸缺少中性句，則填入 None
                        emotion_results[emo]["與中性相似度"] = None
                else:
                    emotion_results[emo]["與原句相似度"] = None
                    emotion_results[emo]["與中性相似度"] = None
            else:
                if emo in emotion_results:
                    emotion_results[emo]["與原句相似度"] = None
                    emotion_results[emo]["與中性相似度"] = None

        total_samples += 1

    # 輸出更新後的 JSON 檔案
    with open(OUTPUT_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # 螢幕列印雙指標平均結果
    print("\n" + "="*65)
    print(f"{'Emotion':12} | {'Avg Sim (vs Original)':22} | {'Avg Sim (vs Neutral)':21}")
    print("="*65)
    if total_samples > 0:
        for emo in emotions:
            avg_source = emotion_sim_source_totals[emo] / total_samples

            # 算中性句平均時，除以實際有算到中性句的數量
            if neutral_counts[emo] > 0:
                avg_neutral = emotion_sim_neutral_totals[emo] / neutral_counts[emo]
                avg_neutral_str = f"{avg_neutral:.4f}"
            else:
                avg_neutral_str = "N/A"

            print(f"{emo:12} | {avg_source:22.4f} | {avg_neutral_str:21}")
    print("="*65)

    print(f"Saved completed results to {OUTPUT_JSON_FILE}")

if __name__ == "__main__":
    main("rule_based_candy_llama.json", "rule_based_candy_llama.json")
    main("rule_based_candy_qwen.json", "rule_based_candy_qwen.json")
    main("llm_candy_llama.json", "llm_candy_llama.json")
    main("llm_candy_qwen.json", "llm_candy_qwen.json")
    main("rule_based_cofacts_llama.json", "rule_based_cofacts_llama.json")
    main("rule_based_cofacts_qwen.json", "rule_based_cofacts_qwen.json")
    main("llm_cofacts_llama.json", "llm_cofacts_llama.json")
    main("llm_cofacts_qwen.json", "llm_cofacts_qwen.json")
