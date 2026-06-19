import os
import json
import pandas as pd
from scipy.stats import spearmanr

# 1. 設定您的 8 個檔案配置
datasets = ["candy", "cofacts"]          # 2 個 Dataset
methods = ["rule_based", "llm"]          # 2 個 Rewrite Methods
judges = ["qwen", "llama"]             # 2 個 Judge Models

# 預期擁有的有效情緒列表（排除 original，因為它沒有與中性相似度）
EXPECTED_EMOTIONS = ["neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

all_rows = []
missing_count = 0

print("="*60)
print("🔍 開始檢查資料完整性（尋找缺失值）...")
print("="*60)

# 2. 遍歷讀取 8 個 JSON 檔案
for d_name in datasets:
    for m_name in methods:
        for j_name in judges:
            # 假設您的檔名規則，例如: candy500/llm_candy_llama.json
            file_name = f"{d_name}500/{m_name}_{d_name}_{j_name}.json"

            if not os.path.exists(file_name):
                print(f"⚠️ 找不到檔案: {file_name}，已跳過。")
                continue

            with open(file_name, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    results_list = data.get("results", [])

                    for item in results_list:
                        item_id = item.get("id")
                        emotion_dict = item.get("情緒結果", {})

                        # 檢查這條 ID 是否缺少了某些預期情緒
                        for emo_name in EXPECTED_EMOTIONS:
                            if emo_name not in emotion_dict:
                                print(f"❌ [完全缺失] 檔案: {file_name} | ID: {item_id} | 遺失整個情緒區塊: {emo_name}")
                                missing_count += 1
                                continue

                            details = emotion_dict[emo_name]
                            neut_sim = details.get("與中性相似度")
                            no_flip = details.get("與中性判斷相同")

                            # 檢查欄位是否為 None
                            if neut_sim is None or no_flip is None:
                                print(f"❌ [欄位為空] 檔案: {file_name} | ID: {item_id} | 情緒: {emo_name} | 相似度: {neut_sim} | 相同: {no_flip}")
                                missing_count += 1
                                continue

                            # 正常資料才寫入
                            all_rows.append({
                                "Dataset": d_name,
                                "Rewrite_Method": m_name,
                                "Judge_Model": j_name,
                                "Id": item_id,
                                "Emotion": emo_name,
                                "NeutSim": float(neut_sim),
                                "NoFlip": 1 if no_flip else 0
                            })
                except Exception as e:
                    print(f"💥 讀取檔案 {file_name} 時發生嚴重錯誤: {e}")

print(f"\n檢查完畢！共發現 {missing_count} 處資料缺失。")
print("="*60 + "\n")

master_df = pd.DataFrame(all_rows)

if master_df.empty:
    print("❌ 找不到任何有效資料，無法進行統計。")
    exit()

def calculate_corr(dataframe):
    if len(dataframe) < 2:
        return None, None
    corr, p_val = spearmanr(dataframe["NeutSim"], dataframe["NoFlip"])
    return corr, p_val


# ════════════════════════════════════════════════════════════
# 🎯 【原統計一】跨 8 個檔、且「混合所有情緒」的最高總體 Overall 相關性
# ════════════════════════════════════════════════════════════
grand_overall_corr, grand_overall_p = calculate_corr(master_df)
print("="*60)
print(" 🌟 跨全檔案、跨所有情緒的最高總體 (Grand Overall Correlation) 🌟")
print("="*60)
print(f"總資料筆數 (N)  : {len(master_df)}")
print(f"Spearman r      : {grand_overall_corr:.4f}")
print(f"p-value         : {grand_overall_p:.4e}")
print("-" * 60)


# ════════════════════════════════════════════════════════════
# 📊 【原統計二】跨 8 個檔，但分開「每種情緒」的各別總體相關性
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("【分析二】每種情緒分開看的總體相關性 (Overall Correlation per Emotion)")
print("="*60)
emotion_results = []

for emotion, group in master_df.groupby("Emotion"):
    corr, p = calculate_corr(group)
    emotion_results.append({
        "Emotion": emotion,
        "Sample_Size (N)": len(group),
        "Correlation (r)": f"{corr:.4f}" if corr is not None else "N/A",
        "p-value": f"{p:.4e}" if p is not None else "N/A"
    })

df_emotion = pd.DataFrame(emotion_results)
print(df_emotion.to_string(index=False))


# ════════════════════════════════════════════════════════════
# 💾 【原統計三】最細緻分類：8個配置 x 每種情緒，並導出 CSV
# ════════════════════════════════════════════════════════════
detailed_results = []
grouped = master_df.groupby(["Dataset", "Rewrite_Method", "Judge_Model", "Emotion"])
for keys, group in grouped:
    d, m, j, emo = keys
    corr, p = calculate_corr(group)
    detailed_results.append({
        "Dataset": d, "Rewrite_Method": m, "Judge_Model": j, "Emotion": emo,
        "Sample_Size": len(group), "Correlation": corr, "p-value": p
    })
df_detailed = pd.DataFrame(detailed_results)
df_detailed.to_csv("emotion_correlation_report.csv", index=False, encoding="utf-8-sig")
print("\n" + "="*60)
print("💾 詳細細分報告（8檔 x 各情緒）已覆蓋導出至: emotion_correlation_report.csv")
print("="*60)


# ════════════════════════════════════════════════════════════
# 🎯 【全新加開】用於論文論證的邏輯斯迴歸分析 (Logistic Regression)
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("🎯 正在執行邏輯斯迴歸分析（已自動過濾 neutral 以確保模型正常收斂）...")
print("="*60)

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    # 💡 核心修正：排除掉 NoFlip 永遠為 1 的 neutral 組，避免數學公式除以零崩潰
    df_for_logit = master_df[master_df["Emotion"] != "neutral"]

    # 建立模型：同時用「情緒種類」與「與中性相似度」來預測「是否翻轉 (NoFlip)」
    # C(Emotion) 代表將情緒視為類別型自變數
    model = smf.logit("NoFlip ~ C(Emotion) + NeutSim", data=df_for_logit).fit()

    print("\n📈 【迴歸模型成績單】:")
    print(model.summary())
    print("="*60)
    print("💡 論文論證指南：")
    print("1. 請檢查 NeutSim 的 P>|z| 是否大於 0.05（若不顯著，代表相似度不是翻轉的主因）。")
    print("2. 請檢查 各個 C(Emotion) 的 P>|z| 是否小於 0.001（若極度顯著，代表情緒才是主導翻轉的關鍵）。")
    print("="*60)

except ImportError:
    print("\n❌ 執行失敗：偵測到未安裝 statsmodels 套件。")
    print("👉 請在您的終端機（Terminal / Command Prompt）執行：pip install statsmodels 之後再重新執行本程式。")
except Exception as e:
    print(f"\n💥 執行迴歸分析時發生未預期的錯誤: {e}")
