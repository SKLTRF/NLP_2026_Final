import os
import json
import pandas as pd
from scipy.stats import pearsonr  # 修正點 1：點二列相關等同於 Pearson 相關

# 1. 設定您的 8 個檔案配置
datasets = ["candy", "cofacts"]          # 2 個 Dataset
methods = ["rule_based", "llm"]          # 2 個 Rewrite Methods
judges = ["qwen", "llama"]               # 2 個 Judge Models

# 預期擁有的有效情緒列表
EXPECTED_EMOTIONS = ["neutral", "urgent", "fear", "skeptical", "happy", "line_style"]

# 學術名稱對照表（確保輸出與您的 LaTeX 表格完全一致）
NAME_MAPPING = {
    "candy": "Candy", "cofacts": "Cofacts",
    "rule_based": "Rule-based", "llm": "LLM-based",
    "qwen": "Qwen2.5-7B-Instruct", "llama": "Llama-3.3-70B-Instruct"
}

all_rows = []
missing_count = 0

print("="*70)
print("🔍 開始讀取資料並進行數據清洗（自動剔除格式錯誤之 8 筆異常值）...")
print("="*70)

for d_name in datasets:
    for m_name in methods:
        for j_name in judges:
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

                        for emo_name in EXPECTED_EMOTIONS:
                            if emo_name not in emotion_dict:
                                missing_count += 1
                                continue

                            details = emotion_dict[emo_name]

                            # 支援多種可能欄位名稱（包含您診斷出的真實欄位）
                            neut_sim = details.get("與中性相似度") or details.get("similarity") or details.get("相似度")
                            no_flip = details.get("與中性判斷相同")

                            # 基準點處理：若是 neutral 本身，相似度固定為 1.0，且絕對不會翻轉 (NoFlip=True)
                            if emo_name == "neutral":
                                neut_sim = 1.0
                                no_flip = True

                            # ❌ 觸發數據清洗：若 LLM 輸出 unknown 導致欄位為 None，則不計入
                            if neut_sim is None or no_flip is None:
                                missing_count += 1
                                continue

                            all_rows.append({
                                "Dataset": NAME_MAPPING[d_name],
                                "Rewrite_Method": NAME_MAPPING[m_name],
                                "Judge_Model": NAME_MAPPING[j_name],
                                "Id": item_id,
                                "Emotion": emo_name,
                                "NeutSim": float(neut_sim),
                                "NoFlip": 1 if no_flip is True else 0
                            })
                except Exception as e:
                    print(f"💥 讀取檔案 {file_name} 時發生嚴重錯誤: {e}")

print(f"\n清洗完畢！成功導入 {len(all_rows)} 筆有效情緒樣本（共剔除 {missing_count} 筆極端異常值）。")
print("="*70 + "\n")

master_df = pd.DataFrame(all_rows)

if master_df.empty:
    print("❌ 找不到任何有效資料，無法進行統計。")
    exit()

def calculate_point_biserial(dataframe):
    """計算點二列相關係數（即 Pearson 相關係數）"""
    if len(dataframe) < 2 or dataframe["NeutSim"].nunique() <= 1 or dataframe["NoFlip"].nunique() <= 1:
        return None, None
    corr, p_val = pearsonr(dataframe["NeutSim"], dataframe["NoFlip"])
    return corr, p_val

def format_p_value(p):
    if p is None: return "N/A"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ════════════════════════════════════════════════════════════
# 📊 【Table 6】Overall and Style-Specific Correlation
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print("📊 【Table 6】Overall and Style-Specific Point-Biserial Correlation")
print("═"*70)

table6_rows = []
# 1. 計算 Overall (包含所有情緒)
ov_corr, ov_p = calculate_point_biserial(master_df)
table6_rows.append({"Style": "overall", "Correlation": f"{ov_corr:.3f}", "p-value": format_p_value(ov_p)})

# 2. 分別計算 5 種非中性情緒
target_styles = ["urgent", "fear", "happy", "skeptical", "line_style"]
for style in target_styles:
    sub_df = master_df[master_df["Emotion"] == style]
    corr, p = calculate_point_biserial(sub_df)
    table6_rows.append({
        "Style": style,
        "Correlation": f"{corr:.3f}" if corr is not None else "N/A",
        "p-value": format_p_value(p)
    })

print(pd.DataFrame(table6_rows).to_string(index=False))


# ════════════════════════════════════════════════════════════
# 📊 【Table 7】Granular Correlation Across Experimental Configurations
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print("📊 【Table 7】Granular Point-Biserial Correlation Analysis Across Configurations")
print("═"*70)

table7_rows = []
# 修正點 2：依據 8 種配置進行 Groupby，不拆分情緒
grouped = master_df.groupby(["Dataset", "Rewrite_Method", "Judge_Model"])

# 確保輸出順序漂亮（Candy 在前，Cofacts 在後）
for d in ["Candy", "Cofacts"]:
    for m in ["LLM-based", "Rule-based"]:
        for j in ["Llama-3.3-70B-Instruct", "Qwen2.5-7B-Instruct"]:
            # 抽出對應子集
            sub_df = master_df[
                (master_df["Dataset"] == d) &
                (master_df["Rewrite_Method"] == m) &
                (master_df["Judge_Model"] == j)
            ]
            if sub_df.empty: continue

            corr, p = calculate_point_biserial(sub_df)
            table7_rows.append({
                "Dataset": d,
                "Rewrite Method": m,
                "Judge Model": j,
                "Correlation": f"{corr:.3f}" if corr is not None else "N/A",
                "p-value": format_p_value(p)
            })

print(pd.DataFrame(table7_rows).to_string(index=False))


# ════════════════════════════════════════════════════════════
# 📊 【Table 8】Logistic Regression Results on Consistency (NoFlip)
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print("📊 【Table 8】Logistic Regression Results (Base: Fear)")
print("═"*70)

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    # 排除掉不參與翻轉計算的 neutral 組
    df_for_logit = master_df[master_df["Emotion"] != "neutral"]

    # 修正點 3：使用 Treatment('fear') 強制指定 fear 為虛擬變數的對比基準點 (Base Group)
    formula = "NoFlip ~ C(Emotion, Treatment('fear')) + NeutSim"
    model = smf.logit(formula, data=df_for_logit).fit()

    print("\n📈 邏輯迴歸統計摘要（請直接對照您的 Table 8 填入論文）:")
    print(model.summary())

except ImportError:
    print("\n❌ 執行失敗：請先安裝 statsmodels 套件 (pip install statsmodels)。")
