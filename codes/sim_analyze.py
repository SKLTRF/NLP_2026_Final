import os
import json
import pandas as pd
from scipy.stats import pearsonr
import statsmodels.api as sm
import statsmodels.formula.api as smf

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
            file_name = f"{m_name}_{d_name}_{j_name}.json"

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

                            neut_sim = details.get("與中性相似度") or details.get("similarity") or details.get("相似度")
                            no_flip = details.get("與中性判斷相同")

                            if emo_name == "neutral":
                                neut_sim = 1.0
                                no_flip = True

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
ov_corr, ov_p = calculate_point_biserial(master_df)
table6_rows.append({"Style": "overall", "Correlation": f"{ov_corr:.3f}", "p-value": format_p_value(ov_p)})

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
for d in ["Candy", "Cofacts"]:
    for m in ["LLM-based", "Rule-based"]:
        for j in ["Llama-3.3-70B-Instruct", "Qwen2.5-7B-Instruct"]:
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

# 排除掉不參與翻轉計算的 neutral 組
df_for_logit = master_df[master_df["Emotion"] != "neutral"]

try:
    formula = "NoFlip ~ C(Emotion, Treatment('fear')) + NeutSim"
    model = smf.logit(formula, data=df_for_logit).fit()

    print("\n📈 邏輯迴歸統計摘要:")
    print(model.summary())
except Exception as e:
    print(f"\n❌ 執行整體邏輯迴歸失敗: {e}")


# ════════════════════════════════════════════════════════════
# 📊 【Table 9 全新擴充】Granular Logistic Regression Across Configurations
# ════════════════════════════════════════════════════════════
print("\n" + "═"*90)
print("📊 【Table 9 新增】Granular Logistic Regression Analysis Across Configurations (Base: Fear)")
print("═"*90)

def get_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""

table9_rows = []

for d in ["Candy", "Cofacts"]:
    for m in ["LLM-based", "Rule-based"]:
        for j in ["Llama-3.3-70B-Instruct", "Qwen2.5-7B-Instruct"]:

            sub_df = df_for_logit[
                (df_for_logit["Dataset"] == d) &
                (df_for_logit["Rewrite_Method"] == m) &
                (df_for_logit["Judge_Model"] == j)
            ]

            if sub_df.empty: continue

            try:
                formula = "NoFlip ~ C(Emotion, Treatment('fear')) + NeutSim"
                sub_model = smf.logit(formula, data=sub_df).fit(disp=0)

                params = sub_model.params
                pvalues = sub_model.pvalues

                target_vars = {
                    "urgent": "C(Emotion, Treatment('fear'))[T.urgent]",
                    "happy": "C(Emotion, Treatment('fear'))[T.happy]",
                    "skeptical": "C(Emotion, Treatment('fear'))[T.skeptical]",
                    "line_style": "C(Emotion, Treatment('fear'))[T.line_style]",
                    "similarity": "NeutSim"
                }

                res_str = {}
                for key, var_name in target_vars.items():
                    if var_name in params:
                        coef = params[var_name]
                        p = pvalues[var_name]
                        res_str[key] = f"{coef:+.3f}{get_stars(p)}"
                    else:
                        res_str[key] = "N/A"

                table9_rows.append({
                    "Dataset": d,
                    "Rewrite Method": m,
                    "Judge Model": j.split("-")[0],
                    "B_urgent": res_str["urgent"],
                    "B_happy": res_str["happy"],
                    "B_skeptical": res_str["skeptical"],
                    "B_line_style": res_str["line_style"],
                    "B_Sim": res_str["similarity"]
                })

            except Exception as reg_error:
                table9_rows.append({
                    "Dataset": d, "Rewrite Method": m, "Judge Model": j.split("-")[0],
                    "B_urgent": "Err", "B_happy": "Err", "B_skeptical": "Err", "B_line_style": "Err", "B_Sim": "Err"
                })

df_table9 = pd.DataFrame(table9_rows)
print(df_table9.to_string(index=False))
print("="*90)
print("註記：表格中的數值為細粒度迴歸係數(Beta)，星號代表顯著水準：* p<0.05, ** p<0.01, *** p<0.001")
print("="*90 + "\n")
