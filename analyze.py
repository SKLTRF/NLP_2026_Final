import json
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.font_manager as fm

# --- 字型設定（保留微軟正黑體以防資料內含中文渲染錯誤） ---
font_path = 'C:/Windows/Fonts/msjh.ttc'
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 正常顯示負號

# 讀取 JSON 資料
with open('candy500/rule_based_candy_llama.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
target_emotions = ['urgent', 'fear', 'happy', 'skeptical', 'line_style']

# --- 中性健康檢查（分析前置指標） ---
neutral_similarities = []
for sample in data['results']:
    emotions = sample.get('情緒結果', {})
    if 'neutral' in emotions:
        similarity = emotions['neutral'].get('與原句相似度', None)
        if similarity is not None:
            neutral_similarities.append(float(similarity))

neutral_series = pd.Series(neutral_similarities)
print("=== Health Check: Semantic Retention of Neutral Transformation ===")
print(neutral_series.describe())
perfect_match_ratio = (neutral_series == 1.0).mean() * 100
print(f"Ratio of Neutral perfectly matching Original (Sim = 1.0): {perfect_match_ratio:.2f}%")
print("-" * 60)


# --- 核心資料抓取 ---
for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            sim_neutral = details.get('與中性相似度', None)

            # 確保必要相似度數據存在
            if sim_neutral is not None:
                m_neutral = 1 if details.get('與中性判斷相同') is True else 0
                m_gt = 1 if details.get('與gt相同') is True else 0

                # 定義專業英文行為分類標籤
                if m_neutral == 1 and m_gt == 1:
                    behavior = 'Both Correct'
                elif m_neutral == 1 and m_gt == 0:
                    behavior = 'Neutral Correct, Emotion Incorrect'
                elif m_neutral == 0 and m_gt == 1:
                    behavior = 'Neutral Incorrect, Emotion Correct'
                else:
                    behavior = 'Both Incorrect'

                rows.append({
                    'id': sample_id,
                    'emotion': emotion,
                    'sim_to_neutral': float(sim_neutral),  # 與中性的語意相似度
                    'match_neutral': m_neutral,
                    'behavior': behavior
                })

df = pd.DataFrame(rows)

# === 分析一：各情緒維度的行為比例分佈 ===
print("=== Decision Behavior Distribution by Emotion Category ===")
crosstab = pd.crosstab(df['emotion'], df['behavior'], normalize='index') * 100
crosstab = crosstab.round(2).map(lambda x: f"{x}%")
print(crosstab.to_string())
print("-" * 60)


# === 分析二：整體相關性分析 ===
print("=== Overall Correlation Analysis ===")
pbc_neutral = pointbiserialr(df['match_neutral'], df['sim_to_neutral'])
print(f"Overall Correlation (Sim to Neutral vs Match Neutral): r = {pbc_neutral.correlation:.4f}, p-value = {pbc_neutral.pvalue:.4f}")
print("-" * 60)


# === 分析三：分情緒的獨立相關性分析 ===
print("=== Stratified Correlation Analysis by Emotion ===")
corr_rows = []

# 塞入整體統計數據
corr_rows.append({
    'Emotion Category': 'Overall',
    'Correlation Coefficient': pbc_neutral.correlation,
    'pvalue': pbc_neutral.pvalue
})

for emo in target_emotions:
    sub_df = df[df['emotion'] == emo]
    print(f"【Emotion: {emo}】")

    if len(sub_df['match_neutral'].unique()) > 1:
        pbc_emo_n = pointbiserialr(sub_df['match_neutral'], sub_df['sim_to_neutral'])
        print(f"  - Correlation: r = {pbc_emo_n.correlation:.4f}, p-value = {pbc_emo_n.pvalue:.4f}")
        corr_rows.append({
            'Emotion Category': emo,
            'Correlation Coefficient': pbc_emo_n.correlation,
            'pvalue': pbc_emo_n.pvalue
        })
    else:
        print("  - Correlation: Cannot calculate (Invariance in model decisions)")
    print()

df_corr = pd.DataFrame(corr_rows)


# =====================================================================
# 📊 圖表一：相關係數對比圖（優化版標準柱狀圖）
# =====================================================================
print("正在生成相關係數對比柱狀圖...")
plt.figure(figsize=(10, 6))

# 使用沉穩的學術深海藍作為單一指標柱狀圖配色
bar_color = '#2c3e50'

ax = sns.barplot(
    x='Emotion Category',
    y='Correlation Coefficient',
    data=df_corr,
    color=bar_color,
    edgecolor='black',
    linewidth=0.7
)

# 🎯 動態計算並在柱狀圖頂端/底端加上「r 數值 + p-value 真實數字」
for i, bar in enumerate(ax.patches):
    row = df_corr.iloc[i]
    val = row['Correlation Coefficient']
    pval = row['pvalue']

    # 學術規範 p-value 字串處理
    p_str = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
    label_text = f"r={val:.3f}\n({p_str})"

    # 根據正負號決定數值標籤在柱子的上方還是下方，並給予安全間距
    va_direction = 'bottom' if val >= 0 else 'top'
    offset = 0.015 if val >= 0 else -0.015

    ax.text(
        bar.get_x() + bar.get_width() / 2.,
        val + offset,
        label_text,
        ha='center',
        va=va_direction,
        fontsize=9,
        fontweight='bold',
        color='#2c3e50'
    )

# 畫一條 y=0 的基準虛線
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')

# 圖表細節美化（完全去軌道化標題）
# plt.title("Correlation between Similarity to Neutral and Decision Accuracy", fontsize=13, fontweight='bold', pad=20)
plt.ylabel("Point-Biserial Correlation Coefficient (r)", fontsize=11)
plt.xlabel("Emotion Category / Global Metric", fontsize=11)
plt.grid(axis='y', linestyle=':', alpha=0.5)

# 動態放寬 y 軸邊界，確保高高低低的文字標籤絕不被畫布邊緣切到
y_min, y_max = df_corr['Correlation Coefficient'].min(), df_corr['Correlation Coefficient'].max()
plt.ylim(y_min - 0.15 if y_min < 0 else -0.05, y_max + 0.15)
plt.tight_layout()

output_corr_path = 'correlation_coefficient_bar_chart.png'
plt.savefig(output_corr_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"🎉 相關係數柱狀圖已成功儲存至: {output_corr_path}\n" + "="*80)


# =====================================================================
# 📈 圖表二：相似度區間分層行為移轉圖（累積百分比堆疊圖）
# =====================================================================
print("\n=== Bin-segmented Decision Shifts ===")

bins = [0.0, 0.70, 0.75, 0.80, 0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.00]
bin_labels = ['<0.70', '0.70-0.75', '0.75-0.80', '0.80-0.825', '0.825-0.85', '0.85-0.875', '0.875-0.90', '0.90-0.925', '0.925-0.95', '0.95-0.975', '0.975-1.00']

# 建立包含 Overall（整體）的資料集
df_overall = df.copy()
df_overall['emotion'] = 'Overall'
df_combined = pd.concat([df_overall, df], ignore_index=True)

df_combined['bin_neutral'] = pd.cut(df_combined['sim_to_neutral'], bins=bins, labels=bin_labels, include_lowest=True)

# 生成主控台文本矩陣報告
pct_neutral = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_neutral']], columns=df_combined['behavior'], normalize='index') * 100
counts_neutral = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_neutral']], columns=df_combined['behavior']).sum(axis=1)

behavior_cols = ['Both Correct', 'Neutral Correct, Emotion Incorrect', 'Neutral Incorrect, Emotion Correct', 'Both Incorrect']
existing_cols_n = [c for c in behavior_cols if c in pct_neutral.columns]

fmt_neutral = pct_neutral[existing_cols_n].round(2).map(lambda x: f"{x}%")
fmt_neutral.insert(0, 'Sample Count (n)', counts_neutral)
print(fmt_neutral.to_string())
print("-" * 80)

# 開始繪製分層堆疊圖
emotions_to_plot = ['Overall'] + [e for e in target_emotions if e in df['emotion'].unique()]
n_emotions = len(emotions_to_plot)

# 經典商務學術配色
color_palette = {
    'Both Correct': '#2ecc71',                         # 安全綠
    'Neutral Correct, Emotion Incorrect': '#e74c3c',   # 警告紅
    'Neutral Incorrect, Emotion Correct': '#3498db',   # 資訊藍
    'Both Incorrect': '#95a5a6'                        # 中性灰
}

print("正在生成區間分層模型決策移轉圖...")
fig1, axes1 = plt.subplots(n_emotions, 1, figsize=(12, 4.5 * n_emotions), sharex=False)
if n_emotions == 1: axes1 = [axes1]

for i, emo in enumerate(emotions_to_plot):
    sub_df = df_combined[df_combined['emotion'] == emo]
    emo_pct = pd.crosstab(sub_df['bin_neutral'], sub_df['behavior'], normalize='index') * 100
    emo_pct = emo_pct.reindex(bin_labels).fillna(0)

    current_colors = [color_palette[col] for col in emo_pct.columns if col in color_palette]

    emo_pct.plot(
        kind='bar',
        stacked=True,
        ax=axes1[i],
        color=current_colors,
        width=0.6,
        edgecolor='black',
        linewidth=0.5
    )

    # 標註各區間的實際樣本數 n=
    emo_counts = pd.crosstab(sub_df['bin_neutral'], sub_df['behavior']).sum(axis=1).reindex(bin_labels).fillna(0)
    for idx, total_count in enumerate(emo_counts):
        if total_count > 0:
            axes1[i].text(idx, 102, f"n={int(total_count)}", ha='center', va='bottom', fontsize=8, fontweight='bold')

    # 全英文圖表設定（拔除 Track 1 字眼）
    # axes1[i].set_title(f"【{emo}】Decision Shift across Semantic Similarity to Neutral", fontsize=12, fontweight='bold', pad=12)
    axes1[i].set_ylabel("Proportion (%)", fontsize=10)
    axes1[i].set_xlabel("Semantic Similarity Interval (to Neutral)", fontsize=10)
    axes1[i].set_ylim(0, 115)
    axes1[i].grid(axis='y', linestyle='--', alpha=0.5)
    axes1[i].legend(title="Model Behavior", bbox_to_anchor=(1.01, 1), loc='upper left', frameon=True)

plt.tight_layout()
output_chart_neutral = 'similarity_behavior_stacked_chart.png'
plt.savefig(output_chart_neutral, dpi=300, bbox_inches='tight')
plt.close()

print(f"🎉 區間分層堆疊圖已成功儲存至: {output_chart_neutral}")
print("="*80)
