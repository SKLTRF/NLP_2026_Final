import json
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
import matplotlib.pyplot as plt
import seaborn as sns
import os  # 👈 新增這行
import matplotlib.font_manager as fm  # 👈 新增這行

# --- 終極字型修正：直接從 Windows 系統載入微軟正黑體 ---
font_path = 'C:/Windows/Fonts/msjh.ttc'  # Windows 標準微軟正黑體路徑
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)    # 強制加入 Matplotlib 字型庫
else:
    # 備用方案（如果沒找到，試試微軟雅黑）
    alt_path = 'C:/Windows/Fonts/msyh.ttc'
    if os.path.exists(alt_path):
        fm.fontManager.addfont(alt_path)

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 正常顯示負號

# 讀取具備雙相似度指標的 JSON
with open('candy500/qwen2.5-7b-instruct_judge_result_with_similarity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
target_emotions = ['urgent', 'fear', 'happy', "skeptical", 'line_style']

# --- 中性健康檢查維持不變 ---
neutral_similarities = []
for sample in data['results']:
    emotions = sample.get('情緒結果', {})
    if 'neutral' in emotions:
        similarity = emotions['neutral'].get('與原句相似度', None)
        if similarity is not None:
            neutral_similarities.append(float(similarity))

neutral_series = pd.Series(neutral_similarities)
print("=== 中性（Neutral）的語意保留度健康檢查 ===")
print(neutral_series.describe())

perfect_match_ratio = (neutral_series == 1.0).mean() * 100
print(f"\n中性與原句完全相同的比例（相似度 = 1.0）: {perfect_match_ratio:.2f}%")
print("-" * 60)


# --- 核心修改：同時抓取兩種相似度並建立 DataFrame ---
for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            # 同時獲取兩種相似度欄位
            sim_neutral = details.get('與中性相似度', None)
            sim_original = details.get('與原句相似度', None)

            # 確保兩個相似度數據都有拿到才進行分析
            if sim_neutral is not None and sim_original is not None:
                m_neutral = 1 if details.get('與中性判斷相同') is True else 0
                m_gt = 1 if details.get('與gt相同') is True else 0

                # 分類四種行為
                if m_neutral == 1 and m_gt == 1:
                    behavior = '中性和情緒都答對'
                elif m_neutral == 0 and m_gt == 0:
                    behavior = '中性答對情緒答錯'
                elif m_neutral == 1 and m_gt == 0:
                    behavior = '中性和情緒都答錯'
                elif m_neutral == 0 and m_gt == 1:
                    behavior = '中性答錯情緒答對'

                rows.append({
                    'id': sample_id,
                    'emotion': emotion,
                    'sim_to_neutral': float(sim_neutral),    # 軌道一：與中性的相似度
                    'sim_to_original': float(sim_original),  # 軌道二：與原句的相似度
                    'match_neutral': m_neutral,
                    'match_gt': m_gt,
                    'behavior': behavior
                })

df = pd.DataFrame(rows)

# === 分析一：各情緒維度的四象限行為比例 ===
print("=== 各情緒維度與中性和GT相比的判斷 ===")
crosstab = pd.crosstab(df['emotion'], df['behavior'], normalize='index') * 100
crosstab = crosstab.round(2).map(lambda x: f"{x}%")
print(crosstab.to_string())
print("-" * 60)


# === 分析二：整體相關性分析 (雙軌對齊修正版) ===
print("=== 整體相關性分析結果 ===")
# 軌道一：與中性相似度 vs 與中性判斷相同
pbc_neutral = pointbiserialr(df['match_neutral'], df['sim_to_neutral'])
# 軌道二：與原句相似度 vs 與 gt 判斷相同
pbc_gt = pointbiserialr(df['match_gt'], df['sim_to_original'])

print(f"整體軌道一 - 與中性相似度 vs 與中性判斷相同: 相關係數 = {pbc_neutral.correlation:.4f}, p-value = {pbc_neutral.pvalue:.4f}")
print(f"整體軌道二 - 與原句相似度 vs 與 gt 判斷相同: 相關係數 = {pbc_gt.correlation:.4f}, p-value = {pbc_gt.pvalue:.4f}")
print("-" * 60)


# === 分析三：分情緒的獨立相關性分析 (雙軌對齊修正版) ===
print("=== 各情緒維度獨立相關性分析 ===")
for emo in target_emotions:
    sub_df = df[df['emotion'] == emo]
    print(f"【情緒類別: {emo}】")

    # 軌道一分組計算
    if len(sub_df['match_neutral'].unique()) > 1:
        pbc_emo_n = pointbiserialr(sub_df['match_neutral'], sub_df['sim_to_neutral'])
        print(f"  - 軌道一 (與中性相似度 vs 與中性相同) : 相關係數 = {pbc_emo_n.correlation:.4f}, p-value = {pbc_emo_n.pvalue:.4f}")
    else:
        print("  - 軌道一 (與中性相似度 vs 與中性相同) : 無法計算 (該組模型判斷結果完全一致)")

    # 軌道二分組計算
    if len(sub_df['match_gt'].unique()) > 1:
        pbc_emo_g = pointbiserialr(sub_df['match_gt'], sub_df['sim_to_original'])
        print(f"  - 軌道二 (與原句相似度 vs 與 gt 相同) : 相關係數 = {pbc_emo_g.correlation:.4f}, p-value = {pbc_emo_g.pvalue:.4f}")
    else:
        print("  - 軌道二 (與原句相似度 vs 與 gt 相同) : 無法計算 (該組模型判斷結果完全一致)")
    print()


# =====================================================================
# 📊 分析五：雙軌相關係數對比圖 (含 p-value 數字標記版)
# =====================================================================
print("\n正在生成相關係數對比圖表...")

# 1. 建立用來畫相關係數的資料清單
corr_rows = []

# A. 先行塞入「整體」的點雙系列相關係數
corr_rows.append({
    '情緒類別': 'Overall (整體)',
    '分析軌道': '軌道一 (與中性相似度 vs 與中性相同)',
    '相關係數': pbc_neutral.correlation,
    'pvalue': pbc_neutral.pvalue
})
corr_rows.append({
    '情緒類別': 'Overall (整體)',
    '分析軌道': '軌道二 (與原句相似度 vs 與 gt 相同)',
    '相關係數': pbc_gt.correlation,
    'pvalue': pbc_gt.pvalue
})

# B. 依序塞入「各別情緒」的相關係數
for emo in target_emotions:
    sub_df = df[df['emotion'] == emo]

    # 軌道一
    if len(sub_df['match_neutral'].unique()) > 1:
        pbc_emo_n = pointbiserialr(sub_df['match_neutral'], sub_df['sim_to_neutral'])
        corr_rows.append({
            '情緒類別': emo,
            '分析軌道': '軌道一 (與中性相似度 vs 與中性相同)',
            '相關係數': pbc_emo_n.correlation,
            'pvalue': pbc_emo_n.pvalue
        })

    # 軌道二
    if len(sub_df['match_gt'].unique()) > 1:
        pbc_emo_g = pointbiserialr(sub_df['match_gt'], sub_df['sim_to_original'])
        corr_rows.append({
            '情緒類別': emo,
            '分析軌道': '軌道二 (與原句相似度 vs 與 gt 相同)',
            '相關係數': pbc_emo_g.correlation,
            'pvalue': pbc_emo_g.pvalue
        })

# 轉換為專用 DataFrame
df_corr = pd.DataFrame(corr_rows)

# 2. 開始畫圖 (稍微調整畫布高度，留出空間給兩行文字標籤)
plt.figure(figsize=(13, 6.5))

# 使用海軍藍與落日橘進行雙軌顏色對比
ax = sns.barplot(
    x='情緒類別',
    y='相關係數',
    hue='分析軌道',
    data=df_corr,
    palette=['#2c3e50', '#e67e22'],
    edgecolor='black',
    linewidth=0.7
)

# 3. 🎯 動態計算並為每個柱子加上「r 數值 + p-value 真實數字」
for i, container in enumerate(ax.containers):
    track_name = df_corr['分析軌道'].unique()[i]
    track_df = df_corr[df_corr['分析軌道'] == track_name].reset_index(drop=True)

    labels = []
    for idx, row in track_df.iterrows():
        val = row['相關係數']
        pval = row['pvalue']

        # 💡 符合學術規範的 p-value 數字處理邏輯
        if pval < 0.001:
            p_str = "p<0.001"
        else:
            p_str = f"p={pval:.3f}"

        # 💡 使用 \n 進行換行，r值在上、p值在下，視覺上最整齊好看
        labels.append(f"r={val:.3f}\n({p_str})")

    # 自動將標籤置頂或置底（若相關係數為負數），加大 padding 避免貼得太近
    ax.bar_label(container, labels=labels, padding=6, fontsize=8.5, fontweight='bold')

# 4. 圖表細節美化
plt.title("雙軌模型表現相關係數對比圖 (Point-Biserial Correlation)", fontsize=14, fontweight='bold', pad=20)
plt.ylabel("點雙系列相關係數 (r)", fontsize=12)
plt.xlabel("情緒類別 / 總體指標", fontsize=12)

# 畫一條 y=0 的基準線，方便看出正負相關
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')

# ⚠️ 關鍵修正：放寬 y 軸的上、下邊界邊距，確保雙行文字標籤絕對不會被圖表頂部或底部切掉
y_min = df_corr['相關係數'].min()
y_max = df_corr['相關係數'].max()
plt.ylim(
    y_min - 0.20 if y_min < 0 else -0.10,
    y_max + 0.25
)

plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.legend(title="分析軌道", loc='upper right', frameon=True)
plt.tight_layout()

# 5. 儲存圖表
output_corr_path = 'correlation_comparison_chart.png'
plt.savefig(output_corr_path, dpi=300, bbox_inches='tight')
print(f"🎉 相關係數對比圖 (數字 p-value 版) 已成功儲存至: {output_corr_path}")
print("="*80)

# =====================================================================
# === 分析四：雙軌區間分層分析 (含「整體 Overall」與「原句相似度」) ===
# =====================================================================
print("\n" + "="*80)
print("=== 雙軌區間分層分析 (包含 Overall 整體統計) ===")
print("="*80)

# 1. 修正區間與標籤 (修正原本標籤文字順序錯置的 Bug)
bins = [0.0, 0.70, 0.75, 0.80, 0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.00]
labels = ['<0.70', '0.70-0.75', '0.75-0.80', '0.80-0.825', '0.825-0.85', '0.85-0.875', '0.875-0.90', '0.90-0.925', '0.925-0.95', '0.95-0.975', '0.975-1.00']

# 2. 建立包含「Overall (整體)」的虛擬資料集 (因為 df 本身已排除中性，故直接複製即為所有情緒加總)
df_overall = df.copy()
df_overall['emotion'] = 'Overall (整體)'
df_combined = pd.concat([df_overall, df], ignore_index=True)

# 3. 同時計算雙軌的分箱區間
df_combined['bin_neutral'] = pd.cut(df_combined['sim_to_neutral'], bins=bins, labels=labels, include_lowest=True)
df_combined['bin_original'] = pd.cut(df_combined['sim_to_original'], bins=bins, labels=labels, include_lowest=True)

# 排序繪圖順序：將 Overall 放第一個，後面接各別情緒
emotions_to_plot = ['Overall (整體)'] + [e for e in target_emotions if e in df['emotion'].unique()]
n_emotions = len(emotions_to_plot)

# 設定標準行為與顏色對齊
behavior_cols = ['中性和情緒都答對', '中性和情緒都答錯', '中性答對情緒答錯', '中性答錯情緒答對']
color_palette = {
    '中性和情緒都答對': '#2ecc71',  # 綠色
    '中性和情緒都答錯': '#95a5a6',  # 灰色
    '中性答對情緒答錯': '#e74c3c',  # 紅色
    '中性答錯情緒答對': '#3498db'   # 藍色
}

# -----------------------------------------------------------------
# 📈 軌道一：與中性相似度 Bin 分析 (文字報告 + 繪圖)
# -----------------------------------------------------------------
print("\n[軌道一] 各情緒維度根據「與中性相似度」區間的百分比統計:")
pct_neutral = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_neutral']], columns=df_combined['behavior'], normalize='index') * 100
counts_neutral = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_neutral']], columns=df_combined['behavior']).sum(axis=1)

existing_cols_n = [c for c in behavior_cols if c in pct_neutral.columns]
fmt_neutral = pct_neutral[existing_cols_n].round(2).map(lambda x: f"{x}%")
fmt_neutral.insert(0, '區間總數量(筆)', counts_neutral)
print(fmt_neutral.to_string())
print("-" * 80)

print("正在生成軌道一視覺化圖表...")
fig1, axes1 = plt.subplots(n_emotions, 1, figsize=(12, 4.5 * n_emotions), sharex=False)
if n_emotions == 1: axes1 = [axes1]

for i, emo in enumerate(emotions_to_plot):
    sub_df = df_combined[df_combined['emotion'] == emo]
    emo_pct = pd.crosstab(sub_df['bin_neutral'], sub_df['behavior'], normalize='index') * 100
    emo_pct = emo_pct.reindex(labels).fillna(0)
    current_colors = [color_palette[col] for col in emo_pct.columns if col in color_palette]

    emo_pct.plot(kind='bar', stacked=True, ax=axes1[i], color=current_colors, width=0.6, edgecolor='black', linewidth=0.5)

    # 加上樣本數標籤 n=
    emo_counts = pd.crosstab(sub_df['bin_neutral'], sub_df['behavior']).sum(axis=1).reindex(labels).fillna(0)
    for idx, total_count in enumerate(emo_counts):
        if total_count > 0:
            axes1[i].text(idx, 102, f"n={int(total_count)}", ha='center', va='bottom', fontsize=8, fontweight='bold')

    axes1[i].set_title(f"【{emo}】軌道一：隨「與中性相似度」變化的模型決策移轉圖", fontsize=12, fontweight='bold', pad=12)
    axes1[i].set_ylabel("所占百分比 (%)", fontsize=10)
    axes1[i].set_xlabel("與中性句之語意相似度區間", fontsize=10)
    axes1[i].set_ylim(0, 115)
    axes1[i].grid(axis='y', linestyle='--', alpha=0.5)
    axes1[i].legend(title="模型判斷行為", bbox_to_anchor=(1.01, 1), loc='upper left', frameon=True)

plt.tight_layout()
output_chart_neutral = 'similarity_behavior_stacked_chart_neutral.png'
plt.savefig(output_chart_neutral, dpi=300, bbox_inches='tight')
plt.close()
print(f"🎉 軌道一圖表已儲存至: {output_chart_neutral}")


# -----------------------------------------------------------------
# 📈 軌道二：與原句相似度 Bin 分析 (文字報告 + 繪圖)
# -----------------------------------------------------------------
print("\n" + "-"*80)
print("[軌道二] 各情緒維度根據「與原句相似度」區間的百分比統計:")
pct_original = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_original']], columns=df_combined['behavior'], normalize='index') * 100
counts_original = pd.crosstab(index=[df_combined['emotion'], df_combined['bin_original']], columns=df_combined['behavior']).sum(axis=1)

existing_cols_o = [c for c in behavior_cols if c in pct_original.columns]
fmt_original = pct_original[existing_cols_o].round(2).map(lambda x: f"{x}%")
fmt_original.insert(0, '區間總數量(筆)', counts_original)
print(fmt_original.to_string())
print("-" * 80)

print("正在生成軌道二視覺化圖表...")
fig2, axes2 = plt.subplots(n_emotions, 1, figsize=(12, 4.5 * n_emotions), sharex=False)
if n_emotions == 1: axes2 = [axes2]

for i, emo in enumerate(emotions_to_plot):
    sub_df = df_combined[df_combined['emotion'] == emo]
    emo_pct = pd.crosstab(sub_df['bin_original'], sub_df['behavior'], normalize='index') * 100
    emo_pct = emo_pct.reindex(labels).fillna(0)
    current_colors = [color_palette[col] for col in emo_pct.columns if col in color_palette]

    emo_pct.plot(kind='bar', stacked=True, ax=axes2[i], color=current_colors, width=0.6, edgecolor='black', linewidth=0.5)

    # 加上樣本數標籤 n=
    emo_counts = pd.crosstab(sub_df['bin_original'], sub_df['behavior']).sum(axis=1).reindex(labels).fillna(0)
    for idx, total_count in enumerate(emo_counts):
        if total_count > 0:
            axes2[i].text(idx, 102, f"n={int(total_count)}", ha='center', va='bottom', fontsize=8, fontweight='bold')

    axes2[i].set_title(f"【{emo}】軌道二：隨「與原句相似度」變化的模型決策移轉圖", fontsize=12, fontweight='bold', pad=12)
    axes2[i].set_ylabel("所占百分比 (%)", fontsize=10)
    axes2[i].set_xlabel("與原句之語意相似度區間", fontsize=10)
    axes2[i].set_ylim(0, 115)
    axes2[i].grid(axis='y', linestyle='--', alpha=0.5)
    axes2[i].legend(title="模型判斷行為", bbox_to_anchor=(1.01, 1), loc='upper left', frameon=True)

plt.tight_layout()
output_chart_original = 'similarity_behavior_stacked_chart_original.png'
plt.savefig(output_chart_original, dpi=300, bbox_inches='tight')
plt.close()
print(f"🎉 軌道二圖表已儲存至: {output_chart_original}")
print("=====================================================================")
