import json
import pandas as pd
from scipy.stats import pointbiserialr

with open('candy/rule_based_result_candy_similarity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
target_emotions = ['urgent', 'fear', 'happy', "skeptical", 'line_style']

neutral_similarities = []

for sample in data['results']:
    emotions = sample.get('情緒結果', {})
    if 'neutral' in emotions:
        similarity = emotions['neutral'].get('與原句相似度', None)
        if similarity is not None:
            neutral_similarities.append(float(similarity))

# 轉換成 Pandas Series 進行統計
neutral_series = pd.Series(neutral_similarities)

print("=== 中性句（Neutral）的語意保留度健康檢查 ===")
print(neutral_series.describe())

# 檢查有多少比例是完全沒有漂移的（相似度等於 1.0）
perfect_match_ratio = (neutral_series == 1.0).mean() * 100
print(f"\n中性句與原句完全相同的比例（相似度 = 1.0）: {perfect_match_ratio:.2f}%")

for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            similarity = details.get('與中性相似度', None)
            if similarity is not None:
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
                    'similarity': float(similarity),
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

# === 分析二：整體相關性分析 (Point-Biserial Correlation) ===
print("=== 整體相關性分析結果 ===")
pbc_neutral = pointbiserialr(df['match_neutral'], df['similarity'])
pbc_gt = pointbiserialr(df['match_gt'], df['similarity'])

print(f"整體 - 與中性相似度 vs 與中性判斷相同: 相關係數 = {pbc_neutral.correlation:.4f}, p-value = {pbc_neutral.pvalue:.4f}")
print(f"整體 - 與中性相似度 vs 與 gt 判斷相同     : 相關係數 = {pbc_gt.correlation:.4f}, p-value = {pbc_gt.pvalue:.4f}")
print("-" * 60)

# === 分析三：分情緒的獨立相關性分析 ===
print("=== 各情緒維度獨立相關性分析 ===")
for emo in target_emotions:
    sub_df = df[df['emotion'] == emo]
    print(f"【情緒類別: {emo}】")

    # 防呆：如果某個情緒的 match 欄位全為 1 或全為 0（無變異），pointbiserialr 會報錯
    if len(sub_df['match_neutral'].unique()) > 1:
        pbc_emo_n = pointbiserialr(sub_df['match_neutral'], sub_df['similarity'])
        print(f"  - 與中性相似度 vs 與中性相同: 相關係數 = {pbc_emo_n.correlation:.4f}, p-value = {pbc_emo_n.pvalue:.4f}")
    else:
        print("  - 與中性相似度 vs 與中性相同: 無法計算 (該組模型判斷結果完全一致)")

    if len(sub_df['match_gt'].unique()) > 1:
        pbc_emo_g = pointbiserialr(sub_df['match_gt'], sub_df['similarity'])
        print(f"  - 與中性相似度 vs 與 gt 判斷相同 : 相關係數 = {pbc_emo_g.correlation:.4f}, p-value = {pbc_emo_g.pvalue:.4f}")
    else:
        print("  - 與中性相似度 vs 與 gt 判斷相同 : 無法計算 (該組模型判斷結果完全一致)")
    print()
