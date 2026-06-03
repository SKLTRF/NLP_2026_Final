import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr

# 1. 讀取並解析 JSON 資料
# 假設你的檔案叫做 data.json
with open('candy/llm_result_candy_similarity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
# 定義需要納入分析的情緒變體（排除 original 和 neutral）
target_emotions = ['urgent', 'fear', 'skeptical', 'happy', 'line_style']

for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            # 確保資料中含有語意相似度（有時 skeptical 漏掉需防呆）
            similarity = details.get('語意相似度', None)

            if similarity is not None:
                rows.append({
                    'id': sample_id,
                    'emotion': emotion,
                    'similarity': float(similarity),
                    'match_neutral': 1 if details.get('與中性判斷相同') is True else 0,
                    'match_gt': 1 if details.get('與gt相同') is True else 0
                })

df = pd.DataFrame(rows)
print(f"成功萃取 {len(df)} 筆情緒擾動資料。\n")

# --- 2. 統計描述 ---
print("=== 語意相似度基本統計 ===")
print(df['similarity'].describe())
print("\n=== 與中性判斷相同（正確率） ===")
print(df['match_neutral'].value_counts(normalize=True))
print("\n=== 與基準答案(gt)相同（正確率） ===")
print(df['match_gt'].value_counts(normalize=True))
print("-" * 50)

# --- 3. 相關性分析 (Point-Biserial Correlation) ---
pbc_neutral = pointbiserialr(df['match_neutral'], df['similarity'])
pbc_gt = pointbiserialr(df['match_gt'], df['similarity'])

print("=== 相關性分析結果 ===")
print(f"語意相似度 vs 與中性判斷相同: 相關係數 = {pbc_neutral.correlation:.4f}, p-value = {pbc_neutral.pvalue:.4f}")
print(f"語意相似度 vs 與 gt 判斷相同     : 相關係數 = {pbc_gt.correlation:.4f}, p-value = {pbc_gt.pvalue:.4f}")
print("-" * 50)

# --- 4. 繪圖可視化 ---
plt.figure(figsize=(12, 5))

# 子圖 1：Vs 中性判斷
plt.subplot(1, 2, 1)
sns.boxplot(x='match_neutral', y='similarity', data=df)
plt.title('Similarity vs Match Neutral')
plt.xlabel('Match Neutral (0=False, 1=True)')
plt.ylabel('Semantic Similarity')

# 子圖 2：Vs GT
plt.subplot(1, 2, 2)
sns.boxplot(x='match_gt', y='similarity', data=df)
plt.title('Similarity vs Match GT')
plt.xlabel('Match GT (0=False, 1=True)')
plt.ylabel('Semantic Similarity')

plt.tight_layout()
plt.show()
