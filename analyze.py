import json
import pandas as pd

with open('candy/llm_result_candy_similarity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
target_emotions = ['fear', 'happy', 'line_style', 'urgent']

for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            similarity = details.get('語意相似度', None)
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
                    'emotion': emotion,
                    'behavior': behavior
                })

df = pd.DataFrame(rows)

# 交叉計算每個情緒的行為比例
crosstab = pd.crosstab(df['emotion'], df['behavior'], normalize='index') * 100

# 新版 Pandas 使用 .map() 來處理整個 DataFrame 的元素轉換
crosstab = crosstab.round(2).map(lambda x: f"{x}%")

print("=== 各情緒維度與中性和GT相比的判斷 ===")
print(crosstab.to_string())
