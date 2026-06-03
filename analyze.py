import json
import pandas as pd

# 1. 讀取並解析 JSON 資料（請確保檔案路徑正確）
with open('candy/llm_result_candy_similarity.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

rows = []
target_emotions = ['urgent', 'fear', 'skeptical', 'happy', 'line_style']

for sample in data['results']:
    sample_id = sample['id']
    emotions = sample.get('情緒結果', {})

    for emotion, details in emotions.items():
        if emotion in target_emotions:
            similarity = details.get('語意相似度', None)
            if similarity is not None:
                rows.append({
                    'emotion': emotion,
                    'similarity': float(similarity),
                    'match_neutral': 1 if details.get('與中性判斷相同') is True else 0,
                    'match_gt': 1 if details.get('與gt相同') is True else 0
                })

df = pd.DataFrame(rows)

# 2. 分情緒（Emotion）進行聚合統計
emotion_summary = df.groupby('emotion').agg(
    資料筆數=('similarity', 'count'),
    平均語意相似度=('similarity', 'mean'),
    與中性相同率=('match_neutral', 'mean'),
    與GT相同率=('match_gt', 'mean')
).reset_index()

# 為了美觀，將比率乘以 100 顯示為百分比
emotion_summary['與中性相同率'] = emotion_summary['與中性相同率'].map(lambda x: f"{x*100:.2f}%")
emotion_summary['與GT相同率'] = emotion_summary['與GT相同率'].map(lambda x: f"{x*100:.2f}%")
emotion_summary['平均語意相似度'] = emotion_summary['平均語意相似度'].round(4)

print("=== 各情緒維度綜合統計表現 ===")
print(emotion_summary.to_string(index=False))
