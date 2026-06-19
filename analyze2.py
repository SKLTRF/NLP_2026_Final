import json
import pandas as pd
from decimal import Decimal, ROUND_HALF_UP

def strict_round(val, decimals=3):
    """標準四捨五入函數，確保完全符合人類數學直覺，絕不偷跑無條件捨去"""
    if val is None or pd.isna(val):
        return "0.000"
    return str(Decimal(str(float(val))).quantize(Decimal('1.' + '0' * decimals), rounding=ROUND_HALF_UP))

def strict_round_delta(val, decimals=3):
    """專門處理變化量 (Delta) 的四捨五入，自動精準補上 + 或 - 號"""
    if val is None or pd.isna(val):
        return "0.000"
    rounded = Decimal(str(float(val))).quantize(Decimal('1.' + '0' * decimals), rounding=ROUND_HALF_UP)
    if rounded > 0:
        return f"+{rounded}"
    elif rounded < 0:
        return f"{rounded}"
    else:
        return "0.000"

def analyze_json_fixed(file_path, threshold=0.8):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('results', data) if isinstance(data, dict) else data
    target_emotions = ['original', 'neutral', 'urgent', 'fear', 'skeptical', 'happy', 'line_style']

    # 類別名稱中英對照表（確保輸出與您的 JSON 統計格式完全一致）
    cat_mapping = {
        '醫療': 'health', 'health': 'health',
        '詐騙': 'scam', 'scam': 'scam',
        '公共事務': 'public', 'public': 'public',
        '其他': 'other', 'other': 'other'
    }

    rows = []
    for sample in samples:
        sample_id = sample.get('id')

        # ─── 修正點 1：精準對齊您的「資料類別」欄位 ───
        raw_cat = sample.get('資料類別', 'other')
        category = cat_mapping.get(raw_cat, str(raw_cat).lower().strip())

        emotions = sample.get('情緒結果', {})
        for emotion in target_emotions:
            if emotion not in emotions:
                continue

            details = emotions[emotion]

            # ─── 修正點 2：動態相似度抓取機制 ───
            # 尋找細節內所有包含「相似度」或「similarity」關鍵字的欄位
            sim = None
            for k, v in details.items():
                if '相似度' in k or 'similarity' in k.lower():
                    sim = float(v)
                    break

            # 基準點處理：original 與 neutral 若無改寫相似度欄位，預設為 1.0 (不淘汰)
            if sim is None:
                if emotion in ['original', 'neutral']:
                    sim = 1.0
                else:
                    sim = 0.0  # 其他情緒若找不到相似度則視為 0 淘汰，避免污染數據

            # 讀取對比布林值，並轉成 1 和 0 以利計算精準平均值
            m_neutral = 1 if details.get('與中性判斷相同') is True else (1 if emotion == 'neutral' else 0)
            m_gt = 1 if details.get('與gt相同') is True else 0

            rows.append({
                'id': sample_id,
                'category': category,
                'emotion': emotion,
                'similarity': sim,
                'match_neutral': m_neutral,
                'match_gt': m_gt
            })

    df_all = pd.DataFrame(rows)
    unique_cats = [c for c in df_all['category'].unique() if c != 'unknown']

    # ─── 📊 核心對比計算函數（全面強制四捨五入） ───
    def run_probability_comparison_analysis(df_source, title_name):
        print(f"\n======================================================================================")
        print(f"📊 分析範疇: {title_name}")
        print(f"======================================================================================")

        comparison_rows = []
        for emotion in target_emotions:
            df_emo = df_source[df_source['emotion'] == emotion]
            if len(df_emo) == 0:
                continue

            # 原始全量數據
            orig_n = len(df_emo)
            orig_p_neutral = df_emo['match_neutral'].mean()
            orig_p_gt = df_emo['match_gt'].mean()

            # 排除低相似度篩選 (Similarity >= 0.8)
            df_filtered = df_emo[df_emo['similarity'] >= threshold]
            filt_n = len(df_filtered)

            if filt_n > 0:
                filt_p_neutral = df_filtered['match_neutral'].mean()
                filt_p_gt = df_filtered['match_gt'].mean()
            else:
                filt_p_neutral, filt_p_gt = 0.0, 0.0

            # 計算變化量 Delta
            delta_neutral = filt_p_neutral - orig_p_neutral
            delta_gt = filt_p_gt - orig_p_gt
            drop_rate = ((orig_n - filt_n) / orig_n) * 100

            comparison_rows.append({
                '情緒維度': emotion,
                '原始樣本': orig_n,
                '篩選後': filt_n,
                '淘汰率': f"{strict_round(drop_rate, 1)}%",
                '原中性率': strict_round(orig_p_neutral, 3),
                '新中性率': strict_round(filt_p_neutral, 3),
                '中性率變化': strict_round_delta(delta_neutral, 3),
                '原GT率': strict_round(orig_p_gt, 3),
                '新GT率': strict_round(filt_p_gt, 3),
                'GT率變化': strict_round_delta(delta_gt, 3)
            })

        df_report = pd.DataFrame(comparison_rows)
        print(df_report.to_string(index=False))

    # 1. 輸出總體數據對比 (Overall)
    run_probability_comparison_analysis(df_all, "總體數據 (Overall Statistics)")

    # 2. 輸出各子類別獨立對比 (Stratified Categories)
    for cat in sorted(unique_cats):
        df_cat = df_all[df_all['category'] == cat]
        run_probability_comparison_analysis(df_cat, f"子類別獨立分析: [{cat}]")

if __name__ == '__main__':
    # 請將您的明細 JSON 檔名路徑放在這裡
    analyze_json_fixed('candy500/llm_candy_llama.json', threshold=0.9)
