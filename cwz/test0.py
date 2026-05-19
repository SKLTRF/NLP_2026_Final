import pandas
import json
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
# 1. 引入讀取 .env 的套件
from dotenv import load_dotenv

# 2. 自動尋找並讀取同資料夾底下的 .env 檔案
load_dotenv()

# 1. 定義我們想要的輸出結構
class EmotionAnalysis(BaseModel):
    joy: float = Field(description="高興的情緒機率值，範圍 0.0 到 1.0")
    sadness: float = Field(description="悲傷的情緒機率值，範圍 0.0 到 1.0")
    anger: float = Field(description="憤怒的情緒機率值，範圍 0.0 到 1.0")
    fear: float = Field(description="恐懼的情緒機率值，範圍 0.0 到 1.0")
    neutral: float = Field(description="中立的情緒機率值，範圍 0.0 到 1.0")

# 2. 初始化 Gemini 客戶端
# 程式會自動讀取環境變數 中的 GEMINI_API_KEY
client = genai.Client()

def analyze_emotions_batch(text_list: list[str]) -> list[dict]:
    results = []

    # 建議使用 gemini-2.5-flash，速度快且對結構化輸出支援極佳
    model_name = "gemini-2.5-flash"

    for i, text in enumerate(text_list):
        print(f"正在處理 ({i+1}/{len(text_list)}): {text[:15]}...")

        prompt = f"""
        請分析以下文本的情緒傾向。
        你必須評估以下五種情緒的方向值：高興(joy)、悲傷(sadness)、憤怒(anger)、恐懼(fear)、中立(neutral)。

        【嚴格規則】：
        1. 這五個情緒數值都必須介於 0.0 到 1.0 之間。
        2. 這五個數值相加的總和必須「剛好等於 1.0」。

        欲分析的文本：
        "{text}"
        """

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    # 強制指定輸出格式為我們定義的 Pydantic 類別
                    response_mime_type="application/json",
                    response_schema=EmotionAnalysis,
                    temperature=0.1, # 低隨機性，讓數值計算更精準穩定
                ),
            )

            # 由於指定了 response_schema，response.text 會是完美的 JSON 字串
            emotion_data = json.loads(response.text)
            emotion_data["text"] = text # 把原文字補回去方便對照
            results.append(emotion_data)

        except Exception as e:
            print(f"處理文本時發生錯誤: {text}. 錯誤訊息: {e}")
            results.append({
                "text": text, "joy": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 0.0, "error": str(e)
            })

    return results

# --- 測試大量數據執行 ---
if __name__ == "__main__":
    # 範例大量中立與微情緒句子
    sentences = [
        "今天下午可能會下雨",
        "火車在上午十點抵達車站",
        "公司下週開始新的排班制度",
        "圖書館下午六點關門",
        "便利商店正在更換商品陳列",
        "醫院今天增加夜間門診",
        "公車在尖峰時段比較擁擠",
        "學校將於月底舉辦運動會",
        "餐廳今天供應新的套餐",
        "銀行正在更新提款系統",
        "垃圾車晚上八點會經過社區",
        "超市的水果區重新開放",
        "會議預計在九點開始",
        "停車場今天暫停使用",
        "氣溫比昨天低兩度",
        "社區中心正在整修",
        "咖啡店提供免費無線網路",
        "工廠下午停止運作",
        "這條道路正在施工",
        "夜市今天照常營業",
        "海邊今天風浪較大",
        "學生正在教室準備考試",
        "記者在現場等待採訪",
        "辦公室今天進行設備檢查",
        "公園裡有很多人在散步",
        "附近的商店正在播放音樂",
        "老師正在批改作業",
        "研究生下午參加研討會",
        "捷運站今天人流較多",
        "司機正在檢查車輛",
        "今天下午兩點半有一場跨部門的例行會議。",
        "聽說隔壁團隊專案拿到了大獎，真是為他們感到高興！",
        "剛收到通知，我們努力了三個月的企劃案被無預警取消了。",
        "外面的雷聲好大，突然停電讓整個辦公室一片漆黑。",
        "你到底要我說幾次？這份報告的格式根本就不對！",
        "這款新產品預計將在下個季度正式上市銷售。"
    ]

    # 執行分析
    analysis_results = analyze_emotions_batch(sentences)

    # 3. 呈現結果 (轉成 Pandas DataFrame 方便觀看)
    try:
        import pandas as pd
        df = pd.DataFrame(analysis_results)
        # 調整欄位順序
        df = df[['text', 'joy', 'sadness', 'anger', 'fear', 'neutral']]

        print("\n=== 分析結果 ===")
        print(df.to_string(index=False))

        # 可選：匯出成 CSV 檔案
        df.to_csv("emotion_analysis_results.csv", index=False, encoding="utf-8-sig")
    except ImportError:
        # 如果沒裝 pandas 就直接印出 JSON
        import pprint
        pprint.pprint(analysis_results)