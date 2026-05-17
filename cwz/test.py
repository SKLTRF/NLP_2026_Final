import ollama

def chat_with_llm(stream=False):
    # 設定你已經下載的模型名稱
    model_name = 'qwen2.5:7b-instruct'

    # 定義對話紀錄，可以包含 System 提示詞與 User 訊息
    messages = [
        {
            'role': 'system',
            'content': '請將以下句子改寫成帶有高興情緒的句子。'
        },
        {
            'role': 'user',
            'content': '天空是藍色的。'
        }
    ]

    print("思考中...")

    if stream:
        # 啟用 stream=True
        response_stream = ollama.chat(model=model_name, messages=messages, stream=True)

        # 透過迴圈即時輸出每個字
        for chunk in response_stream:
            print(chunk['message']['content'], end="", flush=True)
        print() # 最後換行
    else:
        # 呼叫 Ollama API
        response = ollama.chat(model=model_name, messages=messages)

        # 讀取回應內容
        print("\nAI 回覆：")
        print(response['message']['content'])

if __name__ == "__main__":
    chat_with_llm(stream=True)
