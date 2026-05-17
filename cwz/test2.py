import ollama

def super_fast_chat():
    model_name = 'qwen2.5:7b-instruct'

    messages = [
        {
            'role': 'system',
            'content': '請將以下句子改寫成帶有高興情緒的句子。'
        },
        {
            'role': 'user',
            'content': '乞丐在公園散步。'
        }
    ]

    print("AI 正在思考並即時輸出：", end="", flush=True)

    # 透過 options 降低 num_ctx，釋放顯存讓模型完全進入 GPU
    response_stream = ollama.chat(
        model=model_name,
        messages=messages,
        stream=True,
        options={
            'num_ctx': 1024,  # 👈 將原本的 4096 降到 1024，速度會大幅提升
            'temperature': 0.7,
            'top_p': 0.9,
            'num_predict': 80
        }
    )

    for chunk in response_stream:
        print(chunk['message']['content'], end="", flush=True)
    print()

if __name__ == "__main__":
    super_fast_chat()