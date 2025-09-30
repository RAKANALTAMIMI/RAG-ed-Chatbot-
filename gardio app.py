import requests
import gradio as gr

def chatbot_response(message, history):
    try:
        r = requests.post("http://localhost:1234/v1/completions", json={
            "model": "openai/gpt-oss-20b",
            "prompt": message,
            "max_tokens": 3000,
            "temperature": 0.7
        })
        if r.status_code == 200:
            data = r.json()
            return data["choices"][0]["text"].split("<|message|>")[-1].strip()

        else:
            return f"Error: {r.status_code} - {r.text}"
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.ChatInterface(
    chatbot_response,
    type="messages",
    autofocus=False
)

if __name__ == "__main__":
    demo.launch()
