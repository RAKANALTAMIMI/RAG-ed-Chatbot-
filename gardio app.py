import gradio as gr
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests

# embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
dim = model.get_sentence_embedding_dimension()

# vector DB
index = faiss.IndexFlatL2(dim)

# Store mapping: index -> text (Q + A pairs)
memory_texts = []

system_prompt = (
    "You are a concise chatbot. "
    "Always respond in plain English, no Chinese, no tables, no markdown, no code fences. "
    "Keep it short (1–3 sentences). "
    "Do not explain your reasoning. "
    "Respond like a friendly assistant in a terminal."
)


def Embed(text):
    emb = model.encode(text)
    emb = np.array(emb).astype("float32").reshape(1, -1)  # must be 2D
    return emb


def chatbot_response(message):
    try:
        r = requests.post("http://localhost:1234/v1/completions", json={
            "model": "openai/gpt-oss-20b",
            "prompt": f"{system_prompt}\nUser: {message}\nBot:",
            "max_tokens": 300,
            "temperature": 0.7
        })
        if r.status_code == 200:
            data = r.json()
            return data["choices"][0]["text"].split("<|message|>")[-1].strip()
        else:
            return f"Error: {r.status_code} - {r.text}"
    except Exception as e:
        return f"Error: {str(e)}"


def chat_with_memory(user, history):
    q = Embed(user)

    if len(memory_texts) > 0:
        D, I = index.search(q, 1)
        retrieved_text = memory_texts[I[0][0]]
        augmented_prompt = f"User: {user}\nRelevant Memory: {retrieved_text}\nAnswer:"
        print(retrieved_text)
    else:
        augmented_prompt = user

    # LLM response
    response = chatbot_response(augmented_prompt)

    # Save memory
    memory_chunk = f"User: {user}\nBot: {response}"
    memory_texts.append(memory_chunk)
    index.add(Embed(memory_chunk))

    return response


# Gradio interface
demo = gr.ChatInterface(
    fn=chat_with_memory,
    type="messages",
    title="Concise Memory Chatbot",
    description="A chatbot with FAISS-powered memory that stays concise."
)

if __name__ == "__main__":
    demo.launch()
