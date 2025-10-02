import gradio as gr
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests

# ===== INITIALIZATION =====
# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
dim = model.get_sentence_embedding_dimension()

# IMPROVEMENT: Use IndexFlatIP (cosine similarity) instead of L2 distance
# Cosine similarity works better for sentence embeddings
index = faiss.IndexFlatIP(dim)

# Store mapping: index -> text (for long-term memory)
memory_texts = []

# System prompt
system_prompt = (
    "You are a concise chatbot. "
    "Always respond in plain English, no Chinese, no tables, no markdown, no code fences. "
    "Keep it short (1–3 sentences). "
    "Do not explain your reasoning. "
    "Respond like a friendly assistant in a terminal."
)


def embed_text(text):

    emb = model.encode(text)
    emb = np.array(emb).astype("float32").reshape(1, -1)
    emb = emb / np.linalg.norm(emb)
    return emb


def retrieve_relevant_memories(query_text, top_k, threshold):
    """    
    Args:
        query_text: The user's current message
        top_k: How many memories to retrieve
        threshold: Minimum similarity score (0-1, higher = more similar)
    """

    if len(memory_texts) == 0:
        return []
    
    query_emb = embed_text(query_text)
    
    # Search for top_k most similar memories
    # IMPROVEMENT: Get multiple memories instead of just 1
    similarities, indices = index.search(query_emb, min( top_k, len( memory_texts ) ) )
    
    relevant_memories = []
    
    for sim, idx in zip(similarities[0], indices[0]):
        if sim >= 0:
            relevant_memories.append(memory_texts[idx])
    
    return relevant_memories


def build_prompt_with_context(user_msg, history, retrieved_memories):
    """
    Build prompt with:
    1. System prompt
    2. Retrieved long-term memories (if any)
    3. Current user message
    """
    prompt = system_prompt + "\n\n"
    
    if retrieved_memories:
        prompt += "=== Relevant Context ===\n"
        for mem in retrieved_memories:
            prompt += f"{mem}\n"
        prompt += "\n"
    
        
    # Current message
    prompt += f"User: {user_msg}\nBot:"
    
    return prompt


def call_llm(prompt):
    """
    Call the local LLM server
    """
    try:
        r = requests.post(
            "http://localhost:1234/v1/completions",
            json={
                "model": "openai/gpt-oss-20b",
                "prompt": prompt,
                "max_tokens": 300,
                "temperature": 0.7
            },
            timeout=30
        )
        
        if r.status_code == 200:
            data = r.json()
            response = data["choices"][0]["text"].strip()
            response = response.split("<|message|>")[-1].strip()
            return response
        else:
            return f"Error: {r.status_code} - {r.text}"
    
    except Exception as e:
        return f"Error: {str(e)}"


def chat_with_hybrid_memory(user_msg, history):
    """
    Main chat function with hybrid memory:
    - Short-term: Recent conversation history from Gradio
    - Long-term: FAISS semantic search for old relevant facts
    """
    
    # Retrieve relevant memories from long-term storage
    retrieved_memories = retrieve_relevant_memories(user_msg, 10, 0.7)
    
    
    # Build prompt with history and memories
    prompt = build_prompt_with_context(user_msg, history, retrieved_memories)

    print(prompt)
    
    # Get LLM response
    response = call_llm(prompt)
    
    # Store in long-term memory
    memory_chunk = f"User: {user_msg} | Bot: {response}"
    memory_texts.append(memory_chunk)
    index.add(embed_text(memory_chunk))
    
    return response


# ===== GRADIO INTERFACE =====
demo = gr.ChatInterface(
    fn=chat_with_hybrid_memory,
    type="messages",
    title="Memory Chatbot",
    description="Chatbot with FAISS-powered long-term memory and conversation history"
)

if __name__ == "__main__":
    demo.launch()