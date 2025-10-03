from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import llm

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
dim = model.get_sentence_embedding_dimension()

# (cosine similarity) Vector DB
index = faiss.IndexFlatIP(dim)

# Where the text history resides
memory_texts = []

# System prompt
system_prompt = (
    "You are a concise chatbot. "
    "Always respond in plain English, no tables, no markdown, no code fences. "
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
        query_text: The user's current message
        top_k: How many memories to retrieve
        threshold: Minimum similarity score (0-1, higher = more similar)
    """

    if len(memory_texts) == 0:
        return []
    
    query_emb = embed_text(query_text)
    
    # SIM is a 1-0 number indicating how similar the chunk is
    # indices are the set of indexes where chunks is in the memory_texts
 
    similarities, indices = index.search(query_emb, min( top_k, len( memory_texts ) ) )
    
    relevant_memories = []
    
    for sim, idx in zip(similarities[0], indices[0]):
        if sim >= threshold:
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



def chat_with_hybrid_memory(user_msg, history):
    
    # Retrieve relevant memories
    retrieved_memories = retrieve_relevant_memories(user_msg, 10, 0.1)
    
    
    # Build prompt with history and memories
    prompt = build_prompt_with_context(user_msg, history, retrieved_memories)

    print(retrieved_memories)
    print("\n")
    
    # Get LLM response
    response = llm.call_llm(prompt)
    
    # Store and embed new chats
    memory_chunk = f"User: {user_msg} | Bot: {response}"
    memory_texts.append(memory_chunk)
    index.add(embed_text(memory_chunk))
    
    return response