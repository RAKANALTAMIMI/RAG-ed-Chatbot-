from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
dim = model.get_sentence_embedding_dimension()

# 2. Initialize FAISS index (L2 similarity)
index = faiss.IndexFlatL2(dim)

# 3. Input text (pretend user pasted ToS)
text = """
Artificial Intelligence is the simulation of human intelligence by machines.
It is used in natural language processing, robotics, and computer vision.
AI models learn from data and improve over time.
"""

# 4. Simple chunking (split by sentences here)
chunks = [c.strip() for c in text.split(".") if c.strip()]

# 5. Embed and add to FAISS
embeddings = model.encode(chunks)
embeddings = np.array(embeddings).astype("float32")
index.add(embeddings)

print(f"Stored {index.ntotal} chunks in FAISS.")


def Embed(text):

    text_Embedgging = model.encode(text)
    text_Embedgging = np.array(text_Embedgging).astype("float32")

    return text_Embedgging



while(True):

    user = input("Ask: ")

    q = model.encode(user)
    q= np.array([q]).astype("float32")

    D, I = index.search(q,1)

    print(chunks[I[0][0]])