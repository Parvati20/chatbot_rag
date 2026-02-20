import os
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from docx import Document

# Load environment variables
load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "meta/llama-3.3-70b-instruct"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

class RAGPipeline:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.text_chunks = []
        self.embeddings = None

    def extract_text(self, file_path, file_type):
        if file_type == "pdf":
            reader = PdfReader(file_path)
            text = " ".join(page.extract_text() or "" for page in reader.pages)
        elif file_type == "docx":
            doc = Document(file_path)
            text = " ".join(para.text for para in doc.paragraphs)
        elif file_type == "txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            raise ValueError("Unsupported file type")
        return text

    def split_text(self, text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i+chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    def embed_chunks(self, chunks):
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        return np.array(embeddings).astype("float32")

    def build_vector_db(self, chunks):
        self.text_chunks = chunks
        self.embeddings = self.embed_chunks(chunks)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

    def retrieve(self, query, top_k=5):
        query_emb = self.embedder.encode([query]).astype("float32")
        D, I = self.index.search(query_emb, top_k)
        return [self.text_chunks[i] for i in I[0] if i < len(self.text_chunks)]

    def nvidia_llm(self, prompt, context):
        import requests
        headers = {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": NVIDIA_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Answer ONLY using the provided context. If the answer is not in the context, say 'Answer not found in uploaded document.'"},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {prompt}"}
            ]
        }
        response = requests.post(f"{NVIDIA_API_URL}/chat/completions", json=data, headers=headers)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"].strip()
        else:
            return f"Error: {response.status_code} - {response.text}"
