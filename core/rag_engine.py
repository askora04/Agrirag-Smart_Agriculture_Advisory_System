import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

class RAGEngine:
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", embedding_name="all-MiniLM-L6-v2"):
        print("Initializing RAG Engine...")
        self.embed_model = SentenceTransformer(embedding_name)
        
        # SLM Initialization
        print(f"Loading SLM: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.slm = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype="auto", 
        )
        self.chat_pipeline = pipeline(
            "text-generation", 
            model=self.slm, 
            tokenizer=self.tokenizer,
            max_new_tokens=150,
        )
        
        self.index = None
        self.documents = []
        self._build_index()

    def _build_index(self):
        kb_path = "knowledge_base/agri_knowledge.txt"
        if not os.path.exists(kb_path):
            print("Knowledge base not found.")
            return

        with open(kb_path, "r") as f:
            content = f.read()
            # Split by double newline or specific markers
            self.documents = [d.strip() for d in content.split("\n\n") if d.strip()]

        if not self.documents:
            return

        print(f"Indexing {len(self.documents)} documents...")
        embeddings = self.embed_model.encode(self.documents)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings).astype('float32'))

    def retrieve(self, query, top_k=2):
        if self.index is None:
            return []
        query_vec = self.embed_model.encode([query]).astype('float32')
        distances, indices = self.index.search(query_vec, top_k)
        return [self.documents[i] for i in indices[0]]

    def query(self, user_input):
        context_docs = self.retrieve(user_input)
        context_text = "\n".join(context_docs)
        
        prompt = f"<|system|>\nYou are a smart farming assistant. Use the following context to answer the user's question accurately.\nContext:\n{context_text}</s>\n<|user|>\n{user_input}</s>\n<|assistant|>\n"
        
        outputs = self.chat_pipeline(prompt)
        response = outputs[0]['generated_text']
        
        # Extract only the assistant's part
        if "<|assistant|>\n" in response:
            return response.split("<|assistant|>\n")[-1].strip()
        return response

if __name__ == "__main__":
    engine = RAGEngine()
    result = engine.query("How do I grow rice?")
    print(f"Response: {result}")
