from core.ml_engine import MLEngine
from core.rag_engine import RAGEngine
import os

def test_ml():
    print("Testing ML Engine...")
    engine = MLEngine()
    test_data = {
        'N': 90, 'P': 42, 'K': 43, 
        'temperature': 20.8, 'humidity': 82, 
        'ph': 6.5, 'rainfall': 202.9
    }
    pred = engine.predict(test_data)
    print(f"Prediction: {pred}")
    assert pred == 'rice'

def test_rag():
    print("Testing RAG Engine (This will download models if not present)...")
    engine = RAGEngine()
    response = engine.query("How do I grow rice?")
    print(f"RAG Response: {response}")
    assert len(response) > 0

if __name__ == "__main__":
    test_ml()
    # test_rag() # Uncomment to test RAG (may take time to download)
    print("ML Test Passed. RAG ready for pre-download.")
