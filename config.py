import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FAISS_INDEX_PATH = os.path.join(BASE_DIR, "data", "code_index.faiss")
METADATA_PATH = os.path.join(BASE_DIR, "data", "code_metadata.json")
BM25_INDEX_PATH = os.path.join(BASE_DIR, "data", "bm25_corpus.json")

SBERT_MODEL_NAME = "all-MiniLM-L6-v2"

EMBEDDING_DIM = 384

TOP_K = 5

VECTOR_WEIGHT = 0.6
BM25_WEIGHT = 0.4

HOST = "0.0.0.0"
PORT = 8000
