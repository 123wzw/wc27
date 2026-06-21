import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import re
import json
import sys
import threading
import tempfile
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import config


class RWLock:

    def __init__(self):
        self._read_ready = threading.Condition(threading.RLock())
        self._readers = 0

    def acquire_read(self):
        with self._read_ready:
            self._readers += 1

    def release_read(self):
        with self._read_ready:
            self._readers -= 1
            if self._readers == 0:
                self._read_ready.notify_all()

    def acquire_write(self):
        self._read_ready.acquire()
        while self._readers > 0:
            self._read_ready.wait()

    def release_write(self):
        self._read_ready.release()


QUERY_EXPANSIONS = {
    "main": "main function program entry point start execution",
    "auth": "authentication login user verification security",
    "cache": "caching strategy LRU memory performance optimization",
    "db": "database connection query SQL storage persistence",
    "log": "logger logging error debug info record tracking",
    "val": "validation validate input check regex verify",
    "serv": "server HTTP API endpoint router request handler",
    "util": "utility helper function common reusable",
    "cfg": "configuration settings config parameters options",
    "err": "error exception handling try catch fail",
    "test": "testing test case unit test assert",
    "api": "application programming interface REST endpoint HTTP",
    "user": "user account profile authentication",
    "pass": "password security hash encryption",
    "conn": "connection database network socket",
}


def _tokenize(text):
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+", text)
    return [t for t in tokens if len(t) > 1]


def _expand_short_query(query):
    stripped = query.strip().lower()
    if len(stripped) <= 4 or len(stripped.split()) == 1:
        words = stripped.split()
        expanded_parts = []
        for w in words:
            expanded_parts.append(w)
            if w in QUERY_EXPANSIONS:
                expanded_parts.append(QUERY_EXPANSIONS[w])
        if len(expanded_parts) > len(words):
            return " ".join(expanded_parts)
    return query


def _preprocess_code(snippet):
    content = snippet.get("content", "")
    lang = snippet.get("metadata", {}).get("language", "code")
    return f"{lang} code snippet: {content}"


def _preprocess_query(query):
    expanded = _expand_short_query(query)
    return f"Find relevant code about: {expanded}"


class FaissIndexManager:

    _instance = None
    _init_flag = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if FaissIndexManager._init_flag:
            return
        FaissIndexManager._init_flag = True

        self._rwlock = RWLock()
        self._model = SentenceTransformer(config.SBERT_MODEL_NAME)
        self._metadata = []
        self._index = None
        self._bm25 = None
        self._corpus_tokens = []
        self._load_index()

    def _load_index(self):
        os.makedirs(os.path.dirname(config.FAISS_INDEX_PATH), exist_ok=True)

        faiss_ok = False
        meta_ok = False
        bm25_ok = False

        if os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.METADATA_PATH):
            try:
                with open(config.FAISS_INDEX_PATH, "rb") as f:
                    self._index = faiss.deserialize_index(np.frombuffer(f.read(), dtype=np.uint8))
                faiss_ok = True
                with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)
                meta_ok = True
            except Exception:
                pass

        if os.path.exists(config.BM25_INDEX_PATH):
            try:
                with open(config.BM25_INDEX_PATH, "r", encoding="utf-8") as f:
                    self._corpus_tokens = json.load(f)
                if self._corpus_tokens and faiss_ok:
                    self._bm25 = BM25Okapi(self._corpus_tokens)
                    bm25_ok = True
            except Exception:
                pass

        if not faiss_ok or not meta_ok or not bm25_ok:
            self._index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
            self._metadata = []
            self._corpus_tokens = []
            self._bm25 = None

    def _atomic_write(self, path, data_bytes):
        dir_name = os.path.dirname(path)
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data_bytes)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def _save_index(self):
        index_bytes = faiss.serialize_index(self._index)
        index_np = np.array(index_bytes, dtype=np.uint8).tobytes()
        meta_bytes = json.dumps(self._metadata, ensure_ascii=False, indent=2).encode("utf-8")
        bm25_bytes = json.dumps(self._corpus_tokens, ensure_ascii=False, indent=2).encode("utf-8")

        self._atomic_write(config.FAISS_INDEX_PATH, index_np)
        self._atomic_write(config.METADATA_PATH, meta_bytes)
        self._atomic_write(config.BM25_INDEX_PATH, bm25_bytes)

    def _encode(self, texts):
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.astype(np.float32)

    def _min_max_normalize(self, scores):
        scores = np.array(scores, dtype=np.float64)
        if scores.size == 0:
            return scores
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min < 1e-12:
            return np.full_like(scores, 0.5, dtype=np.float64)
        return (scores - s_min) / (s_max - s_min)

    def ingest(self, code_snippets):
        if not code_snippets:
            return 0

        processed_texts = [_preprocess_code(s) for s in code_snippets]
        new_tokens = [_tokenize(_preprocess_code(s)) for s in code_snippets]
        embeddings = self._encode(processed_texts)

        self._rwlock.acquire_write()
        try:
            start_id = self._index.ntotal
            meta_len = len(self._metadata)
            self._index.add(embeddings)

            for i, snippet in enumerate(code_snippets):
                meta = {
                    "faiss_id": start_id + i,
                    "snippet_id": snippet.get("id", str(meta_len + i)),
                    "content": snippet["content"],
                    "metadata": snippet.get("metadata", {}),
                }
                self._metadata.append(meta)

            self._corpus_tokens.extend(new_tokens)
            if self._corpus_tokens:
                self._bm25 = BM25Okapi(self._corpus_tokens)

            self._save_index()
        finally:
            self._rwlock.release_write()

        return len(code_snippets)

    def search(self, query, top_k=config.TOP_K):
        processed_query = _preprocess_query(query)
        query_embedding = self._encode([processed_query])
        query_tokens = _tokenize(query) + _tokenize(_expand_short_query(query))

        self._rwlock.acquire_read()
        try:
            ntotal = self._index.ntotal
            if ntotal == 0:
                return []

            vec_k = min(max(top_k * 3, 50), ntotal)
            scores, indices = self._index.search(query_embedding, vec_k)

            vec_results = {}
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._metadata):
                    continue
                vec_results[int(idx)] = float(score)

            bm25_results = {}
            if self._bm25 is not None and query_tokens:
                bm25_scores = self._bm25.get_scores(query_tokens)
                for i, s in enumerate(bm25_scores):
                    if s > 0:
                        bm25_results[i] = float(s)

            candidate_ids = set(vec_results.keys()) | set(bm25_results.keys())

            if not candidate_ids:
                return []

            candidate_ids = list(candidate_ids)
            vec_arr = np.array([vec_results.get(i, 0.0) for i in candidate_ids], dtype=np.float64)
            bm25_arr = np.array([bm25_results.get(i, 0.0) for i in candidate_ids], dtype=np.float64)

            vec_norm = self._min_max_normalize(vec_arr)
            bm25_norm = self._min_max_normalize(bm25_arr)

            fused = config.VECTOR_WEIGHT * vec_norm + config.BM25_WEIGHT * bm25_norm

            ranked = sorted(zip(candidate_ids, fused, vec_arr, bm25_arr), key=lambda x: x[1], reverse=True)
            ranked = ranked[:top_k]

            results_meta = []
            for idx, fused_score, vec_score, bm25_score in ranked:
                meta = self._metadata[idx]
                results_meta.append({
                    "snippet_id": meta["snippet_id"],
                    "content": meta["content"],
                    "metadata": meta["metadata"],
                    "score": float(fused_score),
                    "vector_score": float(vec_score),
                    "bm25_score": float(bm25_score),
                })
        finally:
            self._rwlock.release_read()

        return results_meta

    @property
    def total_count(self):
        self._rwlock.acquire_read()
        try:
            return self._index.ntotal
        finally:
            self._rwlock.release_read()

    def get_status(self):
        self._rwlock.acquire_read()
        try:
            ntotal = self._index.ntotal
            try:
                index_bytes = faiss.serialize_index(self._index)
                vector_size_bytes = int(len(np.array(index_bytes, dtype=np.uint8).tobytes()))
            except Exception:
                vector_size_bytes = int(ntotal * config.EMBEDDING_DIM * 4)

            metadata_size = sys.getsizeof(json.dumps(self._metadata, ensure_ascii=False))
            bm25_size = sys.getsizeof(json.dumps(self._corpus_tokens, ensure_ascii=False)) if self._corpus_tokens else 0
            total_size = vector_size_bytes + metadata_size + bm25_size

            def _fmt(n):
                if n >= 1024 * 1024:
                    return f"{n / (1024 * 1024):.2f} MB"
                if n >= 1024:
                    return f"{n / 1024:.2f} KB"
                return f"{n} B"

            return {
                "total_indexed": ntotal,
                "vector_store_size_bytes": vector_size_bytes,
                "vector_store_size_human": _fmt(vector_size_bytes),
                "metadata_size_bytes": metadata_size,
                "metadata_size_human": _fmt(metadata_size),
                "bm25_corpus_size_bytes": bm25_size,
                "bm25_corpus_size_human": _fmt(bm25_size),
                "total_memory_bytes": total_size,
                "total_memory_human": _fmt(total_size),
                "vector_weight": config.VECTOR_WEIGHT,
                "bm25_weight": config.BM25_WEIGHT,
                "embedding_dim": config.EMBEDDING_DIM,
                "model": config.SBERT_MODEL_NAME,
            }
        finally:
            self._rwlock.release_read()
