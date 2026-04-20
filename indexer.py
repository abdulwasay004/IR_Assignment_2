"""
indexer.py
Builds the inverted index and computes TF, DF, IDF, and TF-IDF vectors.
Supports saving/loading via pickle.
"""

import os
import math
import pickle
from collections import defaultdict

from preprocessing import load_stopwords, preprocess


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_index(corpus_dir: str, stopwords: set) -> dict:
    """
    Scan every .txt file in corpus_dir, preprocess, and build:
      inverted_index : { term: { doc_id: tf } }
      doc_lengths    : { doc_id: number_of_tokens }
      doc_names      : { doc_id: filename }
      N              : total number of documents
    Returns a single dict bundling all index structures.
    """
    inverted_index = defaultdict(dict)   # term -> {doc_id: tf}
    doc_lengths    = {}                   # doc_id -> token count
    doc_names      = {}                   # doc_id -> filename

    files = sorted(
        [f for f in os.listdir(corpus_dir) if f.endswith(".txt")],
        key=lambda x: int(x.replace("speech_", "").replace(".txt", ""))
    )

    for doc_id, filename in enumerate(files):
        filepath = os.path.join(corpus_dir, filename)
        with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()

        tokens = preprocess(text, stopwords)
        doc_names[doc_id] = filename
        doc_lengths[doc_id] = len(tokens)

        # Count term frequencies for this document
        tf_counts = defaultdict(int)
        for tok in tokens:
            tf_counts[tok] += 1

        for term, tf in tf_counts.items():
            inverted_index[term][doc_id] = tf

    return {
        "inverted_index": dict(inverted_index),
        "doc_lengths":    doc_lengths,
        "doc_names":      doc_names,
        "N":              len(files),
    }


# ---------------------------------------------------------------------------
# TF-IDF computation
# ---------------------------------------------------------------------------

def compute_idf(inverted_index: dict, N: int) -> dict:
    """Compute IDF = log(N / df) for every term."""
    idf = {}
    for term, postings in inverted_index.items():
        df = len(postings)
        idf[term] = math.log(N / df)
    return idf


def compute_tfidf_vectors(inverted_index: dict, idf: dict) -> dict:
    """
    Build sparse TF-IDF document vectors.
    Returns { doc_id: { term: tfidf_weight } }
    """
    doc_vectors = defaultdict(dict)
    for term, postings in inverted_index.items():
        term_idf = idf[term]
        for doc_id, tf in postings.items():
            doc_vectors[doc_id][term] = tf * term_idf
    return dict(doc_vectors)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_index(index_data: dict, tfidf_vectors: dict, idf: dict, filepath: str):
    """Pickle all index structures to disk."""
    payload = {
        "index_data":    index_data,
        "tfidf_vectors": tfidf_vectors,
        "idf":           idf,
    }
    with open(filepath, "wb") as fh:
        pickle.dump(payload, fh)
    print(f"[Index] Saved to '{filepath}'")


def load_index(filepath: str) -> tuple:
    """
    Load index from disk.
    Returns (index_data, tfidf_vectors, idf) or (None, None, None) if missing.
    """
    if not os.path.exists(filepath):
        return None, None, None
    with open(filepath, "rb") as fh:
        payload = pickle.load(fh)
    print(f"[Index] Loaded from '{filepath}'")
    return payload["index_data"], payload["tfidf_vectors"], payload["idf"]


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def get_index(corpus_dir: str, stopwords_path: str, index_path: str) -> tuple:
    """
    Return (index_data, tfidf_vectors, idf), loading from disk if available,
    otherwise building from scratch and saving.
    """
    index_data, tfidf_vectors, idf = load_index(index_path)
    if index_data is not None:
        return index_data, tfidf_vectors, idf

    print("[Index] Building index from corpus …")
    stopwords = load_stopwords(stopwords_path)
    index_data = build_index(corpus_dir, stopwords)
    idf = compute_idf(index_data["inverted_index"], index_data["N"])
    tfidf_vectors = compute_tfidf_vectors(index_data["inverted_index"], idf)
    save_index(index_data, tfidf_vectors, idf, index_path)
    return index_data, tfidf_vectors, idf
