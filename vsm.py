"""
vsm.py
Vector Space Model: query vectorization and cosine similarity ranking.
"""

import math
from preprocessing import preprocess


# ---------------------------------------------------------------------------
# Query vectorization
# ---------------------------------------------------------------------------

def vectorize_query(query: str, stopwords: set, idf: dict) -> dict:
    """
    Preprocess query and build its TF-IDF vector (sparse dict).
    Returns { term: tfidf_weight } — only for terms present in the index.
    """
    tokens = preprocess(query, stopwords)
    if not tokens:
        return {}

    tf_counts: dict[str, int] = {}
    for tok in tokens:
        tf_counts[tok] = tf_counts.get(tok, 0) + 1

    query_vector = {}
    for term, tf in tf_counts.items():
        if term in idf:
            query_vector[term] = tf * idf[term]

    return query_vector


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def _magnitude(vector: dict) -> float:
    """Euclidean magnitude of a sparse vector."""
    return math.sqrt(sum(v * v for v in vector.values()))


def cosine_similarity(query_vec: dict, doc_vec: dict) -> float:
    """
    Compute cosine similarity between two sparse vectors.
    similarity = dot_product / (|query| * |doc|)
    """
    if not query_vec or not doc_vec:
        return 0.0

    # Dot product — iterate over the shorter vector
    dot = sum(query_vec[t] * doc_vec[t] for t in query_vec if t in doc_vec)
    if dot == 0.0:
        return 0.0

    mag_q = _magnitude(query_vec)
    mag_d = _magnitude(doc_vec)

    if mag_q == 0.0 or mag_d == 0.0:
        return 0.0

    return dot / (mag_q * mag_d)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    stopwords: set,
    idf: dict,
    tfidf_vectors: dict,
    doc_names: dict,
    alpha: float = 0.005,
) -> list:
    """
    Process a single query and return ranked results.

    Returns a list of (doc_name, score) tuples sorted by descending score,
    filtered to similarity >= alpha.
    """
    query_vec = vectorize_query(query, stopwords, idf)
    if not query_vec:
        return []

    scores = []
    for doc_id, doc_vec in tfidf_vectors.items():
        sim = cosine_similarity(query_vec, doc_vec)
        if sim >= alpha:
            scores.append((doc_names[doc_id], sim))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores
