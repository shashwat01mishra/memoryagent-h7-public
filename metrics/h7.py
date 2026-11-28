import numpy as np
from metrics.utils import cosine_similarity
from h7.scorer import h7_score

def compute_qc(query_vec: list[float], chunk_vecs: list[list[float]]) -> float:
    """
    Compute cosine similarity between query vector and the average of top-k chunk vectors.
    """
    if not chunk_vecs:
        return 0.0
    chunk_matrix = np.array(chunk_vecs)
    avg_chunk_vec = chunk_matrix.mean(axis=0).tolist()
    return round(cosine_similarity(query_vec, avg_chunk_vec), 4)

def compute_cr(chunk_vecs: list[list[float]], response_vec: list[float]) -> float:
    """
    Compute cosine similarity between the average of top-k chunk vectors and response vector.
    """
    if not chunk_vecs:
        return 0.0
    chunk_matrix = np.array(chunk_vecs)
    avg_chunk_vec = chunk_matrix.mean(axis=0).tolist()
    return round(cosine_similarity(avg_chunk_vec, response_vec), 4)

def compute_qr(query_vec: list[float], response_vec: list[float]) -> float:
    """
    Compute cosine similarity between query vector and response vector.
    """
    return round(cosine_similarity(query_vec, response_vec), 4)

def compute_h7(
    query_vec: list[float],
    chunk_vecs: list[list[float]],
    response_vec: list[float],
    alpha: float = 1/3,
    beta: float = 1/3,
    gamma: float = 1/3
) -> float:
    """
    Compute the composite H7 score. Wraps existing h7_score from h7.scorer.
    """
    scores = h7_score(query_vec, chunk_vecs, response_vec, alpha, beta, gamma)
    return float(scores["h7_composite"])
