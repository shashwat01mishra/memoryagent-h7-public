import numpy as np
from metrics.utils import cosine_similarity

def local_heterogeneity(vecs: list[list[float]]) -> float:
    """
    Measure local heterogeneity: average cosine distance between consecutive sentence vectors.
    """
    if len(vecs) <= 1:
        return 0.0
    local_distances = [
        1 - cosine_similarity(vecs[i-1], vecs[i])
        for i in range(1, len(vecs))
    ]
    return round(sum(local_distances) / len(local_distances), 4)

def global_heterogeneity(vecs: list[list[float]]) -> float:
    """
    Measure global heterogeneity: average cosine distance of each sentence from the document centroid.
    """
    if not vecs:
        return 0.0
    centroid = np.mean(vecs, axis=0).tolist()
    global_distances = [1 - cosine_similarity(v, centroid) for v in vecs]
    return round(sum(global_distances) / len(global_distances), 4)

def max_distance_pair(sentences: list[str], vecs: list[list[float]]) -> dict:
    """
    Find the adjacent sentence pair with the maximum semantic distance.
    Returns:
        dict with keys: 'distance', 'before', 'after', 'index_before', 'index_after'
    """
    if len(vecs) <= 1 or len(sentences) != len(vecs):
        return {
            "distance": 0.0,
            "before": "",
            "after": "",
            "index_before": -1,
            "index_after": -1
        }
    max_dist = -1.0
    max_i = -1
    for i in range(1, len(vecs)):
        dist = 1 - cosine_similarity(vecs[i-1], vecs[i])
        if dist > max_dist:
            max_dist = dist
            max_i = i
            
    return {
        "distance": round(max_dist, 4),
        "before": sentences[max_i-1],
        "after": sentences[max_i],
        "index_before": max_i - 1,
        "index_after": max_i
    }
