import numpy as np


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Measures the angle between them — 1.0 means identical direction,
    0.0 means orthogonal, -1.0 means opposite.
    For text embeddings in practice you'll see values between 0.3 and 0.95.
    """
    a = np.array(vec_a)
    b = np.array(vec_b)

    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)

    if norm == 0:
        return 0.0

    return float(dot / norm)


def h7_score(
    query_vec: list[float],
    chunk_vecs: list[list[float]],
    response_vec: list[float],
    alpha: float = 1/3,
    beta: float = 1/3,
    gamma: float = 1/3
) -> dict:
    """
    Compute the H7 score — three-way cosine similarity between query,
    retrieved chunks, and LLM response.

    H7 Hypothesis: if chunking was effective, the query, the chunks it
    retrieved, and the response it generated should all point in the same
    direction in embedding space. High composite = meaning preserved across
    the full RAG pipeline. No ground truth labels needed.

    Components:
        qc_similarity  → cos(query, chunks)    was retrieval relevant?
        cr_similarity  → cos(chunks, response) did the model use what it retrieved?
        qr_similarity  → cos(query, response)  did the response address the question?

    Args:
        query_vec:    embedding of the query
        chunk_vecs:   embeddings of top-k retrieved chunks (averaged)
        response_vec: embedding of the LLM response
        alpha:        weight for qc_similarity (default equal weighting)
        beta:         weight for cr_similarity
        gamma:        weight for qr_similarity

    Returns:
        dict with qc_similarity, cr_similarity, qr_similarity, h7_composite
    """
    chunk_matrix = np.array(chunk_vecs)
    avg_chunk_vec = chunk_matrix.mean(axis=0).tolist()

    qc = cosine_similarity(query_vec, avg_chunk_vec)
    cr = cosine_similarity(avg_chunk_vec, response_vec)
    qr = cosine_similarity(query_vec, response_vec)

    composite = alpha * qc + beta * cr + gamma * qr

    return {
        "qc_similarity": round(qc, 4),
        "cr_similarity": round(cr, 4),
        "qr_similarity": round(qr, 4),
        "h7_composite":  round(composite, 4)
    }


def document_heterogeneity(text, embedder) -> dict:
    """
    Measure topic variation across a document using two complementary metrics.

    Local heterogeneity: average cosine distance between consecutive sentences.
    Captures how abruptly meaning shifts sentence to sentence.

    Global heterogeneity: average cosine distance of each sentence from the
    document centroid (mean of all sentence embeddings). Captures how spread
    out the topics are across the whole document.

    High local  = text jumps between topics sentence by sentence
    High global = document covers many distinct topics overall
    """
    from h7.chunkers import sentence_chunk

    sentences = sentence_chunk(text)
    vecs = embedder.embed(sentences)

    # local: consecutive sentence distances
    local_distances = [
        1 - cosine_similarity(vecs[i-1], vecs[i])
        for i in range(1, len(vecs))
    ]

    # global: each sentence vs document centroid
    centroid = np.mean(vecs, axis=0).tolist()
    global_distances = [1 - cosine_similarity(v, centroid) for v in vecs]

    return {
        "local_heterogeneity":  round(sum(local_distances) / len(local_distances), 4),
        "global_heterogeneity": round(sum(global_distances) / len(global_distances), 4),
        "max_local_distance":   round(max(local_distances), 4),
        "min_local_distance":   round(min(local_distances), 4),
        "n_sentences":          len(sentences)
    }