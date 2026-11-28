import numpy as np
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk
from h7.embedder import Embedder
from h7.scorer import cosine_similarity, h7_score


def run_h7_experiment(
    text: str,
    query: str,
    response: str,
    chunk_size: int = 200,
    overlap: int = 20,
    top_k: int = 3,
    embedder: Embedder = None,
    include_semantic: bool = False,
    threshold: float = 0.5
) -> dict:
    """
    Run the H7 chunking experiment by processing the source text with all three
    (or four) chunking methods, embedding the outputs, retrieving top-k chunks
    per method, and evaluating chunking quality using the H7 metric.

    Args:
        text:             source document to chunk
        query:            the query string
        response:         the LLM response string (simulated or real)
        chunk_size:       max characters per chunk (naive and recursive)
        overlap:          character overlap between chunks (recursive only)
        top_k:            number of top chunks to retrieve per method
        embedder:         optional pre-initialised Embedder (creates one if not provided)
        include_semantic: if True, also run semantic chunking (requires embedder)
        threshold:        cosine similarity threshold for semantic split (default 0.5)

    Returns:
        dict mapping method name to H7 scores + metadata
    """
    if embedder is None:
        embedder = Embedder()

    # embed query and response once — shared across all methods
    query_vec    = embedder.embed([query])[0]
    response_vec = embedder.embed([response])[0]

    def _retrieve_top_k(chunks):
        """Embed chunks, rank by cosine similarity to query, return top-k vecs."""
        vecs = embedder.embed(chunks)
        scored = sorted(
            zip(vecs, chunks),
            key=lambda x: cosine_similarity(query_vec, x[0]),
            reverse=True
        )
        top = scored[:top_k]
        return [v for v, _ in top], [c for _, c in top]

    # build methods dict — semantic added separately to avoid dict-literal syntax issues
    methods = {
        "naive":     naive_chunk(text, chunk_size=chunk_size),
        "sentence":  sentence_chunk(text),
        "recursive": recursive_chunk(text, chunk_size=chunk_size, overlap=overlap),
    }

    if include_semantic:
        from h7.chunkers import semantic_chunk
        methods["semantic"] = semantic_chunk(text, embedder, threshold=threshold)

    results = {}

    for method_name, chunks in methods.items():
        top_vecs, top_chunks = _retrieve_top_k(chunks)
        scores = h7_score(query_vec, top_vecs, response_vec)

        results[method_name] = {
            "total_chunks": len(chunks),
            "top_k_chunks": top_chunks,
            "scores":       scores
        }

    return results


def print_experiment_results(results: dict) -> None:
    """Pretty-print the output of run_h7_experiment."""
    print("\n" + "=" * 55)
    print("H7 EXPERIMENT RESULTS")
    print("=" * 55)

    for method, data in results.items():
        s = data["scores"]
        print(f"\n── {method.upper()} ({data['total_chunks']} chunks) ──")
        print(f"  Top chunk: \"{data['top_k_chunks'][0][:75]}...\"")
        print(f"  Query  ↔ Chunks:    {s['qc_similarity']}")
        print(f"  Chunks ↔ Response:  {s['cr_similarity']}")
        print(f"  Query  ↔ Response:  {s['qr_similarity']}")
        print(f"  H7 Composite:       {s['h7_composite']}  ← the number that matters")

    print("\n── RANKING ──")
    ranked = sorted(results.items(), key=lambda x: x[1]["scores"]["h7_composite"], reverse=True)
    for i, (method, data) in enumerate(ranked, 1):
        print(f"  {i}. {method.upper()}: {data['scores']['h7_composite']}")

    print("=" * 55)