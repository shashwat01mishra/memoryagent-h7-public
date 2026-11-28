from typing import Union, Optional
from h7.chunkers import sentence_chunk, semantic_chunk

def semantic_compressibility(
    n_semantic_chunks_or_text: Union[int, str],
    n_sentences_or_embedder: Optional[Union[int, any]] = None,
    threshold: float = 0.5
) -> float:
    """
    Compute semantic compressibility (C), defined as the ratio of semantic chunks to total sentences.
    C = N_semantic_chunks / N_sentences
    """
    if isinstance(n_semantic_chunks_or_text, (int, float)):
        n_sem = int(n_semantic_chunks_or_text)
        n_sent = int(n_sentences_or_embedder) if isinstance(n_sentences_or_embedder, (int, float)) else 1
    else:
        # It's text and embedder
        text = n_semantic_chunks_or_text
        embedder = n_sentences_or_embedder
        sentences = sentence_chunk(text)
        n_sent = len(sentences)
        if n_sent == 0:
            return 0.0
        sem_chunks = semantic_chunk(text, embedder, threshold=threshold)
        n_sem = len(sem_chunks)
        
    if n_sent == 0:
        return 0.0
    return round(n_sem / n_sent, 4)

def semantic_compression_ratio(
    n_semantic_chunks_or_text: Union[int, str],
    n_sentences_or_embedder: Optional[Union[int, any]] = None,
    threshold: float = 0.5
) -> float:
    """
    Compute the Schema Compressibility Ratio (SCR), defined as 1 - C.
    SCR = 1 - C
    """
    c = semantic_compressibility(n_semantic_chunks_or_text, n_sentences_or_embedder, threshold)
    return round(1.0 - c, 4)
