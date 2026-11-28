import re

_SENTENCE_BOUNDARY_RE = re.compile(
    r'(?<!\w\.\w.)'          # not abbreviations like U.S.A.
    r'(?<![A-Z][a-z]\.)'     # not titles like Mr. Dr.
    r'(?<=\.|\?|!)'          # must end with . ? or !
    r'\s+'                   # followed by whitespace
    r'(?=[A-Z])',            # followed by capital letter
    re.MULTILINE
)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """
    Internal helper to compute start/end character offsets for sentences.
    
    Uses `_SENTENCE_BOUNDARY_RE` to find sentence split boundaries and filters
    out spans that are empty or whitespace-only.
    """
    if not text:
        return []

    spans = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.start()
        # Keep only spans that are not empty/whitespace-only after stripping
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()

    if text[start:].strip():
        spans.append((start, len(text)))

    return spans


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """
    Public helper that returns character start/end spans for each sentence.

    Produces sentence boundaries identical to `sentence_chunk`, but as character offsets.

    Args:
        text (str): The input text.

    Returns:
        list[tuple[int, int]]: A list of character start/end offsets (spans) for sentences.
    """
    return _sentence_spans(text)


def naive_chunk(text: str, chunk_size: int = 200) -> list[str]:
    """
    Split text into chunks based purely on character length without word or sentence boundary awareness.

    Simplest possible chunking — slices the text every `chunk_size` characters.
    Will cut mid-word and mid-sentence. Useful as a baseline to show why naive
    chunking produces low H7 scores.

    Args:
        text (str): The input text to chunk.
        chunk_size (int): The target character length of each chunk.

    Returns:
        list[str]: A list of text chunks.
    """
    text = text.strip()
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def sentence_chunk(text: str) -> list[str]:
    """
    Split text into chunks aligned with sentence boundaries.

    Uses regex to split on sentence-ending punctuation (.!?) while being careful
    not to break on decimals (3.14), abbreviations (e.g., U.S.A.), or ellipses.
    Each sentence becomes its own chunk. Better semantic coherence than naive
    chunking — sentences are the natural unit of meaning.

    Args:
        text (str): The input text to chunk.

    Returns:
        list[str]: A list of sentence-aligned text chunks.
    """
    spans = _sentence_spans(text)
    return [text[start:end].strip() for start, end in spans]


def recursive_chunk(text: str, chunk_size: int = 200, overlap: int = 20) -> list[str]:
    """
    Split text recursively using a hierarchy of separators to keep semantically
    related text together while respecting maximum chunk size and overlap.

    Tries to split on paragraph breaks first, then sentences, then words,
    then characters — stopping at whichever level produces chunks within
    the size limit. Overlap between consecutive chunks helps preserve context
    across boundaries.

    This is the most semantically aware of the three methods and should
    consistently produce the highest H7 scores.

    Args:
        text (str): The input text to chunk.
        chunk_size (int): The maximum character length of each chunk.
        overlap (int): The character overlap between consecutive chunks.

    Returns:
        list[str]: A list of chunks.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        if not text.strip():
            return []

        # If text fits within chunk_size, return as-is
        if len(text) <= chunk_size:
            return [text.strip()]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Last resort: character-level split
            chunks = []
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i:i + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            return chunks

        parts = text.split(sep)

        chunks = []
        current = ""

        for part in parts:
            candidate = (current + sep + part).strip() if current else part.strip()

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                # Save what we have so far
                if current.strip():
                    # If current is still too large, recurse with next separator
                    if len(current) > chunk_size and remaining_seps:
                        chunks.extend(_split(current, remaining_seps))
                    else:
                        chunks.append(current.strip())

                # Start fresh with overlap from end of last chunk
                if chunks and overlap > 0:
                    last_chunk = chunks[-1]
                    overlap_text = last_chunk[-overlap:].strip()
                    # snap to word boundary
                    if ' ' in overlap_text:
                         overlap_text = overlap_text[overlap_text.index(' '):].strip()
                    current = (overlap_text + sep + part.strip()).strip()
                else:
                    current = part.strip()

        # Don't forget the last piece
        if current.strip():
            if len(current) > chunk_size and remaining_seps:
                chunks.extend(_split(current, remaining_seps))
            else:
                chunks.append(current.strip())

        return chunks

    return _split(text.strip(), separators)

def semantic_chunk(text: str, embedder, threshold: float = 0.5) -> list[str]:
    """
    Split text at points where meaning shifts significantly.

    Embeds each sentence, computes cosine similarity between consecutive
    sentences, and splits when similarity drops below threshold. Keeps
    semantically continuous text together regardless of character length.

    This is the only chunking method that uses meaning rather than structure
    to determine boundaries — which is why it should outperform naive,
    sentence, and recursive on queries where the answer spans multiple
    related sentences.

    Args:
        text (str): The input text to chunk.
        embedder: An initialised Embedder instance.
        threshold (float): Similarity below this value triggers a split.
                           Lower = more splits, higher = fewer splits.
                           0.5 is a reasonable default for MiniLM.

    Returns:
        list[str]: A list of semantically coherent chunks.
    """
    from h7.scorer import cosine_similarity

    # first split into sentences using existing sentence chunker
    sentences = sentence_chunk(text)

    if len(sentences) <= 1:
        return sentences

    # embed all sentences at once (efficient — one model call)
    vecs = embedder.embed(sentences)

    chunks = []
    current_sentences = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine_similarity(vecs[i - 1], vecs[i])

        if sim >= threshold:
            # sentences are semantically continuous — keep together
            current_sentences.append(sentences[i])
        else:
            # meaning shift detected — close current chunk, start new one
            chunks.append(' '.join(current_sentences))
            current_sentences = [sentences[i]]

    # don't forget the last group
    if current_sentences:
        chunks.append(' '.join(current_sentences))

    return chunks