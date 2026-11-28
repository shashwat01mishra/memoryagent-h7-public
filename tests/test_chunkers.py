import sys
sys.path.append('.')

from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, sentence_spans

with open('tests/sample.txt', 'r') as f:
    text = f.read()

query = "What is the iterative procedure for finding final temperature given enthalpy change?"

print("=== NAIVE ===")
naive = naive_chunk(text, chunk_size=200)
for i, c in enumerate(naive):
    print(f"[{i}] {c}\n")

print("=== SENTENCE ===")
sent = sentence_chunk(text)
spans = sentence_spans(text)
for i, c in enumerate(sent):
    print(f"[{i}] {c}\n")

print("=== RECURSIVE ===")
rec = recursive_chunk(text, chunk_size=200, overlap=20)
for i, c in enumerate(rec):
    print(f"[{i}] ({len(c)} chars) {c}\n")

print(f"Counts — Naive: {len(naive)} | Sentence: {len(sent)} | Recursive: {len(rec)}")

# ── verify sentence_spans vs sentence_chunk ───────────────────────────
print("\n=== VERIFYING SENTENCE SPANS AND BOUNDARIES ===")
assert len(sent) == len(spans), f"Mismatch: {len(sent)} chunks vs {len(spans)} spans"
for i, ((start, end), chunk) in enumerate(zip(spans, sent)):
    sliced = text[start:end].strip()
    assert sliced == chunk, f"Mismatch at index {i}: span ({start}, {end}) gives {sliced!r} but chunk is {chunk!r}"
print("Basic span verification passed!")

# ── check edge cases ──────────────────────────────────────────────────
test_cases = [
    "",
    "   ",
    "Hello world! This is a test.",
    "  Hello! World.  ",
    "A. B. C.",
    "Mr. Smith went to the U.S.A. and then back.",
    "3.14 is a number. So is 2.71.",
    "Hello! \n\n  World."
]

for tc_idx, tc in enumerate(test_cases):
    tc_chunks = sentence_chunk(tc)
    tc_spans = sentence_spans(tc)
    assert len(tc_chunks) == len(tc_spans), f"Edge case {tc_idx} count mismatch: {len(tc_chunks)} chunks vs {len(tc_spans)} spans"
    for i, ((start, end), chunk) in enumerate(zip(tc_spans, tc_chunks)):
        sliced = tc[start:end].strip()
        assert sliced == chunk, f"Edge case {tc_idx} mismatch at index {i}: span ({start}, {end}) gives {sliced!r} but chunk is {chunk!r}"

print("All edge case verifications passed!")