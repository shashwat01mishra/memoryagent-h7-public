import shutil

from memory_store import MemoryStore

DB_PATH = "./real_h7_test_db"
shutil.rmtree(DB_PATH, ignore_errors=True)

store = MemoryStore(db_path=DB_PATH, half_life_days=7, gate_threshold=0.5)

# Real Stage 1 H7 scores from AI-LABS, CET thermodynamics corpus.
# NOTE: these are partial H7 — only the Query<->Chunks leg is real.
# Chunks<->Response and Query<->Response used simulated fixed responses
# in Stage 1 (the scoping gap Shashwat flagged). Genuine 3-leg H7
# needs Stage 3 (real LLM response in the loop).
real_partial_h7 = {
    "sentence chunker":  0.8422,
    "recursive chunker": 0.8236,
    "naive chunker":     0.8157,
}

# distinct fake vectors so each "chunk" is far from the others -
# we're testing the GATE here, not dedup, so keep them well-separated
vectors = {
    "sentence chunker":  [1.0, 0.0, 0.0, 0.0],
    "recursive chunker": [0.0, 1.0, 0.0, 0.0],
    "naive chunker":     [0.0, 0.0, 1.0, 0.0],
}

print("=" * 60)
print(f"Gate threshold = {store.gate_threshold}")
print("=" * 60)

for chunker_name, h7 in real_partial_h7.items():
    before = len(store.collection.get()["ids"])
    store.store(text=f"chunk from {chunker_name}", embedding=vectors[chunker_name], h7_score=h7)
    after = len(store.collection.get()["ids"])
    outcome = "STORED" if after > before else "REJECTED"
    margin = h7 - store.gate_threshold
    print(f"  {chunker_name:20s}  h7={h7:.4f}  margin_above_gate={margin:+.4f}  -> {outcome}")

print()
print("=" * 60)
print("Finding: all three clear the gate easily.")
print(f"Smallest margin: naive chunker at +{0.8157 - 0.5:.4f} above threshold.")
print("At gate_threshold=0.5, the gate does almost no discriminating work")
print("against real (even partial) H7 -- it only screens out genuinely")
print("bad interactions, not quality differences AMONG real content.")
print("=" * 60)
