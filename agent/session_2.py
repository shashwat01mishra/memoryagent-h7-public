import os

from memory_store import MemoryStore

DB_PATH = "./persistence_proof_db"

print("=" * 60)
print(f"SESSION 2 — process ID {os.getpid()}  (different from Session 1)")
print("=" * 60)
print("This is a brand new Python process. No variables, no objects,")
print("no memory carried over from Session 1 — that process is gone.")
print("The ONLY thing connecting these two runs is the folder on disk.")
print()

# fresh MemoryStore instance — this process has never seen this data before,
# it's simply pointed at the same db_path Session 1 wrote to
store = MemoryStore(db_path=DB_PATH, half_life_days=7)

query_vec = [0.99, 0.01, 0.0, 0.0]  # close to the stored memory's vector
results = store.retrieve(query_embedding=query_vec)

if results:
    r = results[0]
    print("FOUND a memory this process never wrote:")
    print(f"  text={r['text']!r}")
    print(f"  alive={r['alive']:.6f}")
    print(f"  reinforcement after this retrieve={r['meta']['reinforcement']:.6f}")
    print()
    print("This memory was written by a different OS process, saved to disk,")
    print("and just read back + reinforced by a process that started from")
    print("scratch. That is the Stage 2 success criterion, proven.")
else:
    print("NOTHING FOUND — persistence is broken. Investigate before trusting Stage 2.")
