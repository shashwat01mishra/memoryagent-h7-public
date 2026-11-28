import shutil
import time

from memory_store import MemoryStore

DB_PATH = "./test_chroma_db"
shutil.rmtree(DB_PATH, ignore_errors=True)  # clean slate every run

store = MemoryStore(db_path=DB_PATH, half_life_days=7)

print("=" * 60)
print("TEST 1 — store a good memory (h7=0.82, clears gate)")
print("=" * 60)
messi_vec = [1.0, 0.0, 0.0, 0.0]
store.store(text="I want to be Messi", embedding=messi_vec, h7_score=0.82)

all_now = store.collection.get(include=["metadatas", "documents"])
print(f"Collection size after store: {len(all_now['ids'])}")
for doc, meta in zip(all_now["documents"], all_now["metadatas"]):
    print(f"  text={doc!r}  h7={meta['h7_score']}  reinforcement={meta['reinforcement']}")

print()
print("=" * 60)
print("TEST 2 — store a low-quality memory (h7=0.44, below gate)")
print("=" * 60)
junk_vec = [0.0, 1.0, 0.0, 0.0]
store.store(text="asdkfjaslkdjf random noise", embedding=junk_vec, h7_score=0.44)

all_now = store.collection.get(include=["metadatas"])
print(f"Collection size after rejected store: {len(all_now['ids'])} (should be unchanged, still 1)")

print()
print("=" * 60)
print("TEST 3 — retrieve immediately (t≈0, expect alive ≈ h7_score)")
print("=" * 60)
query_vec = [0.99, 0.01, 0.0, 0.0]  # close to messi_vec
results = store.retrieve(query_embedding=query_vec)
for r in results:
    print(f"  text={r['text']!r}  alive={r['alive']:.6f}  (expected ≈ 0.82)")
    print(f"  reinforcement after this retrieve: {r['meta']['reinforcement']:.6f}  (expected ≈ 0, since t≈0)")

print()
print("=" * 60)
print("TEST 4 — simulate neglect: push last_retrieved back 14 days, recompute")
print("=" * 60)
# directly manipulate metadata to simulate two weeks of silence
messi_id = all_now["ids"][0] if all_now["ids"] else store.collection.get()["ids"][0]
current = store.collection.get(ids=[messi_id], include=["metadatas"])
meta = current["metadatas"][0]
fourteen_days_ago = time.time() - (14 * 86400)
meta["last_retrieved"] = fourteen_days_ago
store.collection.update(ids=[messi_id], metadatas=[meta])

now = time.time()
alive_after_neglect = store._compute_alive(
    h7_score=meta["h7_score"],
    last_retrieved=meta["last_retrieved"],
    reinforcement=meta["reinforcement"],
    now=now,
    lambda_base=store.lambda_base
)
print(f"  h7_score={meta['h7_score']}  reinforcement={meta['reinforcement']:.4f}  days_neglected=14")
print(f"  alive = {alive_after_neglect:.6f}  (should be meaningfully below h7_score={meta['h7_score']})")
print(f"  half-life is {store.half_life_days} days, so ~14 days neglect ≈ 2 half-lives ≈ h7/4")
print(f"  h7/4 = {meta['h7_score']/4:.6f}  <-- compare to alive above")

print()
print("=" * 60)
print("TEST 5 — retrieve the neglected memory: watch reinforcement spike")
print("=" * 60)
results = store.retrieve(query_embedding=query_vec)
for r in results:
    print(f"  alive at retrieval = {r['alive']:.6f}  (this is the DECAYED value used to rank/filter)")
    print(f"  reinforcement after this retrieve = {r['meta']['reinforcement']:.4f}  (should now be ≈14, gap absorbed)")
    print(f"  last_retrieved reset to now = {r['meta']['last_retrieved'] == now or abs(r['meta']['last_retrieved'] - time.time()) < 2}")

print()
print("=" * 60)
print("TEST 6 — dedup: near-duplicate arrives, LOWER h7 than existing alive -> existing should win")
print("=" * 60)
near_dup_vec = [0.98, 0.02, 0.0, 0.0]  # cosine-close to messi_vec
before = store.collection.get(include=["metadatas"])
size_before = len(before["ids"])
store.store(text="It must be nice to be Messi (weak)", embedding=near_dup_vec, h7_score=0.55)
after = store.collection.get(include=["metadatas"])
print(f"  collection size before={size_before} after={len(after['ids'])}")
print(f"  (existing memory was freshly reinforced in test 5, so it's near full strength -- newcomer at 0.55 should lose)")

print()
print("=" * 60)
print("TEST 7 — dedup: near-duplicate arrives, HIGHER h7 than existing -> newcomer should win")
print("=" * 60)
before = store.collection.get(include=["metadatas", "documents"])
store.store(text="I wish I had Messi's career (strong)", embedding=near_dup_vec, h7_score=0.95)
after = store.collection.get(include=["metadatas", "documents"])
print(f"  collection size before={len(before['ids'])} after={len(after['ids'])}")
for doc, meta in zip(after["documents"], after["metadatas"]):
    print(f"  text={doc!r}  h7={meta['h7_score']}  reinforcement={meta['reinforcement']:.4f}")

print()
print("=" * 60)
print("TEST 8 — prune: force a memory below the floor, confirm it gets deleted")
print("=" * 60)
# create a fresh low-but-gate-passing memory, then age it into oblivion
throwaway_vec = [0.0, 0.0, 1.0, 0.0]
store.store(text="throwaway memory", embedding=throwaway_vec, h7_score=0.51)
all_now = store.collection.get(include=["metadatas", "documents"])
throwaway_id = [i for i, d in zip(all_now["ids"], all_now["documents"]) if d == "throwaway memory"][0]
meta = store.collection.get(ids=[throwaway_id], include=["metadatas"])["metadatas"][0]
meta["last_retrieved"] = time.time() - (200 * 86400)  # 200 days of silence
store.collection.update(ids=[throwaway_id], metadatas=[meta])

size_before_prune = len(store.collection.get()["ids"])
store.prune()
size_after_prune = len(store.collection.get()["ids"])
print(f"  size before prune={size_before_prune}  after prune={size_after_prune}  (throwaway should be gone)")
