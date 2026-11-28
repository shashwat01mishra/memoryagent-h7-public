import os
import shutil

from memory_store import MemoryStore

DB_PATH = "./persistence_proof_db"
shutil.rmtree(DB_PATH, ignore_errors=True)  # clean slate for this proof only

print("=" * 60)
print(f"SESSION 1 — process ID {os.getpid()}")
print("=" * 60)

store = MemoryStore(db_path=DB_PATH, half_life_days=7)

store.store(
    text="The eDP cable on my Acer Swift Go has a contact issue causing a right-panel color cast",
    embedding=[1.0, 0.0, 0.0, 0.0],
    h7_score=0.86 # Aliveness score 
)

confirm = store.collection.get(include=["metadatas", "documents"])
print(f"Stored {len(confirm['ids'])} memory in this process.")
print(f"  text={confirm['documents'][0]!r}")
print(f"  reinforcement={confirm['metadatas'][0]['reinforcement']}")
print()
print("This process is about to exit. All Python objects — the")
print("MemoryStore instance, self.collection, everything — will be")
print("destroyed. Only what's on disk at ./persistence_proof_db survives.")
