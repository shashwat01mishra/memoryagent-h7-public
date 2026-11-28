import math
import time
import uuid

import chromadb


SECONDS_PER_DAY = 86400


class MemoryStore:
    def __init__(self, db_path="./chroma_db", collection_name="memoryagent_h7",
                 half_life_days=7, dedup_threshold=0.90, gate_threshold=0.5,
                 top_k=10, prune_floor=0.05, recall_floor=0.1):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.half_life_days = half_life_days
        self.lambda_base = math.log(2) / half_life_days
        self.dedup_threshold = dedup_threshold
        self.gate_threshold = gate_threshold
        self.top_k = top_k
        self.prune_floor = prune_floor
        self.recall_floor = recall_floor

    def _compute_alive(self, h7_score, last_retrieved, reinforcement, now, lambda_base):
        t = (now - last_retrieved) / SECONDS_PER_DAY
        lambda_eff = lambda_base / (1 + reinforcement)
        alive = h7_score * math.exp(-lambda_eff * t)
        return alive

    def store(self, text, embedding, h7_score):
        now = time.time()

        # step 1 — dedup
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["metadatas", "embeddings", "distances"]
        )

        if len(results["ids"][0]) > 0:
            similarity = 1 - results["distances"][0][0]

            if similarity > self.dedup_threshold:
                existing_meta = results["metadatas"][0][0]
                existing_id = results["ids"][0][0]

                existing_alive = self._compute_alive(
                    h7_score=existing_meta["h7_score"],
                    last_retrieved=existing_meta["last_retrieved"],
                    reinforcement=existing_meta["reinforcement"],
                    now=now,
                    lambda_base=self.lambda_base
                )

                newcomer_alive = h7_score  # t=0, no decay yet

                if newcomer_alive > existing_alive:
                    self.collection.delete(ids=[existing_id])
                    # fall through to gate + write
                else:
                    return  # existing wins, stop

        # step 2 — gate
        if h7_score < self.gate_threshold:
            return  # below quality bar, stop

        # step 3 — write
        memory_id = str(uuid.uuid4())

        self.collection.add(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "h7_score": h7_score,
                "reinforcement": 0.0,
                "last_retrieved": now,
                "created_at": now
            }]
        )

        # step 4 — prune (sweep after every successful write)
        self.prune()

    def retrieve(self, query_embedding, top_k=None, recall_floor=None):
        if top_k is None:
            top_k = self.top_k
        if recall_floor is None:
            recall_floor = self.recall_floor

        now = time.time()

        # step 2 — similarity search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas"]
        )

        # step 3 — compute aliveness
        metadatas = results["metadatas"][0]
        documents = results["documents"][0]
        ids = results["ids"][0]

        candidates = []
        for memory_id, doc, meta in zip(ids, documents, metadatas):
            t = (now - meta["last_retrieved"]) / SECONDS_PER_DAY
            alive = self._compute_alive(
                h7_score=meta["h7_score"],
                last_retrieved=meta["last_retrieved"],
                reinforcement=meta["reinforcement"],
                now=now,
                lambda_base=self.lambda_base
            )
            candidates.append({"id": memory_id, "text": doc, "alive": alive, "t": t, "meta": meta})

        # step 4 — decide what to return
        survivors = [c for c in candidates if c["alive"] >= recall_floor]
        survivors.sort(key=lambda c: c["alive"], reverse=True)

        # step 5 — reinforce survivors
        for c in survivors:
            c["meta"]["reinforcement"] = c["meta"]["reinforcement"] + c["t"]
            c["meta"]["last_retrieved"] = now

        # step 6 — persist
        if survivors:
            self.collection.update(
                ids=[c["id"] for c in survivors],
                metadatas=[c["meta"] for c in survivors]
            )

        return survivors

    def prune(self, floor=None):
        if floor is None:
            floor = self.prune_floor

        now = time.time()
        all_memories = self.collection.get(include=["metadatas"])

        ids_to_delete = []

        for memory_id, meta in zip(all_memories["ids"], all_memories["metadatas"]):
            alive = self._compute_alive(
                h7_score=meta["h7_score"],
                last_retrieved=meta["last_retrieved"],
                reinforcement=meta["reinforcement"],
                now=now,
                lambda_base=self.lambda_base
            )

            if alive < floor:
                ids_to_delete.append(memory_id)

        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
