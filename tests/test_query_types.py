import sys
from collections import defaultdict

sys.path.append(".")

from h7.pipeline import run_h7_experiment
from h7.embedder import Embedder
from h7.chunkers import (
    naive_chunk,
    sentence_chunk,
    recursive_chunk,
    semantic_chunk,
)



# ── load document ─────────────────────────────────────────────────────
with open("tests/sample.txt", "r", encoding="utf-8") as f:
    text = f.read()


# ── query bank ─────────────────────────────────────────────────────────
# Each entry: (query_type, retrieval_complexity, query_text)
QUERIES = [
    # Definition — single chunk
    ("definition", "single", "What is sensible heat?"),
    ("definition", "single", "What is latent heat?"),
    ("definition", "single", "What does the compressibility factor Z measure?"),
    ("definition", "single", "What is the acentric factor used for?"),
    ("definition", "single", "What is mean heat capacity?"),

    # Procedure — mostly multi-chunk
    ("procedure", "multi",  "What is the iterative procedure for finding final temperature given enthalpy change?"),
    ("procedure", "multi",  "How do you calculate final temperature from enthalpy change using the mean heat capacity relation?"),
    ("procedure", "multi",  "What steps are repeated until the temperature converges in the iterative method?"),
    ("procedure", "single", "How do you determine the updated temperature in the thermodynamic iteration?"),
    ("procedure", "multi",  "How does the procedure use an initial guess, mean heat capacity, and convergence tolerance?"),

    # Concept — mixed
    ("concept", "single", "Why do ideal-gas internal energy, enthalpy, and heat capacities depend only on temperature?"),
    ("concept", "multi",  "Why is enthalpy treated as independent of pressure for ideal gases and for real gases at low pressure?"),
    ("concept", "single", "Why do two intensive properties fix the state of a homogeneous single-component substance?"),
    ("concept", "multi",  "Why are ideal-gas mixtures treated as mole-fraction weighted averages with no interactive energetic effects?"),
    ("concept", "multi",  "Why is sensible heat transfer described by tracing exact integration paths across changing parameters?"),

    # Comparison — mostly multi-chunk
    ("comparison", "single", "How does sensible heat differ from latent heat?"),
    ("comparison", "single", "How does the behavior of an ideal gas differ from a real gas in terms of Z?"),
    ("comparison", "multi",  "How does heat of mixing differ from heat of reaction in the ethylene glycol process?"),
    ("comparison", "multi",  "How does the iterative temperature procedure differ from a direct calculation?"),
    ("comparison", "multi",  "How do state functions like internal energy and enthalpy differ in their dependencies?"),

    # Bonus hard queries
    ("concept",    "multi", "How do the Phase Rule and state functions together explain why temperature and volume determine internal energy?"),
    ("comparison", "multi", "How do sensible heat, latent heat, and heat of reaction appear differently in the ethylene glycol manufacturing sequence?"),
    ("procedure",  "multi", "What is the full step-by-step method for solving final temperature when enthalpy change is known and the mean heat capacity depends on the guessed temperature?"),
    ("definition", "multi", "What do sensible heat, latent heat, and heat of mixing mean in the context of the notes?"),
    ("concept",    "multi", "Why do the notes treat real-gas heat capacity equations as exact only near zero pressure?"),
]


# ── simulated responses per query type ────────────────────────────────
# One response template per type so H7 reflects chunking quality, not response variation.
RESPONSES = {
    "definition": (
        "This term refers to a specific thermodynamic property or quantity "
        "defined in the study of heat transfer and equations of state."
    ),
    "procedure": (
        "The procedure involves an iterative method where an initial guess is "
        "refined using mean heat capacity until the temperature converges within tolerance."
    ),
    "concept": (
        "This follows from the fundamental assumptions of thermodynamics, including "
        "the phase rule, ideal gas behavior, and the temperature-dependence of state functions."
    ),
    "comparison": (
        "These two concepts differ in how they relate to temperature change, phase behavior, "
        "and the conditions under which they apply in thermodynamic systems."
    ),
}


def average(values):
    return sum(values) / len(values) if values else float("nan")


def best_method(avg_map):
    return max(avg_map.items(), key=lambda x: x[1])[0].upper()


# ── run experiment ────────────────────────────────────────────────────
print(f"Running {len(QUERIES)} queries — this will take a moment...\n")

embedder = Embedder()  # initialize once, reuse across all queries

# store: {(query_type, method) -> list of H7 scores}
scores_by_type_method = defaultdict(list)
scores_by_complexity_method = defaultdict(list)

all_results = []

for i, (qtype, complexity, query) in enumerate(QUERIES):
    response = RESPONSES[qtype]

    results = run_h7_experiment(
        text=text,
        query=query,
        response=response,
        embedder=embedder,
        include_semantic=True,
        threshold=0.7,
    )

    row = {
        "query_type": qtype,
        "complexity": complexity,
        "query": query,
        "scores": {},
        "ranking": [],
    }

    for method, data in results.items():
        h7 = data["scores"]["h7_composite"]
        row["scores"][method] = h7
        scores_by_type_method[(qtype, method)].append(h7)
        scores_by_complexity_method[(complexity, method)].append(h7)

    row["ranking"] = sorted(
        row["scores"].items(),
        key=lambda x: x[1],
        reverse=True,
    )

    all_results.append(row)

    print(
        f"[{i+1:02d}/{len(QUERIES)}] {qtype:10s} | {complexity:6s} | "
        f"naive={row['scores'].get('naive', float('nan')):.4f} "
        f"sent={row['scores'].get('sentence', float('nan')):.4f} "
        f"rec={row['scores'].get('recursive', float('nan')):.4f} "
        f"sem={row['scores'].get('semantic', float('nan')):.4f} | "
        f"{query[:55]}..."
    )


# ── summary table 1: avg H7 by query type ─────────────────────────────
print("\n" + "=" * 85)
print("AVG H7 BY QUERY TYPE")
print("=" * 85)
print(f"{'Type':<12} {'Naive':>8} {'Sentence':>10} {'Recursive':>11} {'Semantic':>10}  {'Winner'}")
print("-" * 85)

for qtype in ["definition", "procedure", "concept", "comparison"]:
    avg_n = average(scores_by_type_method[(qtype, "naive")])
    avg_s = average(scores_by_type_method[(qtype, "sentence")])
    avg_r = average(scores_by_type_method[(qtype, "recursive")])
    avg_m = average(scores_by_type_method[(qtype, "semantic")])

    winner = best_method({
        "naive": avg_n,
        "sentence": avg_s,
        "recursive": avg_r,
        "semantic": avg_m,
    })

    print(f"{qtype:<12} {avg_n:>8.4f} {avg_s:>10.4f} {avg_r:>11.4f} {avg_m:>10.4f}  {winner}")


# ── summary table 2: avg H7 by retrieval complexity ──────────────────
print("\n" + "=" * 85)
print("AVG H7 BY RETRIEVAL COMPLEXITY")
print("=" * 85)
print(f"{'Complexity':<12} {'Naive':>8} {'Sentence':>10} {'Recursive':>11} {'Semantic':>10}  {'Winner'}")
print("-" * 85)

for complexity in ["single", "multi"]:
    avg_n = average(scores_by_complexity_method[(complexity, "naive")])
    avg_s = average(scores_by_complexity_method[(complexity, "sentence")])
    avg_r = average(scores_by_complexity_method[(complexity, "recursive")])
    avg_m = average(scores_by_complexity_method[(complexity, "semantic")])

    winner = best_method({
        "naive": avg_n,
        "sentence": avg_s,
        "recursive": avg_r,
        "semantic": avg_m,
    })

    print(f"{complexity:<12} {avg_n:>8.4f} {avg_s:>10.4f} {avg_r:>11.4f} {avg_m:>10.4f}  {winner}")


# ── summary table 3: winner matrix ───────────────────────────────────
print("\n" + "=" * 85)
print("WINNER MATRIX — query type × complexity")
print("=" * 85)
print(f"{'Type':<12} {'Single-chunk winner':<22} {'Multi-chunk winner'}")
print("-" * 85)

for qtype in ["definition", "procedure", "concept", "comparison"]:
    winners = {}

    for complexity in ["single", "multi"]:
        subset_scores = {
            method: [
                r["scores"][method]
                for r in all_results
                if r["query_type"] == qtype
                and r["complexity"] == complexity
                and method in r["scores"]
            ]
            for method in ["naive", "sentence", "recursive", "semantic"]
        }

        averages = {
            method: average(vals)
            for method, vals in subset_scores.items()
            if vals
        }

        winners[complexity] = best_method(averages) if averages else "n/a"

    print(f"{qtype:<12} {winners.get('single', 'n/a'):<22} {winners.get('multi', 'n/a')}")


# ── summary table 4: rank frequencies ────────────────────────────────
print("\n" + "=" * 85)
print("RANK FREQUENCIES")
print("=" * 85)

rank_counts = defaultdict(int)

for row in all_results:
    ranking = " > ".join([method.upper() for method, _ in row["ranking"]])
    rank_counts[ranking] += 1

for ranking, count in sorted(rank_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"{count:>2}  {ranking}")


# ── per-query top method ──────────────────────────────────────────────
print("\n" + "=" * 85)
print("PER-QUERY TOP METHOD")
print("=" * 85)

for i, row in enumerate(all_results, start=1):
    top_method, top_score = row["ranking"][0]
    print(
        f"[{i:02d}] {row['query_type']:<10} | {row['complexity']:<6} | "
        f"top={top_method.upper():<9} {top_score:.4f} | {row['query']}"
    )
# ── outlier inspection ────────────────────────────────────────────────
print("\n" + "=" * 65)
print("OUTLIER INSPECTION — Query 23 (naive wins, shouldn't)")
print("=" * 65)

outlier_query = "What is the full step-by-step method for solving final temperature when enthalpy change is known and the mean heat capacity depends on the guessed temperature?"
outlier_response = RESPONSES["procedure"]

outlier_results = run_h7_experiment(
    text,
    outlier_query,
    outlier_response,
    embedder=embedder,
    include_semantic=True,
    threshold=0.7,
)

for method, data in outlier_results.items():
    print(f"\n── {method.upper()} (H7={data['scores']['h7_composite']}) ──")
    for i, chunk in enumerate(data["top_k_chunks"]):
        print(f"  [{i}] {chunk[:120]}")
# ── chunk count comparison ────────────────────────────────────────────
print("\n" + "=" * 65)
print("CHUNK COUNTS BY METHOD")
print("=" * 65)

n_naive = len(naive_chunk(text))
n_sentence = len(sentence_chunk(text))
n_recursive = len(recursive_chunk(text))
n_semantic05 = len(
    semantic_chunk(
        text,
        embedder,
        threshold=0.5
    )
)
n_semantic07 = len(
    semantic_chunk(
        text,
        embedder,
        threshold=0.7
    )
)

print(f"Naive:          {n_naive}")
print(f"Sentence:       {n_sentence}")
print(f"Recursive:      {n_recursive}")
print(f"Semantic(0.5):  {n_semantic05}")
print(f"Semantic(0.7):  {n_semantic07}")

if n_sentence == n_semantic05:
    print("\n→ Sentence == Semantic at threshold=0.5")
    print("  Semantic chunking behaves identically to sentence chunking.")

if n_sentence == n_semantic07:
    print("\n→ Sentence == Semantic at threshold=0.7")
    print("  Semantic chunking still behaves identically to sentence chunking.")


print("\n" + "=" * 85)
print("DONE")
print("=" * 85)