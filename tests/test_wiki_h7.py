import sys
sys.path.append('.')

from h7.pipeline import run_h7_experiment
from h7.embedder import Embedder
from collections import defaultdict

# ── load document ─────────────────────────────────────────────────────
with open('tests/wiki_thermo.txt', 'r') as f:
    text = f.read()

# ── query bank ───────────────────────────────────────────────────────
QUERIES = [
    # Definition — single chunk
    ("definition", "single", "What does the first law of thermodynamics state?"),
    ("definition", "single", "What does the second law of thermodynamics state?"),
    ("definition", "single", "What does the third law of thermodynamics state?"),
    ("definition", "single", "What is a thermodynamic system?"),
    ("definition", "single", "What is absolute zero?"),

    # Procedure — mostly multi-chunk
    ("procedure", "multi",  "How does a system reach thermodynamic equilibrium starting from inhomogeneous conditions?"),
    ("procedure", "multi",  "What happens to internal energy when two isolated systems separated by an impermeable wall are combined?"),
    ("procedure", "single", "How is an isentropic process defined and what conditions must it satisfy?"),
    ("procedure", "multi",  "How do constraints affect entropy as a system moves toward equilibrium?"),
    ("procedure", "multi",  "What distinguishes a reversible process from an irreversible one in terms of intermediate states?"),

    # Concept — mixed
    ("concept", "single", "Why does internal energy not depend on the path by which a system arrived at its state?"),
    ("concept", "multi",  "Why does entropy increase when internal constraints are removed from an isolated system?"),
    ("concept", "single", "Why is it impossible to reach absolute zero by any finite number of processes?"),
    ("concept", "multi",  "Why are systems in thermodynamic equilibrium simpler to analyse than systems not in equilibrium?"),
    ("concept", "multi",  "Why does the first law imply that perpetual motion machines of the first kind are impossible?"),

    # Comparison — mixed
    ("comparison", "single", "How does an open system differ from a closed system in terms of what crosses its boundary?"),
    ("comparison", "multi",  "How does the first law differ from the second law in what they say about energy and entropy?"),
    ("comparison", "single", "How does an adiabatic process differ from an isothermal process?"),
    ("comparison", "multi",  "How does a closed system differ from an isolated system in terms of allowed energy transfers?"),
    ("comparison", "multi",  "How do intensive variables differ from extensive variables in describing thermodynamic state?"),

    # Bonus hard queries
    ("concept",    "multi", "How do the first and second laws together constrain what kinds of energy transformations are possible in an isolated system?"),
    ("comparison", "multi", "How do the three laws of thermodynamics differ in what they say about energy, entropy, and absolute zero?"),
    ("procedure",  "multi", "What is the full sequence of changes that occur when an isolated system with internal constraints moves from non-equilibrium to thermodynamic equilibrium?"),
    ("definition", "multi", "What do the terms open system, closed system, and isolated system mean and how are they distinguished?"),
    ("concept",    "multi", "Why does thermodynamics treat equilibrium states as simpler than non-equilibrium states, and what assumptions does this require about processes?"),
]

# ── simulated responses per query type ───────────────────────────────
RESPONSES = {
    "definition": "This term refers to a specific thermodynamic concept, law, or quantity defined in the study of energy, entropy, and system boundaries.",
    "procedure":  "The process involves a sequence of thermodynamic changes where constraints are modified, entropy evolves, and the system moves toward a new equilibrium state.",
    "concept":    "This follows from the fundamental laws of thermodynamics and the behavior of entropy, energy, and state functions under idealized conditions.",
    "comparison": "These two concepts differ in how they relate to energy transfer, entropy change, system boundaries, or the conditions under which thermodynamic processes occur.",
}

# ── run experiment ────────────────────────────────────────────────────
print("Running 25 queries on Wikipedia thermodynamics — this will take a moment...\n")

embedder = Embedder()

scores_by_type_method       = defaultdict(list)
scores_by_complexity_method = defaultdict(list)
all_results                 = []

for i, (qtype, complexity, query) in enumerate(QUERIES):
    response = RESPONSES[qtype]
    results  = run_h7_experiment(
        text, query, response,
        embedder=embedder,
        include_semantic=True,
        threshold=0.5
    )

    row = {
        "query_type": qtype,
        "complexity": complexity,
        "query":      query,
        "scores":     {}
    }

    for method, data in results.items():
        h7 = data["scores"]["h7_composite"]
        row["scores"][method] = h7
        scores_by_type_method[(qtype, method)].append(h7)
        scores_by_complexity_method[(complexity, method)].append(h7)

    all_results.append(row)
    print(
        f"[{i+1:02d}/25] {qtype:10s} | {complexity:6s} | "
        f"naive={row['scores']['naive']:.4f} "
        f"sent={row['scores']['sentence']:.4f} "
        f"rec={row['scores']['recursive']:.4f} "
        f"sem={row['scores']['semantic']:.4f} | "
        f"{query[:55]}..."
    )

# ── summary table 1: avg H7 by query type ────────────────────────────
print("\n" + "=" * 85)
print("AVG H7 BY QUERY TYPE — WIKIPEDIA")
print("=" * 85)
print(f"{'Type':<12} {'Naive':>8} {'Sentence':>10} {'Recursive':>11} {'Semantic':>10}  {'Winner'}")
print("-" * 85)

for qtype in ["definition", "procedure", "concept", "comparison"]:
    n = scores_by_type_method[(qtype, "naive")]
    s = scores_by_type_method[(qtype, "sentence")]
    r = scores_by_type_method[(qtype, "recursive")]
    m = scores_by_type_method[(qtype, "semantic")]

    avg_n = sum(n) / len(n)
    avg_s = sum(s) / len(s)
    avg_r = sum(r) / len(r)
    avg_m = sum(m) / len(m)

    winner = max(
        [("naive", avg_n), ("sentence", avg_s), ("recursive", avg_r), ("semantic", avg_m)],
        key=lambda x: x[1]
    )[0]
    print(f"{qtype:<12} {avg_n:>8.4f} {avg_s:>10.4f} {avg_r:>11.4f} {avg_m:>10.4f}  {winner.upper()}")

# ── summary table 2: avg H7 by retrieval complexity ──────────────────
print("\n" + "=" * 85)
print("AVG H7 BY RETRIEVAL COMPLEXITY — WIKIPEDIA")
print("=" * 85)
print(f"{'Complexity':<12} {'Naive':>8} {'Sentence':>10} {'Recursive':>11} {'Semantic':>10}  {'Winner'}")
print("-" * 85)

for complexity in ["single", "multi"]:
    n = scores_by_complexity_method[(complexity, "naive")]
    s = scores_by_complexity_method[(complexity, "sentence")]
    r = scores_by_complexity_method[(complexity, "recursive")]
    m = scores_by_complexity_method[(complexity, "semantic")]

    avg_n = sum(n) / len(n)
    avg_s = sum(s) / len(s)
    avg_r = sum(r) / len(r)
    avg_m = sum(m) / len(m)

    winner = max(
        [("naive", avg_n), ("sentence", avg_s), ("recursive", avg_r), ("semantic", avg_m)],
        key=lambda x: x[1]
    )[0]
    print(f"{complexity:<12} {avg_n:>8.4f} {avg_s:>10.4f} {avg_r:>11.4f} {avg_m:>10.4f}  {winner.upper()}")

# ── summary table 3: winner matrix ───────────────────────────────────
print("\n" + "=" * 85)
print("WINNER MATRIX — query type × complexity — WIKIPEDIA")
print("=" * 85)
print(f"{'Type':<12} {'Single-chunk winner':<25} {'Multi-chunk winner'}")
print("-" * 85)

for qtype in ["definition", "procedure", "concept", "comparison"]:
    winners = {}
    for complexity in ["single", "multi"]:
        subset_n = [r["scores"]["naive"]     for r in all_results if r["query_type"] == qtype and r["complexity"] == complexity]
        subset_s = [r["scores"]["sentence"]  for r in all_results if r["query_type"] == qtype and r["complexity"] == complexity]
        subset_r = [r["scores"]["recursive"] for r in all_results if r["query_type"] == qtype and r["complexity"] == complexity]
        subset_m = [r["scores"]["semantic"]  for r in all_results if r["query_type"] == qtype and r["complexity"] == complexity]

        if not subset_n:
            winners[complexity] = "n/a"
            continue

        avg_n = sum(subset_n) / len(subset_n)
        avg_s = sum(subset_s) / len(subset_s)
        avg_r = sum(subset_r) / len(subset_r)
        avg_m = sum(subset_m) / len(subset_m)

        winners[complexity] = max(
            [("naive", avg_n), ("sentence", avg_s), ("recursive", avg_r), ("semantic", avg_m)],
            key=lambda x: x[1]
        )[0].upper()

    print(f"{qtype:<12} {winners.get('single', 'n/a'):<25} {winners.get('multi', 'n/a')}")

# ── per-query top method ──────────────────────────────────────────────
print("\n" + "=" * 85)
print("PER-QUERY TOP METHOD — WIKIPEDIA")
print("=" * 85)

for i, row in enumerate(all_results, 1):
    scores = row["scores"]
    top_method = max(scores, key=scores.get)
    top_score  = scores[top_method]
    print(f"[{i:02d}] {row['query_type']:10s} | {row['complexity']:6s} | top={top_method.upper():<10} {top_score:.4f} | {row['query'][:60]}")

# ── delta table: semantic - sentence, wikipedia vs CET ───────────────
print("\n" + "=" * 65)
print("DELTA: SEMANTIC − SENTENCE BY QUERY TYPE")
print("H_SCR prediction: higher C → larger semantic advantage")
print("CET C=0.29 (SCR=0.71) | Wikipedia C=0.47 (SCR=0.53)")
print("=" * 65)
print(f"{'Type':<12} {'Δ(CET)':>10} {'Δ(Wikipedia)':>14}  {'Direction'}")
print("-" * 65)

cet_deltas = {
    "definition": 0.5397 - 0.5397,   # 0.0000
    "procedure":  0.7556 - 0.7539,   # 0.0017
    "concept":    0.6039 - 0.6039,   # 0.0000
    "comparison": 0.5331 - 0.5325,   # 0.0006
}

for qtype in ["definition", "procedure", "concept", "comparison"]:
    subset    = [r for r in all_results if r["query_type"] == qtype]
    wiki_sem  = sum(r["scores"]["semantic"]  for r in subset) / len(subset)
    wiki_sent = sum(r["scores"]["sentence"]  for r in subset) / len(subset)
    wiki_delta = wiki_sem - wiki_sent
    cet_delta  = cet_deltas[qtype]
    direction  = (
        "↑ semantic gains" if wiki_delta > cet_delta + 0.005
        else "↓ semantic loses" if wiki_delta < cet_delta - 0.005
        else "≈ same"
    )
    print(f"{qtype:<12} {cet_delta:>+10.4f} {wiki_delta:>+14.4f}  {direction}")

print("\n" + "=" * 65)
