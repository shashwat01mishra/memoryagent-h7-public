## Run 2 — Query Type Experiment (25 queries, CET notes)

### Results

| Type       | Naive  | Sentence | Recursive | Semantic | Winner   |
|------------|--------|----------|-----------|----------|----------|
| Definition | 0.5188 | 0.5397   | 0.5290    | 0.5397   | SENTENCE |
| Procedure  | 0.7438 | 0.7539   | 0.7590    | 0.7556   | RECURSIVE|
| Concept    | 0.5654 | 0.6039   | 0.5815    | 0.6039   | SENTENCE |
| Comparison | 0.5126 | 0.5325   | 0.5298    | 0.5331   | SEMANTIC |

| Complexity | Naive  | Sentence | Recursive | Semantic | Winner   |
|------------|--------|----------|-----------|----------|----------|
| Single     | 0.5527 | 0.5730   | 0.5646    | 0.5715   | SENTENCE |
| Multi      | 0.6055 | 0.6303   | 0.6221    | 0.6322   | SEMANTIC |

### Key findings
- Sentence wins definition and concept — answers localized to precise sentences
- Recursive/semantic wins procedure — sequential arguments span multiple sentences
- Naive almost never wins — broken chunks degrade retrieval consistently
- Q↔R fixed at 0.869 (simulated response) — will vary with real LLM in Stage 3

### Outlier: Query 23 — naive wins a procedure query
Naive chunk [0] accidentally captured steps 1 and 2 together within one
200-char slice. Sentence chunking retrieved the topic sentence but missed
the actual steps. Root cause: terminological false positives — sentence
chunking retrieved the mean heat capacity definition because the query
mentioned "mean heat capacity", not the procedure steps themselves.

### Document heterogeneity metrics (CET notes)
- Local heterogeneity (consecutive distance): 0.5762
- Global heterogeneity (vs centroid): 0.4285
- Max local distance: 0.9176 at sentence 18→19
  (procedure end → ethylene glycol example — hard topic reset)
- SCR at threshold 0.5: 0.71
- Semantic compressibility C: 0.29

---

## Run 3 — Cross-Document Experiment (25 queries, Wikipedia thermodynamics)

### Document profile
- Local heterogeneity: 0.5000
- Global heterogeneity: 0.4131
- SCR at threshold 0.5: 0.53
- Semantic compressibility C: 0.47

### Results

| Type       | Naive  | Sentence | Recursive | Semantic | Winner   |
|------------|--------|----------|-----------|----------|----------|
| Definition | 0.5804 | 0.5947   | 0.5968    | 0.6044   | SEMANTIC |
| Procedure  | 0.5725 | 0.6109   | 0.6065    | 0.5863   | SENTENCE |
| Concept    | 0.5565 | 0.5948   | 0.5794    | 0.5705   | SENTENCE |
| Comparison | 0.5836 | 0.5803   | 0.5879    | 0.6056   | SEMANTIC |

### Delta table: semantic − sentence by query type

| Type       | Δ(CET)  | Δ(Wikipedia) | Direction         |
|------------|---------|--------------|-------------------|
| Definition | +0.0000 | +0.0097      | ↑ semantic gains  |
| Procedure  | +0.0017 | -0.0245      | ↓ semantic loses  |
| Concept    | +0.0000 | -0.0243      | ↓ semantic loses  |
| Comparison | +0.0006 | +0.0253      | ↑ semantic gains  |

### Key finding — F6
Semantic gain = f(SemanticCompressibility, QueryType)
Not a simple function of document heterogeneity alone.
Semantic chunking gains on definition and comparison (distributed answers).
Semantic chunking loses on procedure and concept (localized/sequential answers).
The split maps onto declarative vs procedural memory systems.
