# H7 Validity Note

When a fixed simulated response is used (rather than a real LLM-generated response),
the H7 composite score is partially corrupted:

- **cos(Q, C)** — valid: varies by chunking strategy, reflects retrieval relevance
- **cos(C, R)** — corrupted: R is constant across queries, so this term is nearly the same for all methods
- **cos(Q, R)** — corrupted: both Q and R may vary by query type but R is not grounded in C

The H7 composite therefore approximates **(1/3) × cos(Q,C) + constant**, making it
a diluted but directionally valid proxy for retrieval quality.

**Geometry metrics (Res(valid), SFS, SBR, GeoDist) are fully valid** — they are
computed from chunk embeddings only and are independent of query or response.

This note applies to Section 9 of stage1_geometry_canonical.ipynb (CET Chapter 6 Excerpt).
