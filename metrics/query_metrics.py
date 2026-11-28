from collections import defaultdict

def average(values: list[float]) -> float:
    """
    Compute average of a list of numeric values. Returns float('nan') if list is empty.
    """
    return sum(values) / len(values) if values else float("nan")

def best_method(scores_map: dict[str, float]) -> str:
    """
    Determine the winning method with the highest score.
    Returns uppercase method name (e.g. 'SENTENCE').
    """
    if not scores_map:
        return "N/A"
    cleaned = {k: v for k, v in scores_map.items() if v is not None and v == v}  # avoid None and NaN
    if not cleaned:
        return "N/A"
    return max(cleaned.items(), key=lambda x: x[1])[0].upper()

def aggregate_by_query_type(all_results: list[dict]) -> dict:
    """
    Aggregate results by query type (e.g. definition, procedure, concept, comparison).
    Returns mapping: query_type -> method_name -> average_score
    """
    scores = defaultdict(lambda: defaultdict(list))
    for row in all_results:
        qtype = row.get("query_type")
        for method, score in row.get("scores", {}).items():
            scores[qtype][method].append(score)
            
    averages = {}
    for qtype, methods_scores in scores.items():
        averages[qtype] = {
            method: round(average(vals), 4)
            for method, vals in methods_scores.items()
        }
    return averages

def aggregate_by_complexity(all_results: list[dict]) -> dict:
    """
    Aggregate results by retrieval complexity (e.g. single, multi).
    Returns mapping: complexity -> method_name -> average_score
    """
    scores = defaultdict(lambda: defaultdict(list))
    for row in all_results:
        complexity = row.get("complexity")
        for method, score in row.get("scores", {}).items():
            scores[complexity][method].append(score)
            
    averages = {}
    for complexity, methods_scores in scores.items():
        averages[complexity] = {
            method: round(average(vals), 4)
            for method, vals in methods_scores.items()
        }
    return averages

def aggregate_query_type_by_complexity(all_results: list[dict]) -> dict:
    """
    Aggregate results by both query type and complexity.
    Returns mapping: (query_type, complexity) -> method_name -> average_score
    """
    scores = defaultdict(lambda: defaultdict(list))
    for row in all_results:
        qtype = row.get("query_type")
        complexity = row.get("complexity")
        key = (qtype, complexity)
        for method, score in row.get("scores", {}).items():
            scores[key][method].append(score)
            
    averages = {}
    for key, methods_scores in scores.items():
        averages[key] = {
            method: round(average(vals), 4)
            for method, vals in methods_scores.items()
        }
    return averages

def rank_frequencies(all_results: list[dict]) -> dict:
    """
    Count the frequency of each unique method ranking configuration.
    E.g. 'SENTENCE > SEMANTIC > RECURSIVE > NAIVE' -> count
    """
    counts = defaultdict(int)
    for row in all_results:
        ranking = row.get("ranking", [])
        if not ranking and "scores" in row:
            ranking = sorted(row["scores"].items(), key=lambda x: x[1], reverse=True)
        ranking_str = " > ".join([method.upper() for method, _ in ranking])
        counts[ranking_str] += 1
    return dict(counts)
