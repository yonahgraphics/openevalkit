# Core Concepts

OpenEvalKit is built around a small set of composable abstractions. Understanding these
will help you use the framework effectively.

## The Evaluation Pipeline

The high-level flow looks like this:

```
Dataset (list of Runs)
    │
    ├──► Scorers ──► Scores (deterministic, fast)
    │
    └──► Judges  ──► Judgments (LLM-based, richer)
            │
            └──► Aggregates (summary statistics)
                    │
                    └──► EvaluationResult
```

## Run

A `Run` is the atomic unit of evaluation — one input-output pair from your LLM system.

```python
from openevalkit import Run

run = Run(
    id="1",                             # Unique identifier (required)
    input="What is the capital of France?",  # What was sent to the LLM (required)
    output="Paris",                     # What the LLM returned (required)
    reference="Paris",                  # Ground truth (optional)
    metadata={"user_id": "u123"},       # Any extra context (optional)
    metrics={"latency": 0.5, "cost": 0.001},  # Performance data (optional)
    tags=["geography", "simple"],       # Labels for filtering (optional)
    split="test",                       # Dataset split (optional)
)
```

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Unique identifier. Cannot be empty. |
| `input` | `Any` | The input sent to your LLM system. |
| `output` | `Any` | The LLM's response. |

### Optional Fields

| Field | Type | Description |
|-------|------|-------------|
| `reference` | `Any` | Ground truth / expected answer. Required by some scorers (e.g., `ExactMatch`). |
| `metadata` | `Dict[str, Any]` | Arbitrary context (user IDs, session info, etc.). |
| `metrics` | `Dict[str, float]` | Performance measurements (latency, cost, tokens). Used by performance scorers. |
| `tags` | `List[str]` | Labels for organizing and filtering runs. |
| `split` | `str` | Dataset split identifier (train, test, val). |


## Dataset

A `Dataset` is a collection of `Run` objects. It supports iteration, indexing, and loading
from files.

```python
from openevalkit import Dataset, Run

# From a list of Run objects
dataset = Dataset([
    Run(id="1", input="Q1", output="A1", reference="A1"),
    Run(id="2", input="Q2", output="A2", reference="A2"),
])

# From a list of dicts (auto-converted)
dataset = Dataset([
    {"input": "Q1", "output": "A1"},
    {"input": "Q2", "output": "A2"},
])

# From files
dataset = Dataset.from_jsonl("data.jsonl")
dataset = Dataset.from_csv("data.csv")
```

### File Loading

Both `from_jsonl()` and `from_csv()` support field mapping, so you don't need to rename
your columns:

```python
# JSONL with custom field names
dataset = Dataset.from_jsonl(
    "data.jsonl",
    input_field="question",       # Maps "question" → Run.input
    output_field="answer",        # Maps "answer" → Run.output
    reference_field="expected",   # Maps "expected" → Run.reference
    id_field="uuid",              # Maps "uuid" → Run.id (auto-generated if None)
    metadata_fields=["user_id"],  # Extract specific fields as metadata
    metrics_fields=["latency"],   # Extract specific fields as metrics
)

# CSV with custom column names
dataset = Dataset.from_csv(
    "data.csv",
    input_col="question",
    output_col="answer",
    reference_col="expected",
    metadata_cols=["user_id"],
    metrics_cols=["latency"],
)
```

### Auto-Metadata Extraction

When loading from JSONL, if you don't specify `metadata_fields`, **all extra fields** are
automatically captured as metadata:

```json
{"input": "Q", "output": "A", "user_id": "u1", "session": "s1"}
```

In this case `user_id` and `session` both end up in `run.metadata` automatically.


## Score

A `Score` is the result of applying a **scorer** to a single run.

```python
from openevalkit import Score

score = Score(
    value=True,                          # The score (float, int, bool, or str)
    reason="Exact match",                # Human-readable explanation
    metadata={"output_length": 5},       # Extra context
    timestamp=1717000000.0,              # When computed (auto-set)
)
```

Scores are simple by design. The `value` can be:

- **`bool`** — for pass/fail checks (`ExactMatch`, `JSONValid`, `ContainsKeywords`)
- **`float`** — for numeric measurements (`Latency`, `Cost`, `TokenCount`)
- **`int`** or **`str`** — for other scoring scenarios


## Judgment

A `Judgment` is the result of applying a **judge** to a single run. It's richer than a
`Score` because it contains per-criterion breakdowns.

```python
from openevalkit import Judgment

judgment = Judgment(
    score=0.85,                          # Overall score (computed by framework)
    criteria_scores={                    # Per-criterion scores (from LLM)
        "helpfulness": 0.9,
        "clarity": 0.8,
    },
    criteria_explanations={              # Per-criterion explanations (from LLM)
        "helpfulness": "Provides actionable advice",
        "clarity": "Clear but minor grammar issues",
    },
    explanation="Good response overall",  # Overall summary (from LLM)
    criteria_confidences={               # Per-criterion confidence (from LLM)
        "helpfulness": 0.95,
        "clarity": 0.85,
    },
    confidence=0.90,                     # Overall confidence (computed by framework)
    metadata={"model": "gpt-4o"},        # Extra context
)
```

### Key Design Decision: Framework vs. LLM Responsibility

The LLM provides **per-criterion** scores, explanations, and confidences. The
**framework** computes the overall score and overall confidence using the rubric's
weights. This separation prevents the LLM from conflating criteria or applying weights
inconsistently.


## EvaluationResult

The `EvaluationResult` is what `evaluate()` returns. It contains everything.

```python
results = evaluate(dataset, scorers=[ExactMatch()], judges=[judge])

# Aggregated metrics (the most common thing you'll use)
results.aggregates
# {'exact_match': 0.85, 'llm_judge_gpt-4o_overall_mean': 0.78, ...}

# Per-run scores (list of Score objects, one per run)
results.scores["exact_match"]
# [Score(value=True, ...), Score(value=False, ...), ...]

# Per-run judgments (list of Judgment objects, one per run)
results.judgments["llm_judge_gpt-4o"]
# [Judgment(score=0.9, ...), Judgment(score=0.7, ...), ...]

# Any runs that failed
results.failed_runs
# [(run_id, evaluator_name, exception), ...]

# Evaluation metadata
results.metadata
# {'duration': 12.5, 'num_runs': 100, 'concurrency': 10, ...}

# Human-readable summary
print(results.summary())
```

### Aggregation Rules

Scores and judgments are aggregated differently based on their type:

| Score Type | Aggregation | Example |
|------------|-------------|---------|
| `bool` | Accuracy (% True) | `{'exact_match': 0.85}` |
| `float` / `int` | Mean, median, std | `{'latency_mean': 0.45, 'latency_median': 0.40, 'latency_std': 0.12}` |
| Other | Count | `{'custom_count': 100}` |

Judgments always produce per-criterion and overall mean/median:

```python
{
    'helpfulness_mean': 0.85,
    'helpfulness_median': 0.87,
    'clarity_mean': 0.78,
    'clarity_median': 0.80,
    'overall_mean': 0.815,
    'overall_median': 0.835,
}
```


## EvalConfig

Configuration for the evaluation run. See {doc}`configuration` for all options.

```python
from openevalkit import EvalConfig

config = EvalConfig(
    concurrency=10,        # Parallel runs
    timeout=30.0,          # Timeout per run (seconds)
    seed=42,               # Reproducibility
    cache_enabled=True,    # Smart caching
    verbose=True,          # Detailed output
    progress_bar=True,     # tqdm progress bar
)

results = evaluate(dataset, judges=[judge], config=config)
```