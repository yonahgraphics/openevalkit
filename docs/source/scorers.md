# Scorers

Scorers are deterministic functions that evaluate a single `Run` and return a `Score`.
They are fast, require no API calls, and are ideal for checking structural properties
of your LLM outputs.

## Built-in Scorers

### ExactMatch

Checks if the output exactly matches the reference. Case-sensitive string comparison.

```python
from openevalkit.scorers import ExactMatch

scorer = ExactMatch()
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Example:**

```python
from openevalkit import Run

run = Run(id="1", input="2+2", output="4", reference="4")
score = scorer.score(run)
# Score(value=True, reason="Match")

run2 = Run(id="2", input="2+2", output="four", reference="4")
score2 = scorer.score(run2)
# Score(value=False, reason="No match")
```


### RegexMatch

Checks if the output matches a regular expression pattern.

```python
from openevalkit.scorers import RegexMatch

# Check if output contains a ticket number
scorer = RegexMatch(pattern=r'TICKET-\d+')

# Case-insensitive matching
import re
scorer = RegexMatch(pattern=r'error|warning', flags=re.IGNORECASE)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Parameters:**

- `pattern` (`str`) — Regular expression pattern.
- `flags` (`int`) — Regex flags (e.g., `re.IGNORECASE`). Default: `0`.


### JSONValid

Validates that the output is parseable JSON.

```python
from openevalkit.scorers import JSONValid

scorer = JSONValid()
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Example:**

```python
run = Run(id="1", input="format as JSON", output='{"status": "ok"}')
score = scorer.score(run)
# Score(value=True, reason="Valid JSON", metadata={"type": "dict"})

run2 = Run(id="2", input="format as JSON", output="not json at all")
score2 = scorer.score(run2)
# Score(value=False, reason="Invalid JSON: ...")
```


### ContainsKeywords

Checks if the output contains all required keywords.

```python
from openevalkit.scorers import ContainsKeywords

# All keywords must be present
scorer = ContainsKeywords(
    keywords=["python", "programming"],
    ignore_case=True
)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Parameters:**

- `keywords` (`List[str]`) — Keywords to check for. All must be present for a True score.
- `ignore_case` (`bool`) — Case-insensitive matching. Default: `False`.

The score metadata includes which keywords were found and which were missing:

```python
score = scorer.score(run)
score.metadata["found"]    # ["python", "programming"]
score.metadata["missing"]  # []
```


### Latency

Extracts response latency from `run.metrics`.

```python
from openevalkit.scorers import Latency

scorer = Latency()
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Requires metrics | Yes (`run.metrics["latency"]`) |
| Score type | `float` |
| Aggregation | Mean, median, std |

**Example:**

```python
run = Run(id="1", input="Q", output="A", metrics={"latency": 0.5})
score = scorer.score(run)
# Score(value=0.5, reason="Response took 0.500s")
```


### Cost

Extracts API cost from `run.metrics`.

```python
from openevalkit.scorers import Cost

scorer = Cost()
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Requires metrics | Yes (`run.metrics["cost"]`) |
| Score type | `float` |
| Aggregation | Mean, median, std |


### TokenCount

Counts tokens in the output. Uses `run.metrics["tokens"]` if available, otherwise
estimates from text length (~4 chars per token).

```python
from openevalkit.scorers import TokenCount

# Use exact count from metrics, or estimate if missing
scorer = TokenCount(estimate_if_missing=True)

# Require exact count (raises error if not in metrics)
scorer = TokenCount(estimate_if_missing=False)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `float` |
| Aggregation | Mean, median, std |


## Using Multiple Scorers

You can apply multiple scorers in a single evaluation:

```python
from openevalkit import Dataset, Run, evaluate
from openevalkit.scorers import ExactMatch, RegexMatch, JSONValid, ContainsKeywords

dataset = Dataset([
    Run(id="1", input="test", output='{"answer": 42}', reference='{"answer": 42}'),
    Run(id="2", input="test", output="Answer: 42", reference="42"),
])

results = evaluate(
    dataset,
    scorers=[
        ExactMatch(),
        RegexMatch(pattern=r'\d+'),
        JSONValid(),
        ContainsKeywords(keywords=["answer"], ignore_case=True),
    ]
)

for metric, value in results.aggregates.items():
    print(f"{metric}: {value:.4f}")
```


## Custom Scorers

You can create your own scorers by subclassing `Scorer`:

```python
from openevalkit.scorers.base import Scorer
from openevalkit import Score, Run


class SentimentScorer(Scorer):
    """Scores output based on sentiment."""

    name = "sentiment"
    requires_reference = False
    cacheable = True  # Cache expensive computations

    def score(self, run: Run) -> Score:
        # Your scoring logic here
        sentiment = analyze_sentiment(run.output)  # Your function
        return Score(
            value=sentiment,
            reason=f"Detected sentiment: {sentiment}",
            metadata={"analyzer": "custom"}
        )


# Use it like any built-in scorer
results = evaluate(dataset, scorers=[SentimentScorer()])
```

### Scorer Base Class

Every scorer must define:

- **`name`** (`str`) — Unique name used as key in results.
- **`requires_reference`** (`bool`) — Whether the scorer needs `run.reference`.
- **`cacheable`** (`bool`) — Whether results should be cached.
- **`score(run: Run) -> Score`** — The scoring logic.

Optionally override:

- **`aggregate(scores: List[Score]) -> Dict[str, float]`** — Custom aggregation logic.
  The default handles booleans (accuracy) and numerics (mean/median/std) automatically.