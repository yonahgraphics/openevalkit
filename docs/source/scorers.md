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


### StartsWith

Checks if output starts with a given prefix.

```python
from openevalkit.scorers import StartsWith

scorer = StartsWith(prefix="Answer:")

# Case-insensitive
scorer = StartsWith(prefix="answer:", ignore_case=True)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Parameters:**

- `prefix` (`str`) — Prefix string to check for.
- `ignore_case` (`bool`) — Case-insensitive matching. Default: `False`.


### EndsWith

Checks if output ends with a given suffix.

```python
from openevalkit.scorers import EndsWith

scorer = EndsWith(suffix=".")

# Case-insensitive
scorer = EndsWith(suffix="</response>", ignore_case=True)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Parameters:**

- `suffix` (`str`) — Suffix string to check for.
- `ignore_case` (`bool`) — Case-insensitive matching. Default: `False`.


### LengthCheck

Validates that output length is within specified bounds.

```python
from openevalkit.scorers import LengthCheck

# Require at least 10 characters, at most 500
scorer = LengthCheck(min_length=10, max_length=500)

# Only check minimum length
scorer = LengthCheck(min_length=1)
```

| Property | Value |
|----------|-------|
| Requires reference | No |
| Score type | `bool` |
| Aggregation | Accuracy (% True) |

**Parameters:**

- `min_length` (`int`) — Minimum allowed length (inclusive). Default: `0`.
- `max_length` (`int` or `None`) — Maximum allowed length (inclusive). `None` means no upper limit.

The score metadata includes the actual length:

```python
score = scorer.score(run)
score.metadata["actual_length"]  # 42
```


### LevenshteinDistance

Normalized Levenshtein similarity between output and reference. Returns a float
in [0.0, 1.0] where 1.0 means identical strings.

```python
from openevalkit.scorers import LevenshteinDistance

scorer = LevenshteinDistance()
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |

**Example:**

```python
run = Run(id="1", input="q", output="kitten", reference="sitting")
score = scorer.score(run)
# score.value ≈ 0.571 (edit distance 3 / max length 7)
```


### FuzzyMatch

Fuzzy string similarity using Python's `difflib.SequenceMatcher`. Returns a float
in [0.0, 1.0] where 1.0 means identical. Handles reordering and partial matches
better than edit distance.

```python
from openevalkit.scorers import FuzzyMatch

scorer = FuzzyMatch()
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |


### BLEU

BLEU score measuring n-gram precision with brevity penalty. Standard machine
translation / NLG metric. Returns a float in [0.0, 1.0].

```python
from openevalkit.scorers import BLEU

# Default: up to 4-grams
scorer = BLEU()

# Use only unigrams and bigrams
scorer = BLEU(max_n=2)
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |

**Parameters:**

- `max_n` (`int`) — Maximum n-gram order. Default: `4`.


### ROUGE

ROUGE-L score based on longest common subsequence (LCS). Returns the F1 measure
of LCS-based precision and recall. Standard summarization metric.

```python
from openevalkit.scorers import ROUGE

scorer = ROUGE()
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |

The score metadata includes precision, recall, and LCS length:

```python
score = scorer.score(run)
score.metadata["precision"]   # LCS / output length
score.metadata["recall"]      # LCS / reference length
score.metadata["lcs_length"]  # Length of longest common subsequence
```


### TokenF1

Token-level F1 score (harmonic mean of precision and recall). Computes token
overlap between output and reference using whitespace tokenization. Standard QA
metric (used by SQuAD).

```python
from openevalkit.scorers import TokenF1

# Default: case-sensitive, with punctuation
scorer = TokenF1()

# Case-insensitive, ignoring punctuation
scorer = TokenF1(ignore_case=True, ignore_punctuation=True)
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |

**Parameters:**

- `ignore_case` (`bool`) — Lowercase before tokenizing. Default: `False`.
- `ignore_punctuation` (`bool`) — Remove punctuation before tokenizing. Default: `False`.

The score metadata includes precision, recall, and common token count:

```python
score = scorer.score(run)
score.metadata["precision"]      # common / output tokens
score.metadata["recall"]         # common / reference tokens
score.metadata["common_tokens"]  # Number of overlapping tokens
```


### LengthRatio

Ratio of output length to reference length (character-based). A value of 1.0 means
equal length. Values > 1.0 mean the output is longer, < 1.0 means shorter.

```python
from openevalkit.scorers import LengthRatio

scorer = LengthRatio()
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Score type | `float` |
| Aggregation | Mean, median, std |


### CosineSimilarity

Semantic similarity between output and reference using embeddings. Uses
`litellm.embedding()` to get embeddings from any supported provider and computes
cosine similarity.

```python
from openevalkit.scorers import CosineSimilarity

# Default: OpenAI text-embedding-3-small
scorer = CosineSimilarity()

# Custom model
scorer = CosineSimilarity(model="text-embedding-3-large")
```

| Property | Value |
|----------|-------|
| Requires reference | Yes |
| Requires API key | Yes (embedding provider) |
| Score type | `float` (0.0–1.0) |
| Aggregation | Mean, median, std |
| Cacheable | Yes |

**Parameters:**

- `model` (`str`) — Embedding model name (any litellm-supported model). Default: `"text-embedding-3-small"`.
- `**kwargs` — Additional keyword arguments passed to `litellm.embedding()`.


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