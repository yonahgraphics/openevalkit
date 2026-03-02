# Configuration

The `EvalConfig` dataclass controls all aspects of an evaluation run. Pass it to
`evaluate()` to customize behavior.

```python
from openevalkit import EvalConfig, evaluate

config = EvalConfig(
    concurrency=10,
    timeout=30.0,
    seed=42,
    cache_enabled=True,
    cache_max_size_mb=500,
    cache_max_age_days=30,
    fail_fast=False,
    verbose=True,
    progress_bar=True,
)

results = evaluate(dataset, judges=[judge], config=config)
```

## All Options

### Execution

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `concurrency` | `int` | `10` | Number of runs to process in parallel. Set to `1` for sequential execution. |
| `timeout` | `float` | `None` | Maximum time (seconds) per run. `None` means no timeout. |

**Concurrency details:**

- `concurrency=1` — Runs are evaluated one at a time. Deterministic ordering.
- `concurrency=10` — Up to 10 runs are evaluated simultaneously using a thread pool.
- Higher values speed up evaluation but increase API rate limit risk.

**Timeout details:**

- Applies to each individual scorer/judge call per run.
- If a call exceeds the timeout, it's recorded as a failure.
- Useful for catching hung API calls or slow models.

### Reproducibility

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `seed` | `int` | `None` | Random seed for `random` and `numpy`. `None` means no seeding. |

Setting a seed ensures reproducible results when using:

- Temperature > 0 in LLM judges (affects prompt sampling)
- Any scorer that uses randomness

```{note}
Seeding controls Python's `random` and `numpy.random` modules. It does **not**
guarantee identical LLM API responses — most providers don't support deterministic
output. For reproducible LLM evaluations, use `temperature=0.0` in your `LLMConfig`.
```

### Caching

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cache_enabled` | `bool` | `True` | Enable/disable the SQLite cache. |
| `cache_dir` | `str` | `None` | Cache directory. `None` uses platform default (`~/.cache/openevalkit`). |
| `cache_max_size_mb` | `int` | `500` | Maximum cache size in MB before LRU eviction. |
| `cache_max_age_days` | `int` | `30` | Auto-delete entries older than this. Set to `0` to disable. |

See {doc}`caching` for full details.

### Error Handling

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fail_fast` | `bool` | `False` | If `True`, raise immediately on the first error. If `False`, collect failures and continue. |

**`fail_fast=False`** (default) — Evaluation continues even if individual runs fail.
Failed runs are recorded in `results.failed_runs` as tuples of
`(run_id, evaluator_name, exception)`.

**`fail_fast=True`** — The first error raises an exception and stops evaluation.
Useful during development to catch issues quickly.

### Output

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `verbose` | `bool` | `False` | Print detailed progress and statistics. |
| `progress_bar` | `bool` | `True` | Show a tqdm progress bar. Requires `tqdm` to be installed. |

**Verbose output includes:**

- Dataset size, scorer/judge names
- Concurrency and timeout settings
- Cache statistics and location
- Seed value
- Completion time and success/failure counts


## Common Configurations

### Development / Debugging

```python
config = EvalConfig(
    concurrency=1,        # Sequential for easier debugging
    fail_fast=True,       # Stop on first error
    verbose=True,         # See everything
    cache_enabled=False,  # Fresh results every time
)
```

### Production / CI

```python
config = EvalConfig(
    concurrency=20,        # Fast parallel execution
    timeout=60.0,          # Don't hang forever
    cache_enabled=True,    # Save money on repeated runs
    cache_max_size_mb=1000,
    fail_fast=False,       # Don't stop on individual failures
    progress_bar=False,    # Clean CI logs
)
```

### Reproducible Benchmarking

```python
config = EvalConfig(
    seed=42,              # Reproducible
    concurrency=1,        # Deterministic ordering
    cache_enabled=False,  # Fresh results
    verbose=True,
)
```

### Cost-Sensitive

```python
config = EvalConfig(
    cache_enabled=True,
    cache_max_size_mb=2000,   # Large cache
    cache_max_age_days=90,    # Keep results longer
    concurrency=5,            # Moderate parallelism to avoid rate limits
)
```