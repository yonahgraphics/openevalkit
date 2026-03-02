# Caching

OpenEvalKit includes a smart caching system that avoids redundant computation. This is
especially valuable for LLM judges, where each evaluation costs money and takes time.

## How It Works

The cache uses a **SQLite database** stored on disk. When an evaluator (scorer or judge)
processes a run, the result is stored with a unique key. On subsequent evaluations with
the same run and evaluator configuration, the cached result is returned instantly.

```
Run + Evaluator Config → SHA256 hash → Cache Key → SQLite lookup
```

## Enabling Caching

Caching is **enabled by default**. You can control it through `EvalConfig`:

```python
from openevalkit import EvalConfig

# Default: caching on
config = EvalConfig(cache_enabled=True)

# Disable caching
config = EvalConfig(cache_enabled=False)
```

## Cache Keys

Cache keys are SHA256 hashes computed from everything that affects the result:

| Component | What's Included |
|-----------|-----------------|
| **Run data** | `input`, `output`, `reference` |
| **Evaluator identity** | Evaluator name, type (scorer vs. judge) |
| **Evaluator config** | Model, temperature, prompt hash, rubric criteria/scale/weights |
| **Library version** | `openevalkit.__version__` |

This means:

- **Changing the prompt template** → new cache key → fresh evaluation.
- **Changing the model** → new cache key → fresh evaluation.
- **Changing the temperature** → new cache key → fresh evaluation.
- **Upgrading OpenEvalKit** → new cache key → fresh evaluation.
- **Same everything** → cache hit → instant result, no API call.

For ensemble judges, the cache key includes the configuration of all sub-judges.


## Cache Location

By default, the cache lives at:

- **Linux/macOS:** `~/.cache/openevalkit/cache.db`
- **Windows:** `%LOCALAPPDATA%/openevalkit/cache.db`

You can override this:

```python
config = EvalConfig(
    cache_enabled=True,
    cache_dir="/shared/team/eval-cache",
)
```


## LRU Eviction

When the cache exceeds its size limit, the least recently used entries are evicted.
The eviction targets 80% of the maximum size to give headroom before the next eviction.

```python
config = EvalConfig(
    cache_max_size_mb=500,  # Evict when cache exceeds 500 MB
)
```


## Age-Based Cleanup

Old cache entries are automatically cleaned up at the start of each evaluation:

```python
config = EvalConfig(
    cache_max_age_days=30,  # Delete entries older than 30 days
)
```

Set to `0` to disable age-based cleanup.


## Using the Cache Directly

For advanced use cases, you can interact with the cache directly:

```python
from openevalkit.cache import Cache, make_cache_key
from openevalkit import Run
from openevalkit.scorers import ExactMatch

# Create a cache
cache = Cache(cache_dir="/tmp/my_cache", max_size_mb=100)

# Generate a key
run = Run(id="1", input="Q", output="A", reference="A")
scorer = ExactMatch()
key = make_cache_key(run, scorer)

# Store and retrieve
cache.set(key, {"score": 0.9})
result = cache.get(key)  # {"score": 0.9}

# Statistics
stats = cache.stats()
print(stats)
# {'entries': 1523, 'size_mb': 12.45, 'db_path': '/tmp/my_cache/cache.db'}

# Clear everything
cache.clear()

# Clear old entries only
deleted = cache.clear_old(days=7)
print(f"Deleted {deleted} entries older than 7 days")
```


## Cacheable Evaluators

Not all evaluators benefit from caching. The `cacheable` attribute controls this:

| Evaluator | Cacheable | Reason |
|-----------|-----------|--------|
| `ExactMatch` | No | Already instant (string comparison) |
| `RegexMatch` | No | Already instant (regex match) |
| `JSONValid` | No | Already instant (JSON parse) |
| `ContainsKeywords` | No | Already instant (keyword check) |
| `Latency` | No | Already instant (metric extraction) |
| `Cost` | No | Already instant (metric extraction) |
| `TokenCount` | No | Already instant (metric extraction) |
| `LLMJudge` | Yes | Avoids redundant API calls ($$$) |
| `EnsembleJudge` | Yes | Avoids redundant API calls ($$$) |

You can set `cacheable = True` on custom scorers if they perform expensive computations
(e.g., embedding similarity, external API calls).


## Cache with Verbose Mode

When `verbose=True`, the evaluation logs cache statistics:

```python
config = EvalConfig(cache_enabled=True, verbose=True)
results = evaluate(dataset, judges=[judge], config=config)
```

Output:

```
  Cache: 42 entries (1.23 MB)
  Cache location: /home/user/.cache/openevalkit/cache.db
Starting evaluation:
  Dataset: 100 runs
  ...
```