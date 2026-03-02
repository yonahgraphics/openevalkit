# Installation

## From PyPI

The simplest way to install OpenEvalKit:

```bash
pip install openevalkit
```

**Recommended:** Use a virtual environment to avoid dependency conflicts:

```bash
python -m venv openevalkit_env
source openevalkit_env/bin/activate  # On Windows: openevalkit_env\Scripts\activate
pip install openevalkit
```

## From Source

OpenEvalKit uses [uv](https://github.com/astral-sh/uv) for fast dependency management:

```bash
# Clone the repository
git clone https://github.com/yonahgraphics/openevalkit.git
cd openevalkit

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies (includes dev dependencies)
uv sync --dev
```

**Traditional pip installation from source:**

```bash
git clone https://github.com/yonahgraphics/openevalkit.git
cd openevalkit
pip install -e .
```

## Dependencies

OpenEvalKit has minimal dependencies:

| Package | Purpose |
|---------|---------|
| `litellm` | Provider-agnostic LLM API calls (100+ models) |
| `numpy` | Numerical aggregation (mean, median, std) |
| `pandas` | CSV dataset loading |

### Optional Dependencies

| Package | Purpose |
|---------|---------|
| `tqdm` | Progress bars during evaluation |

Install optional dependencies:

```bash
pip install openevalkit tqdm
```

## API Keys

To use LLM judges, you need API keys for your chosen provider. Set them as environment variables:

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Google
export GEMINI_API_KEY="..."
```

For **local models** via Ollama, no API key is needed:

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3

# Start the server
ollama serve
```

## Verifying Installation

```python
import openevalkit
print(openevalkit.__version__)
# 0.1.5
```

## Python Version Support

OpenEvalKit supports Python 3.9 and above:

- Python 3.9
- Python 3.10
- Python 3.11
- Python 3.12