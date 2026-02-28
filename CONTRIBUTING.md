# Contributing to OpenEvalKit

Thank you for your interest in contributing to OpenEvalKit! We welcome contributions from the community.

## Getting Started

### 1. Fork and Clone
```bash
# Fork the repo on GitHub, then clone your fork
git clone https://github.com/yonahgraphics/openevalkit
cd openevalkit
```

### 2. Set Up Development Environment
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies with locked versions
uv sync --dev
```

**Without uv (alternative):**
```bash
pip install -e ".[dev]"
```

**Using pip:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

### 3. Create a Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

## Development Workflow

### Running Tests
```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_smoke.py

# Run with coverage
pytest tests/ --cov=openevalkit
```

### Code Formatting

We use `ruff` for code formatting:
```bash

# Check linting
ruff check src/ tests/

# Auto-fix linting issues
ruff check --fix src/ tests/
```

### Type Checking (Optional)
```bash
mypy src/openevalkit
```

## Making Changes

### Guidelines

1. **Write tests** for new features
2. **Keep PRs focused** - one feature/fix per PR
3. **Follow existing code style** - use ruff
4. **Update documentation** - add docstrings and update README if needed
5. **Add type hints** where possible

### Commit Messages

Write clear, descriptive commit messages:
```bash
# Good
git commit -m "Add semantic similarity scorer"
git commit -m "Fix cache eviction bug in LRU implementation"

# Bad
git commit -m "fix bug"
git commit -m "updates"
```

## Submitting a Pull Request

1. **Push your branch:**
```bash
   git push origin feature/your-feature-name
```

2. **Create a Pull Request** on GitHub

3. **Fill out the PR template:**
   - Describe what changed and why
   - Link any related issues
   - Note any breaking changes

4. **Wait for review:**
   - Address any feedback
   - Keep your branch up to date with main

## What to Contribute

### Good First Issues

- Bug fixes
- Documentation improvements
- Additional scorers (semantic similarity, BLEU, ROUGE, etc.)
- Example notebooks
- Test coverage improvements

### Bigger Projects

- New judge implementations
- Performance optimizations
- Integration with other evaluation frameworks
- Advanced caching strategies

## Questions?

Open an issue on GitHub or start a discussion!

## Code of Conduct

Be respectful and constructive in all interactions.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.