---
title: Contract Comparison Tool
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.0.2
app_file: app.py
pinned: false
license: mit
---

# Contract Comparison Tool
https://github.com/denjcodes/contract_comparison.git

Semantic contract comparison using BERT embeddings and LLM explanations.

## Setup

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies (will auto-install Python 3.12)
uv sync

# Install Ollama and model
# Download from https://ollama.ai/
ollama pull llama3.1:8b

# Run notebook
uv run jupyter notebook comparison.ipynb

# Run the application
uv run python app.py # (Kill with Ctrl+C to shutdown gracefully)
```

## Usage

1. Place your contract files (DOCX or PDF) in the directory
2. Update file paths in the notebook's second cell
3. Run all cells
4. View results in generated JSON and TXT files
5. The app should start on http://localhost:7860

## Requirements

- Python 3.11 or 3.12 (uv will handle this automatically)
- Ollama running locally with llama3.1:8b
