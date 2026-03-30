# DineroBola

DineroBola is a Python package for football scouting recommendation.

It supports two main use cases:

- **Replacement search**: given a player already in the dataset, retrieve position-compatible replacement candidates using embeddings, TF-IDF, or structured similarity.
- **Free-text recruitment search**: given a natural-language scouting query, retrieve player profiles using embeddings, TF-IDF, or a weighted structured baseline.

The project is designed as the internal scouting tool of the fictional football club **Joselu United**.

## Features

- Local dataset loading from `data/dataset.csv`
- Column normalization and preprocessing
- Two textual player representations:
  - scout report only
  - enriched football profile text
- Classical baselines:
  - TF-IDF + cosine similarity
  - structured similarity
  - IMDb-inspired weighted structured ranking
- Modern embedding-based retrieval:
  - Sentence Transformers / Hugging Face
- CLI interface through `python -m dinerobola`

## Requirements

- Python 3.10 or newer
- A local dataset file placed at `data/dataset.csv`

## Installation

Using `pip`:

    pip install -e .

Using `uv`:

    uv pip install -e .

## Dataset

The project expects a football scouting dataset at:

    data/dataset.csv

The dataset should contain player profiles with structured football variables and a scout report.

Some alternative column names are supported and normalized internally.

## Example commands

All commands should be executed from the project root after installing the package in editable mode.

### Show one player profile

    python -m dinerobola profile "Javier Hernandez"

### Compare two player profiles

    python -m dinerobola compare "Javier Hernandez" "Santiago Campos"

### Replacement search with embeddings

    python -m dinerobola replace "Javier Hernandez" --method hf --top-k 5

### Replacement search with TF-IDF

    python -m dinerobola replace "Javier Hernandez" --method tfidf --top-k 5

### Replacement search with structured similarity

    python -m dinerobola replace "Javier Hernandez" --method structured --top-k 5

### Free-text scouting search with embeddings

    python -m dinerobola search --query "Right-footed midfielder who screens the defense and protects the back line" --method hf --top-k 5

### Free-text scouting search with TF-IDF

    python -m dinerobola search --query "Creative attacking midfielder who can play between the lines and create chances" --method tfidf --top-k 5

### Free-text scouting search with weighted structured ranking

    python -m dinerobola search --query "Left-footed striker with strong movement in behind and good finishing potential" --method weighted --top-k 5

## Project structure

    dinerobola/
    ├── pyproject.toml
    ├── README.md
    ├── data/
    │   └── dataset.csv
    ├── dinerobola/
    │   ├── __init__.py
    │   ├── __main__.py
    │   ├── config.py
    │   ├── data_loader.py
    │   ├── preprocessing.py
    │   ├── baselines.py
    │   ├── embeddings.py
    │   ├── recommenders.py
    │   ├── evaluation.py
    │   └── utils.py
    └── tests/
        └── test_smoke.py

## Notes

- The current dataset is synthetic.
- The project is designed as an installable Python package with a command-line interface.
- The focus is on clean implementation, modular design, and recommendation logic.