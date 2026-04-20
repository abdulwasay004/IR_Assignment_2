# VSM Information Retrieval System — Trump Speeches

## Files

| File | Purpose |
|---|---|
| `main.py` | CLI entry point |
| `preprocessing.py` | Tokenization, stopword removal, lemmatization |
| `indexer.py` | Inverted index builder, TF-IDF, save/load |
| `vsm.py` | Query vectorization and cosine similarity |
| `utils.py` | Query loading and pretty-print output |
| `saved_index.pkl` | Auto-generated pickle (after first run) |

## Requirements

**Python 3.8+** — only standard library modules used (`re`, `math`, `pickle`, `os`, `collections`, `sys`).  
No external packages required.

## Setup

```
your_folder/
├── main.py
├── preprocessing.py
├── indexer.py
├── vsm.py
├── utils.py
├── stopwords.txt          ← Stopword-List.txt (rename)
├── queries.txt            ← your query file (one query per line)
└── Trump_Speeches/        ← folder containing speech_0.txt … speech_55.txt
```

## Running

```bash
# Run all queries from queries.txt
python main.py

# Force rebuild the index (delete saved_index.pkl and rebuild)
python main.py --rebuild

# Run a single custom query
python main.py --query "economic growth"

# Run file queries then enter interactive mode
python main.py --interactive
```

## Design Notes

- **Alpha threshold**: 0.005 — documents below this cosine similarity are filtered out.
- **TF-IDF**: TF = raw count, IDF = log(N/df). Sparse dict representation — no dense vectors.
- **Lemmatization**: Built-in suffix-stripping lemmatizer (covers all common English inflections). Handles irregular verbs/nouns via a lookup table, then applies ordered suffix rules.
- **Index saved as**: `saved_index.pkl` — reloaded automatically on subsequent runs.
