"""
main.py
Entry point for the VSM Information Retrieval System.

Usage:
    python main.py                        # run all queries from queries.txt
    python main.py --rebuild              # force rebuild the index
    python main.py --interactive          # enter custom queries interactively
    python main.py --query "your query"   # run a single custom query
"""

import os
import sys

from preprocessing import load_stopwords
from indexer       import get_index
from vsm           import retrieve
from utils         import load_queries, print_header, print_query_result, print_footer

# ---------------------------------------------------------------------------
# Paths — adjust if your directory layout differs
# ---------------------------------------------------------------------------
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR      = os.path.join(BASE_DIR, "Trump_Speeches")
STOPWORDS_PATH  = os.path.join(BASE_DIR, "stopwords.txt")
QUERIES_PATH    = os.path.join(BASE_DIR, "queries.txt")
INDEX_PATH      = os.path.join(BASE_DIR, "saved_index.pkl")
ALPHA           = 0.005   # similarity threshold


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def build_system(force_rebuild: bool = False):
    """Load (or build) index and return all required structures."""
    if force_rebuild and os.path.exists(INDEX_PATH):
        os.remove(INDEX_PATH)
        print("[Index] Existing index removed. Rebuilding …")

    index_data, tfidf_vectors, idf = get_index(CORPUS_DIR, STOPWORDS_PATH, INDEX_PATH)

    stopwords = load_stopwords(STOPWORDS_PATH)
    doc_names = index_data["doc_names"]
    N         = index_data["N"]

    print(f"[System] Corpus: {N} documents  |  Vocabulary: {len(idf):,} terms")
    return stopwords, idf, tfidf_vectors, doc_names


def run_file_queries(stopwords, idf, tfidf_vectors, doc_names):
    """Process every query listed in queries.txt."""
    queries = load_queries(QUERIES_PATH)
    print(f"\n[Queries] Running {len(queries)} queries from '{QUERIES_PATH}' …\n")

    for i, query in enumerate(queries, start=1):
        results = retrieve(query, stopwords, idf, tfidf_vectors, doc_names, alpha=ALPHA)
        print_query_result(query, results, query_num=i)

    print_footer()


def run_interactive(stopwords, idf, tfidf_vectors, doc_names):
    """Allow the user to type free-text queries until they quit."""
    print("\n[Interactive Mode]  Type a query and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            query = input("  >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("  Goodbye.")
            break

        results = retrieve(query, stopwords, idf, tfidf_vectors, doc_names, alpha=ALPHA)
        print_query_result(query, results)


def run_single_query(query: str, stopwords, idf, tfidf_vectors, doc_names):
    """Process and display one query supplied on the command line."""
    results = retrieve(query, stopwords, idf, tfidf_vectors, doc_names, alpha=ALPHA)
    print_query_result(query, results, query_num=1)
    print_footer()


# ---------------------------------------------------------------------------
# CLI argument parsing (no argparse dependency)
# ---------------------------------------------------------------------------

def parse_args():
    args = sys.argv[1:]
    flags = {
        "rebuild":     "--rebuild"     in args,
        "interactive": "--interactive" in args,
        "query":       None,
    }
    if "--query" in args:
        idx = args.index("--query")
        if idx + 1 < len(args):
            flags["query"] = args[idx + 1]
        else:
            print("Error: --query requires a query string argument.")
            sys.exit(1)
    return flags


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    flags = parse_args()

    print_header()

    stopwords, idf, tfidf_vectors, doc_names = build_system(
        force_rebuild=flags["rebuild"]
    )

    if flags["query"]:
        run_single_query(flags["query"], stopwords, idf, tfidf_vectors, doc_names)
    elif flags["interactive"]:
        run_file_queries(stopwords, idf, tfidf_vectors, doc_names)
        run_interactive(stopwords, idf, tfidf_vectors, doc_names)
    else:
        run_file_queries(stopwords, idf, tfidf_vectors, doc_names)


if __name__ == "__main__":
    main()
