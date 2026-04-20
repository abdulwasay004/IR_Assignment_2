"""
utils.py
Utility functions: loading queries from file and pretty-printing results.
"""


# ---------------------------------------------------------------------------
# Query loading
# ---------------------------------------------------------------------------

def load_queries(filepath: str) -> list:
    """
    Read queries.txt — one query per non-empty line.
    Lines starting with '#' are treated as comments.
    Returns a list of query strings.
    """
    queries = []
    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                queries.append(line)
    return queries


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_SEPARATOR  = "─" * 72
_RESULT_COL = 55   # width reserved for document name


def print_header():
    print()
    print("╔" + "═" * 70 + "╗")
    print("║" + "  VSM Information Retrieval System — Trump Speeches".center(70) + "║")
    print("╚" + "═" * 70 + "╝")
    print()


def print_query_result(query: str, results: list, query_num: int = None):
    """Pretty-print a single query and its ranked document list."""
    label = f"Query {query_num}: " if query_num is not None else "Query: "
    print(_SEPARATOR)
    print(f"{label}'{query}'")
    print(f"  Matched documents: {len(results)}")
    print()

    if not results:
        print("  [No documents above alpha threshold]")
    else:
        # Header row
        print(f"  {'Rank':<5} {'Document':<30} {'Score':>10}")
        print(f"  {'----':<5} {'---------':<30} {'-----':>10}")
        for rank, (doc_name, score) in enumerate(results, start=1):
            print(f"  {rank:<5} {doc_name:<30} {score:>10.6f}")

    print()


def print_footer():
    print(_SEPARATOR)
    print("  End of results.")
    print(_SEPARATOR)
    print()
