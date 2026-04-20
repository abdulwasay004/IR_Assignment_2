"""
preprocessing.py
Handles tokenization, stopword removal, and lemmatization.
Pure stdlib implementation — no external dependencies required.
"""

import re


# ---------------------------------------------------------------------------
# Minimal suffix-stripping lemmatizer (covers the common English inflections
# that WordNetLemmatizer handles for nouns and verbs)
# ---------------------------------------------------------------------------

# Irregular verb / noun mappings
_IRREGULARS = {
    # verbs
    "ran": "run", "gone": "go", "went": "go", "came": "come",
    "said": "say", "made": "make", "took": "take", "knew": "know",
    "saw": "see", "gave": "give", "found": "find", "thought": "think",
    "told": "tell", "became": "become", "showed": "show", "left": "leave",
    "felt": "feel", "brought": "bring", "began": "begin", "kept": "keep",
    "held": "hold", "wrote": "write", "stood": "stand", "heard": "hear",
    "let": "let", "meant": "mean", "set": "set", "met": "meet",
    "paid": "pay", "won": "win", "led": "lead", "read": "read",
    "grew": "grow", "lost": "lose", "fallen": "fall", "risen": "rise",
    "built": "build", "spent": "spend", "sent": "send", "chose": "choose",
    "spoken": "speak", "broken": "break", "gotten": "get",
    # nouns
    "children": "child", "men": "man", "women": "woman", "teeth": "tooth",
    "feet": "foot", "mice": "mouse", "geese": "goose", "oxen": "ox",
    "people": "person",
}

def _lemmatize(word: str) -> str:
    """Strip common inflectional suffixes to produce a lemma."""
    if word in _IRREGULARS:
        return _IRREGULARS[word]

    w = word

    # ---- Verb suffixes ----
    # -ying -> -y  (applying -> apply)
    if w.endswith("ying") and len(w) > 5:
        return w[:-4] + "y"
    # -ied -> -y  (tried -> try), but NOT -ied <= 4 chars
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    # -ies -> -y  (tries -> try)
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    # -ing -> remove -ing (doubling: running -> run; otherwise talking -> talk)
    if w.endswith("ing") and len(w) > 6:
        stem = w[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:   # running -> run
            return stem[:-1]
        return stem
    # -ed -> remove -ed (doubling: planned -> plan; otherwise walked -> walk)
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:   # planned -> plan
            return stem[:-1]
        if stem.endswith("e"):                          # loved -> love
            return stem
        return stem
    # -er/-est (comparative / superlative) - basic
    if w.endswith("est") and len(w) > 5:
        return w[:-3]
    if w.endswith("er") and len(w) > 4:
        return w[:-2]

    # ---- Noun plural suffixes ----
    # -ies -> -y  (already handled above)
    # -ves -> -f  (leaves -> leaf)
    if w.endswith("ves") and len(w) > 4:
        return w[:-3] + "f"
    # -ses / -xes / -zes / -shes / -ches -> strip -es
    if w.endswith(("ses", "xes", "zes", "shes", "ches")) and len(w) > 5:
        return w[:-2]
    # -es -> strip -es  (boxes->box already caught; roses->rose, etc.)
    if w.endswith("es") and len(w) > 4:
        return w[:-2]
    # -s -> strip -s  (cats -> cat) but not -ss
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]

    return w


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_stopwords(filepath: str) -> set:
    """Load stopwords from a file, one word per line."""
    stopwords = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip().lower()
            if word:
                stopwords.add(word)
    return stopwords


def preprocess(text: str, stopwords: set) -> list:
    """
    Full preprocessing pipeline:
      1. Tokenise with regex (words only)
      2. Lowercase
      3. Remove stopwords
      4. Lemmatize
    Returns a list of cleaned tokens.
    """
    tokens = re.findall(r"[a-zA-Z]+", text)
    cleaned = []
    for tok in tokens:
        tok = tok.lower()
        if tok in stopwords:
            continue
        lemma = _lemmatize(tok)
        if lemma and len(lemma) > 1:   # discard single-char leftovers
            cleaned.append(lemma)
    return cleaned
