"""
nlp_processor.py — NLP Processing Module
Handles tokenization, stopword removal, stemming, TF-IDF, and keyword extraction.
"""

import re
import os
import nltk
import pandas as pd
import numpy as np
from collections import Counter

# ── NLTK resource bootstrap ────────────────────────────────────────────────────
def _ensure_nltk():
    resources = [
        ("tokenizers/punkt",       "punkt"),
        ("tokenizers/punkt_tab",   "punkt_tab"),
        ("corpora/stopwords",      "stopwords"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

_ensure_nltk()

from nltk.corpus   import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem     import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Cybersecurity keyword dictionary ──────────────────────────────────────────
CYBER_KEYWORDS = {
    "malware":         ["malware", "virus", "trojan", "worm", "spyware", "adware", "rootkit"],
    "phishing":        ["phishing", "spear phishing", "vishing", "smishing", "social engineering", "credential theft"],
    "ransomware":      ["ransomware", "ransom", "encryption", "lockbit", "ryuk", "darkside", "revil"],
    "vulnerability":   ["vulnerability", "cve", "zero-day", "zeroday", "patch", "exploit", "flaw", "bug", "weakness"],
    "data_breach":     ["breach", "leak", "exposed", "stolen data", "data loss", "data theft", "exfiltration"],
    "attack":          ["attack", "hack", "intrusion", "ddos", "dos", "apt", "threat actor", "cyber attack", "campaign"],
    "botnet":          ["botnet", "c2", "command and control", "zombie", "mirai"],
    "ai_threat":       ["ai threat", "deepfake", "llm attack", "gpt", "generative ai", "adversarial ai"],
    "general_security":["firewall", "vpn", "encryption", "authentication", "mfa", "2fa", "soc", "siem", "iam"],
}

ALL_KEYWORDS = [kw for kws in CYBER_KEYWORDS.values() for kw in kws]

STOP_WORDS = set(stopwords.words("english"))
STEMMER    = PorterStemmer()


# ── Text cleaning ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, strip HTML, remove special chars."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Tokenize cleaned text."""
    return word_tokenize(clean_text(text))


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter out stopwords and short tokens."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter stemming."""
    return [STEMMER.stem(t) for t in tokens]


def preprocess(text: str) -> str:
    """Full pipeline: clean → tokenize → remove stops → stem → rejoin."""
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return " ".join(tokens)


# ── Keyword extraction ─────────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = 10) -> list[tuple[str, int]]:
    """Return top_n most frequent non-stop words from text."""
    tokens = remove_stopwords(tokenize(text))
    freq   = Counter(tokens)
    return freq.most_common(top_n)


def detect_cyber_keywords(text: str) -> list[str]:
    """Return all cybersecurity keywords found in text."""
    text_lower = text.lower()
    found = []
    for kw in ALL_KEYWORDS:
        if kw in text_lower:
            found.append(kw)
    return found


def get_keyword_frequencies(df: pd.DataFrame, col: str = "headline") -> pd.DataFrame:
    """
    Given a DataFrame with a text column, count how often each
    cybersecurity keyword appears across all rows.
    Returns a DataFrame with columns [keyword, count].
    """
    combined = " ".join(df[col].dropna().astype(str).tolist()).lower()
    rows = []
    for kw in ALL_KEYWORDS:
        count = combined.count(kw)
        if count > 0:
            rows.append({"keyword": kw, "count": count})
    freq_df = pd.DataFrame(rows).sort_values("count", ascending=False)
    return freq_df


# ── TF-IDF ─────────────────────────────────────────────────────────────────────

def build_tfidf_matrix(texts: list[str], max_features: int = 500):
    """
    Build a TF-IDF matrix from a list of raw texts.
    Returns (vectorizer, matrix).
    """
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        max_features=max_features,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def get_top_tfidf_terms(vectorizer, matrix, top_n: int = 20) -> list[str]:
    """Return the top N terms by mean TF-IDF score."""
    mean_scores = np.asarray(matrix.mean(axis=0)).flatten()
    feature_names = vectorizer.get_feature_names_out()
    indices = mean_scores.argsort()[::-1][:top_n]
    return [feature_names[i] for i in indices]


# ── Word cloud text ────────────────────────────────────────────────────────────

def get_wordcloud_text(df: pd.DataFrame) -> str:
    """Combine headlines and summaries for word-cloud generation."""
    cols   = [c for c in ["headline", "summary"] if c in df.columns]
    texts  = df[cols].fillna("").astype(str).agg(" ".join, axis=1)
    return " ".join(remove_stopwords(tokenize(" ".join(texts.tolist()))))


# ── Process full DataFrame ─────────────────────────────────────────────────────

def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich the scraped DataFrame with NLP-derived columns:
      - combined_text : headline + summary
      - processed_text: stemmed/cleaned version
      - detected_keywords: list of matched cybersecurity keywords (as str)
    """
    df = df.copy()
    df["combined_text"] = (
        df.get("headline", pd.Series([""] * len(df))).fillna("") + " " +
        df.get("summary",  pd.Series([""] * len(df))).fillna("")
    )
    df["processed_text"]     = df["combined_text"].apply(preprocess)
    df["detected_keywords"]  = df["combined_text"].apply(
        lambda t: ", ".join(detect_cyber_keywords(t))
    )
    return df


if __name__ == "__main__":
    sample = pd.DataFrame({
        "headline": [
            "Ransomware attack hits major hospital chain",
            "New phishing campaign targets banking customers",
            "Critical vulnerability found in Apache Log4j",
        ],
        "summary": [
            "A ransomware group encrypted files across dozens of hospitals.",
            "Hackers sent fake emails stealing login credentials via phishing.",
            "A zero-day exploit in Log4j allows remote code execution.",
        ],
    })
    result = process_dataframe(sample)
    print(result[["headline", "detected_keywords"]])
