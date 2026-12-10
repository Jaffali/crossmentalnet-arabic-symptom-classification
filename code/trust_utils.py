"""
trust_utils.py  —  CPU-only utilities for the fused manuscript (no PyTorch needed).

Covers experiments E1 (dedup audit, folds), E2 (statistics), E4 (keyword lookup,
keyword masking for TF-IDF models), E5 (per-class table, confusion matrix),
E7 (calibration metrics, temperature scaling, selective prediction, plots) and
E8 (error analysis tables).

Typical use (from a notebook):
    import trust_utils as tu
    df = tu.load_corpus("data.csv", text_col="text", label_col="label")
    df_dedup, audit = tu.deduplicate(df, near_thr=0.90)
    folds = tu.make_folds(df_dedup, n_splits=5, seed=42)               # main split
    folds_g80 = tu.make_folds(df_dedup, 5, 42, group_thr=0.80)          # group-aware sensitivity
    ...
All functions take/return pandas DataFrames or numpy arrays.
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# ---------------------------------------------------------------------------
# 0. Loading and Arabic normalisation (same rules as Section 3.4)
# ---------------------------------------------------------------------------
_DIAC = re.compile(r"[ؗ-ًؚ-ْٰ]")
_TATWEEL = "ـ"
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")


def normalize_ar(text: str) -> str:
    """Normalisation used for the duplicate audit and keyword matching."""
    t = str(text)
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    t = _DIAC.sub("", t).replace(_TATWEEL, "")
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)          # elongation: keep max 2 repeats
    t = re.sub(r"[^\w\s؀-ۿ]", " ", t)   # punctuation/emojis -> space (audit only)
    return re.sub(r"\s+", " ", t).strip()


def load_corpus(path: str, text_col: str = "text", label_col: str = "label",
                extra_cols: dict | None = None) -> pd.DataFrame:
    """extra_cols: other columns to keep, {original name: new name},
    e.g. {"tweet_en": "en", "Unnamed: 0": "orig_id"}."""
    df = pd.read_csv(path)
    extra_cols = extra_cols or {}
    df = df[[text_col, label_col] + list(extra_cols)].rename(
        columns={text_col: "text", label_col: "label", **extra_cols})
    df["label"] = df["label"].astype(str).str.strip()
    n0 = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    df["norm"] = df["text"].map(normalize_ar)
    df["post_id"] = np.arange(len(df))
    print(f"[load] {n0} rows read, {len(df)} kept (dropped {n0 - len(df)} empty/unlabelled)")
    return df


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Table 2 column: n (%) per class."""
    vc = df["label"].value_counts().sort_index()
    out = pd.DataFrame({"n": vc, "pct": (100 * vc / vc.sum()).round(1)})
    out.loc["Total"] = [vc.sum(), 100.0]
    return out


# ---------------------------------------------------------------------------
# 1. Duplicate / near-duplicate audit (E1, Section 3.3)
# ---------------------------------------------------------------------------
class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _candidate_pairs(texts, thr, margin=0.2):
    """Pairs whose char 3-gram TF-IDF cosine >= thr - margin (a cheap superset of difflib matches)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    X = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=1).fit_transform(texts)
    nn = NearestNeighbors(metric="cosine", algorithm="brute", radius=1 - (thr - margin)).fit(X)
    pairs = set()
    for start in range(0, X.shape[0], 1000):
        _, ind = nn.radius_neighbors(X[start:start + 1000])
        for r, neigh in enumerate(ind):
            i = start + r
            pairs.update((i, int(j)) for j in neigh if j > i)
    return pairs


def similarity_groups(df: pd.DataFrame, thr: float, within_class: bool = True) -> np.ndarray:
    """Connected components of posts whose difflib ratio >= thr.
    Returns an integer group id per row (singletons get their own id).
    O(n^2) per class: fine for ~1,200 posts (a few minutes at most)."""
    n = len(df)
    uf = _UF(n)
    norms = df["norm"].tolist()
    blocks = df.groupby("label").indices.values() if within_class else [np.arange(n)]
    for idx in blocks:
        idx = list(idx)
        if len(idx) > 2000:                     # large corpora: candidate pairs from char-TF-IDF cosine,
            for i, j in _candidate_pairs([norms[k] for k in idx], thr):   # then the same difflib check
                a, b = norms[idx[i]], norms[idx[j]]
                if SequenceMatcher(None, a, b).ratio() >= thr:
                    uf.union(idx[i], idx[j])
            continue
        for i, j in combinations(idx, 2):
            a, b = norms[i], norms[j]
            # cheap length filter: ratio <= 2*min/(len_a+len_b)
            if 2 * min(len(a), len(b)) / max(1, len(a) + len(b)) < thr:
                continue
            if SequenceMatcher(None, a, b).ratio() >= thr:
                uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def fold_crossing_rate(groups: np.ndarray, fold_of: np.ndarray) -> dict:
    """Share of multi-member groups whose members fall in >1 fold."""
    g = pd.DataFrame({"g": groups, "f": fold_of})
    multi = g.groupby("g").filter(lambda x: len(x) > 1)
    if multi.empty:
        return {"groups": 0, "posts": 0, "crossing_groups": 0, "crossing_rate": 0.0}
    per = multi.groupby("g")["f"].nunique()
    return {"groups": int(per.size), "posts": int(len(multi)),
            "crossing_groups": int((per > 1).sum()), "crossing_rate": float((per > 1).mean())}


def deduplicate(df: pd.DataFrame, near_thr: float = 0.90, seed: int = 42,
                audit_folds: np.ndarray | None = None):
    """Exact dedup on normalised text, then near-dup dedup within class.
    If `audit_folds` (fold id per row of the ORIGINAL df) is given, the
    fold-crossing rates of exact and near-duplicate groups are reported.
    Returns (deduplicated df, audit dict)."""
    audit = {"n_original": len(df)}
    exact_gid = df.groupby("norm").ngroup().to_numpy()
    sizes = pd.Series(exact_gid).value_counts()
    audit["exact_groups"] = int((sizes > 1).sum())
    audit["exact_posts_in_groups"] = int(sizes[sizes > 1].sum())
    # label conflicts inside exact groups (same text, different labels) -> report!
    conf = df.assign(g=exact_gid).groupby("g")["label"].nunique()
    audit["exact_groups_with_conflicting_labels"] = int((conf > 1).sum())
    if audit_folds is not None:
        audit["exact_crossing"] = fold_crossing_rate(exact_gid, audit_folds)
        near_gid_full = similarity_groups(df, near_thr)
        audit["near_crossing_incl_exact"] = fold_crossing_rate(near_gid_full, audit_folds)
    d1 = df.loc[~pd.Series(exact_gid).duplicated().to_numpy()].reset_index(drop=True)
    audit["after_exact"] = len(d1)
    near_gid = similarity_groups(d1, near_thr)
    sizes2 = pd.Series(near_gid).value_counts()
    audit["near_groups"] = int((sizes2 > 1).sum())
    keep = ~pd.Series(near_gid).duplicated().to_numpy()
    d2 = d1.loc[keep].reset_index(drop=True)
    audit["after_near"] = len(d2)
    audit["removed_total"] = len(df) - len(d2)
    d2["post_id"] = np.arange(len(d2))
    return d2, audit


# ---------------------------------------------------------------------------
# 2. Folds (main split and group-aware sensitivity splits)
# ---------------------------------------------------------------------------
def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42,
               group_thr: float | None = None) -> np.ndarray:
    """Returns fold id (0..n_splits-1) per row. If group_thr is set, posts are
    clustered at that similarity and clusters never span folds."""
    fold = np.full(len(df), -1)
    y = df["label"].to_numpy()
    if group_thr is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = cv.split(df, y)
    else:
        groups = similarity_groups(df, group_thr, within_class=False)
        print(f"[folds] thr={group_thr}: {len(np.unique(groups))} clusters for {len(df)} posts")
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = cv.split(df, y, groups)
    for k, (_, te) in enumerate(splits):
        fold[te] = k
    return fold


# ---------------------------------------------------------------------------
# 3. Keywords: lookup baseline and masking (E4)
# ---------------------------------------------------------------------------
# The released corpus was cleaned by its authors: repeated letters were collapsed
# (مشتت -> مشت, ملل -> مل) and stop words were removed, including the negations
# ما and لا (ما فيني نوم -> فيني نوم). Keyword matching therefore works on a
# "collapsed" form of both text and keywords, and stop-word-free keyword variants
# are added.
KW_STOPWORDS = {"ما", "لا", "في", "عن", "من", "علي", "الي", "انا"}


def match_norm(text: str) -> str:
    """normalize_ar + collapse every run of a repeated letter to one letter (matching only)."""
    return re.sub(r"(.)\1+", r"\1", normalize_ar(text))


def load_keywords(path: str, add_stopword_variants: bool = True) -> dict[str, list[str]]:
    """JSON {label: [keyword, ...]} transcribed from Table 4 of the data paper.
    Labels must match the corpus label strings exactly. Keys starting with '_' are ignored."""
    with open(path, encoding="utf-8") as f:
        kw = json.load(f)
    out = {}
    for lab, ks in kw.items():
        if lab.startswith("_"):
            continue
        forms = set()
        for k in ks:
            k = match_norm(k)
            if not k:
                continue
            forms.add(k)
            if add_stopword_variants:
                stripped = " ".join(t for t in k.split() if t not in KW_STOPWORDS)
                if stripped and stripped != k:
                    forms.add(stripped)
        out[lab] = sorted(forms, key=len, reverse=True)
    return out


_PROCLITICS = r"(?:و|ف|ب|ل|ال|وال|بال|فال)?"
_KW_CACHE: dict = {}


def _end(tok: str) -> str:
    """Words of >= 4 letters may carry a suffix (مشته, بالملل...); shorter ones
    (مل, مشت) must end the word, so they cannot match inside unrelated words."""
    return r"\S*" if len(tok) >= 4 else r"(?=\s|$)"


def _kw_regex(k: str):
    """Contiguous phrase starting at a word boundary (optional proclitic)."""
    if k not in _KW_CACHE:
        _KW_CACHE[k] = re.compile(r"(?:(?<=\s)|^)" + _PROCLITICS + re.escape(k) + _end(k.split()[-1]))
    return _KW_CACHE[k]


def _tok_regex(t: str):
    """One keyword token at a word start (optional proclitic)."""
    key = "TOK::" + t
    if key not in _KW_CACHE:
        _KW_CACHE[key] = re.compile(r"(?:(?<=\s)|^)" + _PROCLITICS + re.escape(t) + _end(t))
    return _KW_CACHE[key]


def _match(k: str, norm_text: str, mode: str) -> bool:
    """phrase: the keyword occurs as a contiguous phrase.
    tokens: every token of the keyword occurs somewhere in the post, in any order.
    'tokens' mirrors how Twitter search (used by TWINT to collect the corpus)
    matches a multi-word query, so it is the default."""
    if mode == "phrase" or " " not in k:
        return bool(_kw_regex(k).search(norm_text))
    return all(_tok_regex(t).search(norm_text) for t in k.split())


def keyword_hits(norm_text: str, kw: dict, mode: str = "tokens") -> dict[str, int]:
    """Longest matched keyword length per class (0 = no match)."""
    norm_text = re.sub(r"(.)\1+", r"\1", norm_text)   # collapsed form (see match_norm)
    out = {}
    for lab, ks in kw.items():
        best = 0
        for k in ks:                      # ks sorted longest first
            if len(k) <= best:
                break
            if _match(k, norm_text, mode):
                best = len(k)
        out[lab] = best
    return out


def keyword_coverage(df: pd.DataFrame, kw: dict) -> dict:
    """Coverage under both matching modes."""
    res = {}
    for mode in ("phrase", "tokens"):
        own = other = none = 0
        for t, y in zip(df["norm"], df["label"]):
            h = keyword_hits(t, kw, mode)
            own += h.get(y, 0) > 0
            other += any(v > 0 for k, v in h.items() if k != y)
            none += all(v == 0 for v in h.values())
        n = len(df)
        res[mode] = {"own_class_keyword": round(own / n, 4), "other_class_keyword": round(other / n, 4),
                     "no_keyword": round(none / n, 4)}
    return res


def keyword_lookup_predict(df: pd.DataFrame, kw: dict, class_order: list[str], mode: str = "tokens") -> np.ndarray:
    """Training-free baseline (Section 3.7): longest match, ties -> more frequent
    class (class_order sorted by frequency, most frequent first), no match -> majority."""
    preds = []
    for t in df["norm"]:
        h = keyword_hits(t, kw, mode)
        best = max(h.values()) if h else 0
        if best == 0:
            preds.append(class_order[0])
            continue
        cands = [c for c in class_order if h.get(c, 0) == best]
        preds.append(cands[0])
    return np.array(preds)


def no_keyword_examples(df: pd.DataFrame, kw: dict, n: int = 20, mode: str = "tokens", seed: int = 0):
    """Random posts that match no keyword of any class (to inspect why)."""
    m = [all(v == 0 for v in keyword_hits(t, kw, mode).values()) for t in df["norm"]]
    sub = df.loc[m, ["text", "label"]]
    return sub.sample(min(n, len(sub)), random_state=seed), sub["label"].value_counts()


def mask_keywords(text: str, kw: dict, mask: str = "", mode: str = "tokens") -> str:
    """Replace every keyword occurrence (any class) in the NORMALISED text.
    mask='' deletes (TF-IDF); use tokenizer.mask_token for transformers.
    mode='tokens': if all tokens of a keyword occur in the post, each of those
    words is masked. NOTE: for CrossMentalNet, re-translate the masked Arabic
    text, otherwise the English view still contains the keyword's translation."""
    t = match_norm(text)
    for k in sorted({k for ks in kw.values() for k in ks}, key=len, reverse=True):
        if mode == "phrase" or " " not in k:
            t = _kw_regex(k).sub(f" {mask} ", t)
        elif _match(k, t, "tokens"):
            for tok in k.split():
                t = _tok_regex(tok).sub(f" {mask} ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# 4. Classical baselines on fixed folds (E1)
# ---------------------------------------------------------------------------
def run_classical(df, folds, model_name="linsvm", text_col="norm", test_transform=None, train_transform=None):
    """Out-of-fold predictions for a TF-IDF baseline. test_transform /
    train_transform: optional functions applied to texts (e.g., keyword masking)."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    models = {
        "linsvm": lambda: LinearSVC(C=1.0, class_weight="balanced"),
        "rf": lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1),
        "gb": lambda: GradientBoostingClassifier(random_state=0),
        "dt": lambda: DecisionTreeClassifier(class_weight="balanced", random_state=0),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        "mnb": lambda: MultinomialNB(),
    }
    X = df[text_col].astype(str).to_numpy()
    y = df["label"].to_numpy()
    pred = np.empty(len(df), dtype=object)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        Xtr = X[tr] if train_transform is None else np.array([train_transform(t) for t in X[tr]])
        Xte = X[te] if test_transform is None else np.array([test_transform(t) for t in X[te]])
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1), models[model_name]())
        pipe.fit(Xtr, y[tr])
        pred[te] = pipe.predict(Xte)
    return pred


# ---------------------------------------------------------------------------
# 5. Metrics and statistics (E2)
# ---------------------------------------------------------------------------
def fold_metrics(y, pred, folds) -> pd.DataFrame:
    rows = []
    for k in np.unique(folds):
        m = folds == k
        p, r, f, _ = precision_recall_fscore_support(y[m], pred[m], average="macro", zero_division=0)
        rows.append({"fold": int(k), "acc": accuracy_score(y[m], pred[m]), "P": p, "R": r, "F1": f})
    return pd.DataFrame(rows)


def summarize(y, pred, folds, n_boot=10000, seed=0) -> dict:
    """mean ± SD over folds + bootstrap 95% CI of pooled macro-F1 (Table 5 row)."""
    fm = fold_metrics(y, pred, folds)
    ci = bootstrap_ci(y, pred, n_boot=n_boot, seed=seed)
    out = {f"{c}_mean": fm[c].mean() for c in ["acc", "P", "R", "F1"]}
    out.update({f"{c}_sd": fm[c].std(ddof=1) for c in ["acc", "P", "R", "F1"]})
    out.update({"F1_pooled": f1_score(y, pred, average="macro"), "F1_ci_lo": ci[0], "F1_ci_hi": ci[1],
                "best_fold_F1": fm["F1"].max()})
    return out


def fmt_row(s: dict) -> list[str]:
    f = lambda m, sd: f"{m:.4f} ± {sd:.4f}"
    return [f(s["acc_mean"], s["acc_sd"]), f(s["P_mean"], s["P_sd"]), f(s["R_mean"], s["R_sd"]),
            f(s["F1_mean"], s["F1_sd"]), f"{s['F1_ci_lo']:.4f}–{s['F1_ci_hi']:.4f}"]


def bootstrap_ci(y, pred, n_boot=10000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        vals[b] = f1_score(y[i], pred[i], average="macro", zero_division=0)
    return np.quantile(vals, [alpha / 2, 1 - alpha / 2])


def paired_bootstrap_diff(y, pred_a, pred_b, n_boot=10000, seed=0):
    """Δ macro-F1 (a − b) with 95% CI and two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d0 = f1_score(y, pred_a, average="macro") - f1_score(y, pred_b, average="macro")
    ds = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        ds[b] = f1_score(y[i], pred_a[i], average="macro", zero_division=0) - \
            f1_score(y[i], pred_b[i], average="macro", zero_division=0)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return {"delta": d0, "ci_lo": np.quantile(ds, .025), "ci_hi": np.quantile(ds, .975), "p_boot": min(1.0, p)}


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on discordant pairs."""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int((a_ok & ~b_ok).sum())   # a right, b wrong
    n10 = int((~a_ok & b_ok).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else stats.binomtest(min(n01, n10), n, 0.5).pvalue
    return {"a_only_correct": n01, "b_only_correct": n10, "p_mcnemar": p}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def per_class_table(y, pred, labels) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    t = pd.DataFrame({"support": s, "precision": p, "recall": r, "F1": f}, index=labels)
    t.loc["Macro average"] = [s.sum(), p.mean(), r.mean(), f.mean()]
    return t.round(4)


def plot_confusion(y, pred, labels, path, title=None):
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    if title: ax.set_title(title)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return cm


# ---------------------------------------------------------------------------
# 6. Calibration, uncertainty and selective prediction (E7)
# ---------------------------------------------------------------------------
def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def uncertainty_decomposition(samples):
    """samples: (S, N, C) probabilities from S passes/members ->
    mean probs, total entropy, expected entropy, mutual information (BALD)."""
    mean = samples.mean(0)
    H = entropy(mean)
    EH = entropy(samples).mean(0)
    return mean, H, EH, H - EH


def ece(probs, y_idx, n_bins=10):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def classwise_ece(probs, y_idx, n_bins=10):
    C = probs.shape[1]; bins = np.linspace(0, 1, n_bins + 1); tot = 0.0
    for c in range(C):
        pc = probs[:, c]; yc = (y_idx == c).astype(float)
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pc > lo) & (pc <= hi)
            if m.any():
                tot += m.mean() * abs(yc[m].mean() - pc[m].mean())
    return tot / C


def brier(probs, y_idx):
    oh = np.eye(probs.shape[1])[y_idx]
    return ((probs - oh) ** 2).sum(1).mean()


def nll(probs, y_idx):
    return -np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1)).mean()


def risk_coverage(probs, y_idx, score=None):
    """Ranks by uncertainty (default: entropy). Returns coverage, risk arrays and AURC."""
    score = entropy(probs) if score is None else score
    order = np.argsort(score)                       # most certain first
    err = (probs.argmax(1) != y_idx)[order].astype(float)
    n = len(err)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return cov, risk, float(risk.mean())


def acc_at_coverage(probs, y_idx, coverage=0.9, score=None):
    cov, risk, _ = risk_coverage(probs, y_idx, score)
    return 1 - risk[int(np.ceil(coverage * len(cov))) - 1]


def calib_report(probs, y_idx, n_boot=2000, seed=0, samples=None) -> dict:
    out = {"ECE": ece(probs, y_idx), "cwECE": classwise_ece(probs, y_idx), "Brier": brier(probs, y_idx),
           "NLL": nll(probs, y_idx), "mean_entropy": entropy(probs).mean(),
           "AURC": risk_coverage(probs, y_idx)[2], "acc@90%cov": acc_at_coverage(probs, y_idx, .9),
           "acc": (probs.argmax(1) == y_idx).mean()}
    if samples is not None:
        out["mean_MI"] = uncertainty_decomposition(samples)[3].mean()
    rng = np.random.default_rng(seed); e, b = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_idx), len(y_idx))
        e.append(ece(probs[i], y_idx[i])); b.append(brier(probs[i], y_idx[i]))
    out["ECE_ci"] = tuple(np.quantile(e, [.025, .975])); out["Brier_ci"] = tuple(np.quantile(b, [.025, .975]))
    return out


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y_idx):
    from scipy.optimize import minimize_scalar
    f = lambda logT: nll(softmax(logits, np.exp(logT)), y_idx)
    r = minimize_scalar(f, bounds=(-4, 4), method="bounded")
    return float(np.exp(r.x))


def crossfit_temperature(logits, y_idx, folds):
    """Cross-fitted temperature scaling: for fold k, T is fitted on the OOF
    logits of the other folds (all held-out for their own models), so no
    post is used to calibrate its own prediction."""
    probs = np.zeros_like(logits, dtype=float); Ts = {}
    for k in np.unique(folds):
        m = folds == k
        T = fit_temperature(logits[~m], y_idx[~m]); Ts[int(k)] = T
        probs[m] = softmax(logits[m], T)
    return probs, Ts


def plot_reliability(probs, y_idx, path, title, n_bins=10):
    import matplotlib.pyplot as plt
    conf = probs.max(1); acc = (probs.argmax(1) == y_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(lo); ys.append(acc[m].mean()); ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.bar(xs, ys, width=1 / n_bins, align="edge", edgecolor="black", alpha=.7, label="Accuracy in bin")
    for x, yv, n in zip(xs, ys, ns):
        ax.text(x + .5 / n_bins, min(yv + .02, 1.02), f"n={n}", ha="center", fontsize=7)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_title(title); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_risk_coverage(curves: dict, path):
    """curves: {name: probs-with-y tuple (probs, y_idx)}"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, (p, y) in curves.items():
        cov, risk, aurc = risk_coverage(p, y)
        ax.plot(cov, risk, label=f"{name} (AURC={aurc:.4f})")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Error rate (risk)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
# 7. External validation helpers (E6)
# ---------------------------------------------------------------------------
def remove_overlap(ext: pd.DataFrame, train: pd.DataFrame, thr=0.90) -> pd.DataFrame:
    """Drop external posts that duplicate/near-duplicate any training post."""
    tr = set(train["norm"])
    ext = ext[~ext["norm"].isin(tr)].copy()
    trn = train["norm"].tolist(); keep = []
    for t in ext["norm"]:
        keep.append(not any(SequenceMatcher(None, t, s).ratio() >= thr for s in trn
                            if 2 * min(len(t), len(s)) / max(1, len(t) + len(s)) >= thr))
    print(f"[external] kept {sum(keep)} of {len(keep)} after overlap removal")
    return ext[np.array(keep)].reset_index(drop=True)


def external_report(probs, ext_labels, class_names, suicidal_value, neutral_value, depressed_value):
    """probs: (N, 9) predicted probs on external posts; ext_labels: external labels."""
    ext_labels = np.asarray(ext_labels)
    s_idx = class_names.index("suicidality") if "suicidality" in class_names else None
    pred = probs.argmax(1); H = entropy(probs)
    out = {}
    if s_idx is not None:
        sui = ext_labels == suicidal_value
        out["suicidal_recall"] = float((pred[sui] == s_idx).mean())
        out["suicidality_FPR_on_nonsuicidal"] = float((pred[~sui] == s_idx).mean())
    m = np.isin(ext_labels, [neutral_value, depressed_value])
    is_neutral = (ext_labels[m] == neutral_value).astype(int)
    out["AUROC_entropy_neutral_vs_depressed"] = float(roc_auc_score(is_neutral, H[m]))
    out["AUROC_1-maxprob_neutral_vs_depressed"] = float(roc_auc_score(is_neutral, 1 - probs[m].max(1)))
    return out


# ---------------------------------------------------------------------------
# 8. Error analysis (E8)
# ---------------------------------------------------------------------------
def error_table(df, pred, probs, y_idx, class_names, suicid="suicidality", coverage=0.9):
    H = entropy(probs)
    thr = np.quantile(H, coverage)            # posts above thr are deferred
    y = df["label"].to_numpy(); err = pred != y
    rows = []

    def add(name, m):
        rows.append({"error_type": name, "count": int(m.sum()),
                     "mean_entropy": float(H[m].mean()) if m.any() else np.nan,
                     "deferred_at_90%": int((H[m] > thr).sum())})
    add("Suicidality -> other (FN)", (y == suicid) & (pred != suicid))
    add("Other -> suicidality (FP)", (y != suicid) & (pred == suicid))
    add("All errors", err)
    add("Correct predictions (reference)", ~err)
    return pd.DataFrame(rows), float(H[~err].mean())


def confusion_pairs(y, pred, top=10):
    s = pd.Series([f"{a} -> {b}" for a, b in zip(y, pred) if a != b]).value_counts()
    return s.head(top)
