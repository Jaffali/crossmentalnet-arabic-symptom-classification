"""
AJSE-D-26-14658 -- revision analyses requested by Reviewers #2 and #3.

Run on Kaggle (GPU T4) with the deduplicated corpus. Each sub-command writes its
results to ./revision_out/ so the numbers can be pasted into the response letter.

    python revision_experiments.py dedup    --csv full_corpus.csv          # R2-5, R3-W3/Q3
    python revision_experiments.py mtqa     --csv dedup_corpus.csv         # R3-W4/Q1
    python revision_experiments.py ablation --csv dedup_corpus.csv         # R2-6, R3-W1
    python revision_experiments.py calib    --csv dedup_corpus.csv --k 5   # R3-W2/Q2
    python revision_experiments.py stats    --folds revision_out/fold_scores.csv \
                                            --oof revision_out/oof_*.npz   # R2-8, R3-Q5

CSV columns are detected automatically: the Arabic text may be called "tweet" or
"text", the label "category" or "label". If there is no English column ("text_en"),
the posts are translated once with Helsinki-NLP/opus-mt-ar-en (or --mt <local
folder>) and the result is saved as revision_out/<name>_with_en.csv, which later
steps reuse. Override detection with --text_col / --label_col / --en_col.

Fixed protocol (matches Section 4 of the manuscript): StratifiedKFold(5, shuffle,
random_state=42); AdamW lr 2e-5, wd 0.01, 10% linear warm-up, clip 1.0, batch 16,
max_len 160, 4 epochs, inverse-frequency class weights; fusion head 256-d, ReLU,
LayerNorm, dropout 0.3.

Local models: pass the folders that hold your local copies (each must contain
config.json, the weights and the tokenizer files, as saved by save_pretrained):

    python revision_experiments.py ablation --csv dedup_corpus.csv \
        --marbert /kaggle/input/marbert --mentalbert /kaggle/input/mentalbert \
        --generic_en /kaggle/input/bert-base-uncased

--generic_en is needed only for the cross_generic variant and --labse only for
mtqa; without a local copy they are downloaded from Hugging Face (needs internet).
"""
import argparse, glob, json, os, random, re, unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import StratifiedKFold

COLS = dict(text=["tweet", "text"], label=["category", "label"], en=["text_en", "tweet_en", "english"])
MT_MODEL = "Helsinki-NLP/opus-mt-ar-en"
OUT = "revision_out"
SEED = 42
ARABIC = "UBC-NLP/MARBERT"
MENTAL = "mental/mental-bert-base-uncased"
GENERIC_EN = "bert-base-uncased"
EN_DIM = 768
os.makedirs(OUT, exist_ok=True)


def model_src(name):
    """Local folder -> load offline; otherwise a Hugging Face model id."""
    if os.path.isdir(name):
        return dict(pretrained_model_name_or_path=name, local_files_only=True)
    return dict(pretrained_model_name_or_path=name, token=os.environ.get("HF_TOKEN"))


def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def _pick(df, names, what, required=True):
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise SystemExit(f"No {what} column found; columns are {list(df.columns)}. "
                         f"Pass --{what}_col <name>.")
    return None


def translate(texts, name, batch=32):
    """Arabic -> English with OPUS-MT (MarianMT), the system used for the paper."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained(**model_src(name))
    mt = AutoModelForSeq2SeqLM.from_pretrained(**model_src(name))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mt = mt.to(dev).eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], truncation=True, max_length=160, padding=True, return_tensors="pt").to(dev)
            out += tok.batch_decode(mt.generate(**b), skip_special_tokens=True)
            print(f"  translated {min(i + batch, len(texts))}/{len(texts)}", end="\r")
    print()
    return out


def load(csv, need_en=False):
    # cache in the writable output folder (/kaggle/input is read-only on Kaggle)
    cached = os.path.join(OUT, os.path.splitext(os.path.basename(csv))[0] + "_with_en.csv")
    if need_en and os.path.exists(cached):
        csv = cached
    df = pd.read_csv(csv)
    t, l = _pick(df, COLS["text"], "text"), _pick(df, COLS["label"], "label")
    e = _pick(df, COLS["en"], "en", required=False)
    df = df.rename(columns={t: "text", l: "label", **({e: "text_en"} if e else {})})
    n0 = len(df)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)
    df = df[(df["text"].str.strip() != "") & (df["label"] != "")]
    if len(df) < n0:
        print(f"Dropped {n0 - len(df)} rows with an empty post or label; {len(df)} rows remain.")
    if need_en and "text_en" not in df.columns:
        print(f"No English column in {csv}: translating {len(df)} posts with {MT_MODEL} ...")
        df["text_en"] = translate(df["text"].tolist(), MT_MODEL)
        df.to_csv(cached, index=False)
        print(f"Saved {cached}; later steps reuse it.")
    classes = sorted(df["label"].unique())
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)})
    return df.reset_index(drop=True), classes


def folds(y):
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


# --------------------------------------------------------------------------
# 1. Near-duplicate threshold sensitivity (R2 comment 5; R3 W3 / Q3)
# --------------------------------------------------------------------------
AR_DIAC = re.compile(r"[ؗ-ًؚ-ْـ]")


def normalize(t):
    """Same normalisation family as the original audit. EDIT to match yours exactly."""
    t = unicodedata.normalize("NFKC", str(t))
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    t = AR_DIAC.sub("", t)
    t = re.sub("[إأآا]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def near_dup_groups(texts, thr):
    """Greedy single-pass grouping by SequenceMatcher ratio >= thr."""
    n = len(texts); gid = [-1] * n; g = 0
    for i in range(n):
        if gid[i] >= 0:
            continue
        gid[i] = g
        for j in range(i + 1, n):
            if gid[j] < 0 and SequenceMatcher(None, texts[i], texts[j]).ratio() >= thr:
                gid[j] = g
        g += 1
    return gid


def cmd_dedup(a):
    df, classes = load(a.csv)
    df["norm"] = df["text"].map(normalize)
    # (a) identical text carrying DIFFERENT labels -> semantic-conflict check
    conflict = df.groupby("norm")["label"].nunique()
    conflict = conflict[conflict > 1]
    pd.DataFrame({"norm": conflict.index, "n_labels": conflict.values}).to_csv(
        f"{OUT}/cross_label_exact_duplicates.csv", index=False)
    # (b) cross-class near-duplicates (would be merged only if computed across classes)
    rows, band_pairs, summary = [], [], []
    for thr in a.thresholds:
        keep = np.ones(len(df), bool)
        for c in classes:
            idx = df.index[df["label"] == c].tolist()
            texts = df.loc[idx, "norm"].tolist()
            gid = near_dup_groups(texts, thr)
            seen = set()
            for k, gi in zip(idx, gid):
                if gi in seen:
                    keep[k] = False
                seen.add(gi)
            if thr == min(a.thresholds):  # pairs in the 0.80-0.90 band for manual reading
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        r = SequenceMatcher(None, texts[i], texts[j]).ratio()
                        if min(a.thresholds) <= r < 0.90:
                            band_pairs.append((c, df.at[idx[i], "text"], df.at[idx[j], "text"], round(r, 3)))
        kept = df[keep]
        out = f"{OUT}/corpus_thr{thr:.2f}.csv"
        kept.drop(columns=["norm", "y"]).to_csv(out, index=False)  # columns: text, label
        for c in classes:
            rows.append(dict(threshold=thr, label=c, before=(df.label == c).sum(), after=(kept.label == c).sum()))
        summary.append(dict(threshold=thr, n_after=len(kept), file=out))
    pd.DataFrame(rows).to_csv(f"{OUT}/dedup_threshold_per_class.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{OUT}/dedup_threshold_summary.csv", index=False)
    bp = pd.DataFrame(band_pairs, columns=["label", "post_a", "post_b", "similarity"])
    bp.sample(min(100, len(bp)), random_state=SEED).assign(
        same_meaning_yes_no="", note="").to_csv(f"{OUT}/band_pairs_for_manual_review.csv", index=False)
    print(pd.DataFrame(summary)); print("cross-label exact duplicates:", len(conflict))
    print("Next: re-run `ablation --variants cross arabic_only --csv revision_out/corpus_thr0.80.csv`")


# --------------------------------------------------------------------------
# 2. Translation quality of the English pivot (R3 W4 / Q1)
# --------------------------------------------------------------------------
def cmd_mtqa(a):
    from sentence_transformers import SentenceTransformer
    df, _ = load(a.csv, need_en=True)
    m = SentenceTransformer(a.labse)
    ea = m.encode(df["text"].tolist(), normalize_embeddings=True, batch_size=64)
    ee = m.encode(df["text_en"].tolist(), normalize_embeddings=True, batch_size=64)
    df["labse_cos"] = (ea * ee).sum(1)
    # random-pair baseline: what an unrelated translation would score
    perm = np.random.default_rng(SEED).permutation(len(df))
    rand = (ea * ee[perm]).sum(1)
    res = dict(mean=float(df.labse_cos.mean()), median=float(df.labse_cos.median()),
               p10=float(df.labse_cos.quantile(.1)), random_pair_mean=float(rand.mean()),
               share_below_0_5=float((df.labse_cos < .5).mean()))
    json.dump(res, open(f"{OUT}/mt_quality_labse.json", "w"), indent=2); print(res)
    # stratified sample of 100 for bilingual human rating (adequacy & fluency, 1-5)
    s = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 12), random_state=SEED))
    s = s.sample(min(100, len(s)), random_state=SEED)
    s[["label", "text", "text_en", "labse_cos"]].assign(
        adequacy_1to5="", fluency_1to5="", symptom_meaning_preserved_yes_no="").to_csv(
        f"{OUT}/mt_sample_for_human_rating.csv", index=False)


# --------------------------------------------------------------------------
# 3. Model (CrossMentalNet + ablation variants)
# --------------------------------------------------------------------------
def build(variant, n_cls):
    import torch, torch.nn as nn
    from transformers import AutoModel

    class Fusion(nn.Module):
        """variant: cross | arabic_only | english_only | cross_generic | cross_shuffled"""
        def __init__(self):
            super().__init__()
            self.use_ar = variant != "english_only"
            self.use_en = variant != "arabic_only"
            d = 0
            if self.use_ar:
                self.ar = AutoModel.from_pretrained(**model_src(ARABIC)); d += self.ar.config.hidden_size
            if self.use_en:
                d += EN_DIM  # pre-computed frozen English [CLS]
            self.proj = nn.Linear(d, 256); self.ln = nn.LayerNorm(256)
            self.drop = nn.Dropout(0.3); self.cls = nn.Linear(256, n_cls)

        def forward(self, ids=None, mask=None, en=None):
            parts = []
            if self.use_ar:
                parts.append(self.ar(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
            if self.use_en:
                parts.append(en)
            h = torch.cat(parts, -1)
            return self.cls(self.drop(self.ln(torch.relu(self.proj(h)))))
    return Fusion()


def english_cls(texts, name):
    """Frozen English encoder, computed once (eval mode, no grad)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(**model_src(name))
    enc = AutoModel.from_pretrained(**model_src(name)).cuda().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], truncation=True, max_length=160, padding=True, return_tensors="pt").to("cuda")
            out.append(enc(**b).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out).numpy()


def train_eval(variant, df, en_vec, tr, te, n_cls, seed, mc_T=0):
    import torch, torch.nn as nn
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(**model_src(ARABIC))
    model = build(variant, n_cls).cuda()

    def batches(idx, shuffle):
        idx = np.array(idx)
        if shuffle:
            idx = idx[np.random.permutation(len(idx))]
        for i in range(0, len(idx), 16):
            b = idx[i:i + 16]
            enc = tok(df.text.iloc[b].tolist(), truncation=True, max_length=160, padding=True, return_tensors="pt")
            yield (enc["input_ids"].cuda(), enc["attention_mask"].cuda(),
                   torch.tensor(en_vec[b]).cuda() if en_vec is not None else None,
                   torch.tensor(df.y.values[b]).cuda())

    y_tr = df.y.values[tr]
    w = len(y_tr) / (n_cls * np.bincount(y_tr, minlength=n_cls))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float).cuda())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)
    steps = 4 * int(np.ceil(len(tr) / 16))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for _ in range(4):
        model.train()
        for ids, m, en, y in batches(tr, True):
            loss = lossf(model(ids, m, en), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()

    def predict(stochastic):
        model.train() if stochastic else model.eval()
        ps = []
        with torch.no_grad():
            for ids, m, en, _ in batches(te, False):
                ps.append(torch.softmax(model(ids, m, en), -1).cpu().numpy())
        return np.concatenate(ps)

    det = predict(False)
    mc = np.stack([predict(True) for _ in range(mc_T)]) if mc_T else None
    del model; torch.cuda.empty_cache()
    return det, mc


def metrics(y, p):
    yhat = p.argmax(1)
    P, R, F, _ = precision_recall_fscore_support(y, yhat, average="macro", zero_division=0)
    return dict(acc=accuracy_score(y, yhat), p_macro=P, r_macro=R, f1_macro=F,
                f1_weighted=f1_score(y, yhat, average="weighted"))


def en_vectors(df, variant):
    if variant == "arabic_only":
        return None
    global EN_DIM
    v = english_cls(df.text_en.tolist(), GENERIC_EN if variant == "cross_generic" else MENTAL)
    EN_DIM = v.shape[1]
    if variant == "cross_shuffled":  # English view no longer belongs to the post
        v = v[np.random.default_rng(SEED).permutation(len(v))]
    return v


def cmd_ablation(a):
    df, classes = load(a.csv, need_en=any(v != "arabic_only" for v in a.variants))
    fl = folds(df.y.values)
    tag = os.path.splitext(os.path.basename(a.csv))[0]
    rows = []
    for variant in a.variants:
        en = en_vectors(df, variant)
        for seed in a.seeds:
            oof = np.zeros((len(df), len(classes)))
            for k, (tr, te) in enumerate(fl, 1):
                p, _ = train_eval(variant, df, en, tr, te, len(classes), seed)
                oof[te] = p
                rows.append(dict(corpus=tag, model=variant, seed=seed, fold=k, **metrics(df.y.values[te], p)))
                pd.DataFrame(rows).to_csv(f"{OUT}/fold_scores_{tag}.csv", index=False)
            np.savez(f"{OUT}/oof_{tag}_{variant}_s{seed}.npz", p=oof, y=df.y.values)
    r = pd.DataFrame(rows)
    print(r.groupby(["model"])[["acc", "p_macro", "r_macro", "f1_macro"]].agg(["mean", "std"]).round(4))


# --------------------------------------------------------------------------
# 4. Matched-condition calibration (R3 W2 / Q2)
# --------------------------------------------------------------------------
def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return ((p - oh) ** 2).sum(1).mean()


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def cmd_calib(a):
    """For every fold: K members (different seeds) trained on the SAME training split,
    plus MC dropout (T=20) on the first member. Both are scored on the SAME held-out
    posts, so all 1,066 posts are strictly held out for both methods."""
    df, classes = load(a.csv, need_en=True)
    fl = folds(df.y.values)
    en = en_vectors(df, "cross")
    n, C = len(df), len(classes)
    P_mc, P_ens, P_single = np.zeros((n, C)), np.zeros((n, C)), np.zeros((n, C))
    bald_mc, bald_ens = np.zeros(n), np.zeros(n)
    for k, (tr, te) in enumerate(fl, 1):
        if a.only_fold and k != a.only_fold:
            continue
        members = []
        for m_i in range(a.k):
            det, mc = train_eval("cross", df, en, tr, te, C, SEED + m_i, mc_T=20 if m_i == 0 else 0)
            members.append(det)
            if m_i == 0:
                P_single[te] = det
                P_mc[te] = mc.mean(0)
                bald_mc[te] = entropy(mc.mean(0)) - entropy(mc).mean(0)
        M = np.stack(members)
        P_ens[te] = M.mean(0)
        bald_ens[te] = entropy(M.mean(0)) - entropy(M).mean(0)
        print("fold", k, "done")
    idx = np.concatenate([te for k, (_, te) in enumerate(fl, 1) if not a.only_fold or k == a.only_fold])
    y = df.y.values[idx]
    res, rng = {}, np.random.default_rng(SEED)
    for name, P, B in [("single_deterministic", P_single, None), ("mc_dropout_T20", P_mc, bald_mc),
                       ("deep_ensemble_K%d" % a.k, P_ens, bald_ens)]:
        p = P[idx]
        res[name] = dict(n=len(idx), f1_macro=f1_score(y, p.argmax(1), average="macro"),
                         ece=ece(p, y, a.bins), brier=brier(p, y), mean_entropy=entropy(p).mean(),
                         mean_bald=None if B is None else B[idx].mean())
    # paired bootstrap CI for the ECE / Brier difference (ensemble - MC dropout)
    d_e, d_b = [], []
    for _ in range(2000):
        s = rng.integers(0, len(idx), len(idx))
        pe, pm, ys = P_ens[idx][s], P_mc[idx][s], y[s]
        d_e.append(ece(pe, ys, a.bins) - ece(pm, ys, a.bins)); d_b.append(brier(pe, ys) - brier(pm, ys))
    res["diff_ens_minus_mc"] = dict(ece_ci95=list(np.percentile(d_e, [2.5, 97.5])),
                                    brier_ci95=list(np.percentile(d_b, [2.5, 97.5])))
    json.dump(res, open(f"{OUT}/calibration_matched.json", "w"), indent=2, default=float)
    np.savez(f"{OUT}/calibration_probs.npz", mc=P_mc, ens=P_ens, single=P_single, y=df.y.values, idx=idx)
    print(json.dumps(res, indent=2, default=float))


# --------------------------------------------------------------------------
# 5. Statistics: CIs and paired tests (R2 comment 8; R3 Q5)
# --------------------------------------------------------------------------
def corrected_t(a_, b_, test_frac=0.2):
    """Nadeau & Bengio (2003) corrected resampled t-test for k-fold CV."""
    from scipy import stats
    d = np.asarray(a_) - np.asarray(b_); k = len(d)
    var = d.var(ddof=1) * (1 / k + test_frac / (1 - test_frac))
    t = d.mean() / np.sqrt(var) if var > 0 else np.inf
    return t, 2 * stats.t.sf(abs(t), k - 1)


def cmd_stats(a):
    from scipy import stats
    fs = pd.concat([pd.read_csv(f) for f in a.folds])
    fs = fs.groupby(["model", "fold"], as_index=False)["f1_macro"].mean()  # average over seeds
    out = []
    g = fs.groupby("model")["f1_macro"]
    for m, v in g:
        h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        out.append(dict(model=m, mean=v.mean(), sd=v.std(ddof=1), ci_lo=v.mean() - h, ci_hi=v.mean() + h))
    pd.DataFrame(out).round(4).to_csv(f"{OUT}/fold_ci.csv", index=False)
    ref = a.reference
    pair = []
    piv = fs.pivot(index="fold", columns="model", values="f1_macro")
    for m in piv.columns:
        if m == ref:
            continue
        t, p = corrected_t(piv[ref], piv[m])
        pair.append(dict(reference=ref, other=m, diff=(piv[ref] - piv[m]).mean(), t_corr=t, p_corr=p))
    # pooled out-of-fold predictions: bootstrap CI + McNemar
    oof = {os.path.basename(f)[4:-4]: np.load(f) for f in a.oof}
    rng = np.random.default_rng(SEED); boot = []
    for name, z in oof.items():
        y, yh = z["y"], z["p"].argmax(1)
        bs = [f1_score(y[s], yh[s], average="macro") for s in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
        boot.append(dict(model=name, pooled_f1=f1_score(y, yh, average="macro"),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    ref_keys = [k for k in oof if re.search(rf"_{ref}_s\d+$", k)]
    if ref_keys:
        r = oof[ref_keys[0]]; ry = r["p"].argmax(1) == r["y"]
        for name, z in oof.items():
            if name == ref_keys[0]:
                continue
            oy = z["p"].argmax(1) == z["y"]
            tab = [[np.sum(ry & oy), np.sum(ry & ~oy)], [np.sum(~ry & oy), np.sum(~ry & ~oy)]]
            pair.append(dict(reference=ref_keys[0], other=name, mcnemar_p=stats.binomtest(int(tab[0][1]), int(tab[0][1] + tab[1][0]), 0.5).pvalue if tab[0][1] + tab[1][0] else 1.0,
                             ref_only_correct=tab[0][1], other_only_correct=tab[1][0]))
    pd.DataFrame(boot).round(4).to_csv(f"{OUT}/pooled_bootstrap_ci.csv", index=False)
    pd.DataFrame(pair).to_csv(f"{OUT}/paired_tests.csv", index=False)
    print(pd.DataFrame(out).round(4)); print(pd.DataFrame(boot).round(4)); print(pd.DataFrame(pair))


def main(argv=None):
    """Run one sub-command. In a notebook cell, pass the command as a string:
        main("dedup --csv full_corpus.csv")
    From a terminal: python revision_experiments.py dedup --csv full_corpus.csv
    """
    global ARABIC, MENTAL, GENERIC_EN, MT_MODEL
    if isinstance(argv, str):
        import shlex
        argv = shlex.split(argv)
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("dedup"); s.add_argument("--csv", required=True)
    s.add_argument("--thresholds", type=float, nargs="+", default=[0.90, 0.85, 0.80])
    s = sp.add_parser("mtqa"); s.add_argument("--csv", required=True)
    s = sp.add_parser("ablation"); s.add_argument("--csv", required=True)
    s.add_argument("--variants", nargs="+",
                   default=["cross", "arabic_only", "english_only", "cross_generic", "cross_shuffled"])
    s.add_argument("--seeds", type=int, nargs="+", default=[42])
    s = sp.add_parser("calib"); s.add_argument("--csv", required=True)
    s.add_argument("--k", type=int, default=5); s.add_argument("--bins", type=int, default=15)
    s.add_argument("--only_fold", type=int, default=0)
    s = sp.add_parser("stats"); s.add_argument("--folds", nargs="+", required=True)
    s.add_argument("--oof", nargs="+", default=[]); s.add_argument("--reference", default="cross")
    for sub in sp.choices.values():
        sub.add_argument("--text_col"); sub.add_argument("--label_col"); sub.add_argument("--en_col")
        sub.add_argument("--mt", default=MT_MODEL, help="local folder or HF id of opus-mt-ar-en")
        sub.add_argument("--marbert", default=ARABIC, help="local folder or HF id of MARBERT")
        sub.add_argument("--mentalbert", default=MENTAL, help="local folder or HF id of MentalBERT")
        sub.add_argument("--generic_en", default=GENERIC_EN, help="local folder or HF id (cross_generic only)")
        sub.add_argument("--labse", default="sentence-transformers/LaBSE", help="local folder or HF id (mtqa only)")
    a = ap.parse_args(argv)
    ARABIC, MENTAL, GENERIC_EN, MT_MODEL = a.marbert, a.mentalbert, a.generic_en, a.mt
    for k in ("text", "label", "en"):
        if getattr(a, f"{k}_col"):
            COLS[k] = [getattr(a, f"{k}_col")]
    for name in ((ARABIC, MENTAL) if a.cmd in ("ablation", "calib") else ()):
        if not os.path.isdir(name):
            print(f"note: {name} is not a local folder; it will be loaded from Hugging Face")
    {"dedup": cmd_dedup, "mtqa": cmd_mtqa, "ablation": cmd_ablation, "calib": cmd_calib, "stats": cmd_stats}[a.cmd](a)


def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


if __name__ == "__main__" and not _in_notebook():
    main()
elif _in_notebook():
    print('Loaded. Run a step with, for example:  main("dedup --csv full_corpus.csv")')
