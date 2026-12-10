"""
train_transformers.py — GPU code (Kaggle 2×T4 or similar) for the transformer
experiments of the fused manuscript: E1 (all transformer rows of Table 5),
E3 (ablations A0–A7), E4 (keyword masking), E6 (external data), E7 (MC dropout,
seed ensembles), E8 (attention rollout, Integrated Gradients, faithfulness).

Requires: torch, transformers (and captum only for Integrated Gradients).
Uses trust_utils.py for folds/metrics.

Key design decisions (match the manuscript, Section 3):
  * Same folds for every model (pass the fold array produced by trust_utils.make_folds).
  * Every post is predicted only by the model for which it was held out (OOF).
  * The frozen English encoder's [CLS] vectors are pre-computed once (fast, identical maths).
  * MC dropout: all nn.Dropout modules active at inference, T = 20 passes.
  * Seed ensemble: K = 5 models per fold trained on the SAME training fold with different seeds.

Example (notebook):
    import trust_utils as tu, train_transformers as tt
    cfg = tt.Config(ar_model="UBC-NLP/MARBERT", en_mode="mentalbert")      # CrossMentalNet
    res = tt.run_cv(cfg, df, folds, en_texts=translations, seeds=[42], mc_T=20, save_dir="runs/cross")
    # res["oof_logits"][42] -> (N, 9); res["mc_samples"] -> (20, N, 9)
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EN_MODELS = {"mentalbert": "mental/mental-bert-base-uncased",   # gated on HF: accept terms + login
             "bert": "bert-base-uncased"}


@dataclass
class Config:
    ar_model: str = "UBC-NLP/MARBERT"          # AraBERT: "aubmindlab/bert-base-arabertv02"
    en_mode: str = "mentalbert"                # mentalbert | bert | random | shuffled | none | en_only
    freeze_en: bool = True                     # A5: False
    head: str = "proj"                         # proj (AraMentalNet/CrossMentalNet) | linear (plain baselines)
    proj_dim: int = 256
    dropout: float = 0.3
    max_len: int = 160
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup: float = 0.10
    epochs: int = 4
    batch_size: int = 16
    clip: float = 1.0
    class_weights: bool = True                 # A7: False
    labels: list = field(default_factory=list)  # filled by run_cv


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------------------
# English view
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_en(texts, en_mode, max_len=160, bs=64):
    """[CLS] vectors of the frozen English encoder for every post (N, 768)."""
    name = EN_MODELS[en_mode]
    tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(DEV).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
        out.append(enc(**b).last_hidden_state[:, 0].float().cpu())
    del enc; torch.cuda.empty_cache()
    return torch.cat(out)


def derangement(n, seed):
    """Permutation with no fixed point (A4: each post gets another post's translation)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class PostDS(Dataset):
    def __init__(self, ar_texts, y, idx, h_en=None, en_texts=None):
        self.ar, self.y, self.idx, self.h_en, self.en = ar_texts, y, idx, h_en, en_texts

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        item = {"ar": self.ar[j], "y": int(self.y[j]), "pid": int(j)}
        if self.h_en is not None: item["h_en"] = self.h_en[j]
        if self.en is not None: item["en"] = self.en[j]
        return item


def make_collate(tok_ar, tok_en, max_len):
    def collate(batch):
        words = [b["ar"].split() for b in batch]
        enc = tok_ar(words, is_split_into_words=True, truncation=True, max_length=max_len,
                     padding=True, return_tensors="pt")
        out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
               "y": torch.tensor([b["y"] for b in batch]), "pid": torch.tensor([b["pid"] for b in batch])}
        if "h_en" in batch[0]: out["h_en"] = torch.stack([b["h_en"] for b in batch])
        if "en" in batch[0] and tok_en is not None:
            e = tok_en([b["en"] for b in batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            out["en_ids"], out["en_mask"] = e["input_ids"], e["attention_mask"]
        return out
    return collate


# ---------------------------------------------------------------------------
# Model (Eq. 1 / Eq. 2)
# ---------------------------------------------------------------------------
class BiView(nn.Module):
    def __init__(self, cfg: Config, n_classes: int, n_posts: int, attn_impl: str | None = None):
        super().__init__()
        self.cfg = cfg
        kw = {"attn_implementation": attn_impl} if attn_impl else {}
        # en_only = MentalBERT fine-tuned on the English translations (it takes the "ar" slot)
        main = EN_MODELS["mentalbert"] if cfg.en_mode == "en_only" else cfg.ar_model
        self.ar = AutoModel.from_pretrained(main, **kw)
        d_ar = self.ar.config.hidden_size
        self.has_en = cfg.en_mode not in ("none", "en_only")
        self.en = None
        if cfg.en_mode in ("mentalbert", "bert", "shuffled") and not cfg.freeze_en:   # A5
            self.en = AutoModel.from_pretrained(EN_MODELS["bert" if cfg.en_mode == "bert" else "mentalbert"])
        d_en = 768 if self.has_en else 0
        if cfg.en_mode == "random":                     # A3: fixed random vector per post
            g = torch.Generator().manual_seed(1234)
            self.register_buffer("rand_en", torch.randn(n_posts, 768, generator=g))
        d_in = d_ar + d_en
        if cfg.head == "proj":
            self.proj = nn.Linear(d_in, cfg.proj_dim); self.ln = nn.LayerNorm(cfg.proj_dim); d_out = cfg.proj_dim
        else:
            self.proj = None; d_out = d_in
        self.drop = nn.Dropout(cfg.dropout)
        self.cls = nn.Linear(d_out, n_classes)

    def features(self, input_ids=None, attention_mask=None, h_en=None, en_ids=None, en_mask=None, pid=None,
                 output_attentions=False, inputs_embeds=None):
        o = self.ar(input_ids=None if inputs_embeds is not None else input_ids, inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask, output_attentions=output_attentions)
        parts = [o.last_hidden_state[:, 0]]
        att = o.attentions if output_attentions else None
        if self.cfg.en_mode == "random":
            parts.append(self.rand_en[pid])
        elif self.has_en:
            parts.append(self.en(input_ids=en_ids, attention_mask=en_mask).last_hidden_state[:, 0]
                         if self.en is not None else h_en)
        return torch.cat(parts, -1), att

    def forward(self, **kw):
        h, att = self.features(**kw)
        if self.proj is not None:
            h = self.ln(self.proj(h))
        return self.cls(self.drop(h)), att


def _to_dev(b):
    return {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}


def _fwd(model, b, output_attentions=False):
    kw = {k: b[k] for k in ("input_ids", "attention_mask", "h_en", "en_ids", "en_mask", "pid") if k in b}
    return model(output_attentions=output_attentions, **kw)


def enable_mc_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


# ---------------------------------------------------------------------------
# Train / predict one fold
# ---------------------------------------------------------------------------
def train_fold(cfg, ds_tr, collate, n_classes, n_posts, y_tr, seed):
    set_seed(seed)
    model = BiView(cfg, n_classes, n_posts).to(DEV)
    dl = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(seed))
    if cfg.class_weights:
        cnt = np.bincount(y_tr, minlength=n_classes)
        w = torch.tensor(len(y_tr) / (n_classes * np.maximum(cnt, 1)), dtype=torch.float, device=DEV)  # Eq. 3
    else:
        w = None
    lossf = nn.CrossEntropyLoss(weight=w)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(cfg.warmup * steps), steps)
    try:                                            # torch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    except (AttributeError, TypeError):             # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=DEV.type == "cuda")
    model.train()
    for ep in range(cfg.epochs):
        for b in dl:
            b = _to_dev(b); opt.zero_grad()
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                logits, _ = _fwd(model, b)
                loss = lossf(logits.float(), b["y"])
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            scaler.step(opt); scaler.update(); sch.step()
    return model


@torch.no_grad()
def predict(model, ds, collate, mc_T=0, bs=64):
    """Deterministic logits (N, C) and, if mc_T > 0, MC-dropout probs (T, N, C)."""
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    model.eval(); logits = []
    for b in dl:
        logits.append(_fwd(model, _to_dev(b))[0].float().cpu())
    logits = torch.cat(logits).numpy()
    mc = None
    if mc_T:
        enable_mc_dropout(model); runs = []
        for t in range(mc_T):
            torch.manual_seed(10_000 + t); ps = []
            for b in dl:
                ps.append(torch.softmax(_fwd(model, _to_dev(b))[0].float(), -1).cpu())
            runs.append(torch.cat(ps).numpy())
        mc = np.stack(runs); model.eval()
    return logits, mc


# ---------------------------------------------------------------------------
# Cross-validation driver
# ---------------------------------------------------------------------------
def load_cv(save_dir):
    """Reload a finished run_cv result from save_dir/oof.npz (no GPU needed)."""
    z = np.load(f"{save_dir}/oof.npz", allow_pickle=True)
    res = {"oof_logits": {int(k.replace("logits_seed", "")): z[k] for k in z.files if k.startswith("logits_seed")},
           "mc_samples": z["mc"] if "mc" in z.files else None,
           "labels": [str(l) for l in z["labels"]], "y": z["y"]}
    print(f"[cv] loaded finished run from {save_dir}")
    return res


def run_cv(cfg: Config, df, folds, en_texts=None, seeds=(42,), mc_T=0, save_dir=None,
           test_ar_texts=None, test_en_texts=None, train_ar_texts=None, train_en_texts=None,
           save_models=False, resume=True, text_col="text"):
    """Returns {"oof_logits": {seed: (N,C)}, "mc_samples": (T,N,C) for seeds[0], "labels": [...]}.
    test_*/train_* let you replace texts on the test/train side only (E4 keyword masking).
    save_models: store the seeds[0] fold models (fp16, ~330 MB each) — only needed for
                 CrossMentalNet (E6 external data, E8 explanations).
    resume: if save_dir already holds oof.npz the run is skipped and reloaded; if a Kaggle
            session stopped mid-run, finished folds are reloaded from partial_*.npz."""
    if save_dir and resume and os.path.exists(f"{save_dir}/oof.npz"):
        return load_cv(save_dir)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    labels = sorted(df["label"].unique()); cfg.labels = labels
    y = df["label"].map({l: i for i, l in enumerate(labels)}).to_numpy()
    N, C = len(df), len(labels)
    ar = df[text_col].astype(str).tolist()
    tok_ar = AutoTokenizer.from_pretrained(cfg.ar_model if cfg.en_mode != "en_only" else EN_MODELS["mentalbert"])
    tok_en, h_en, h_en_test, h_en_train = None, None, None, None
    en = list(en_texts) if en_texts is not None else None
    if cfg.en_mode == "shuffled":
        perm = derangement(N, 7); en = [en[i] for i in perm]
    if cfg.en_mode in ("mentalbert", "bert", "shuffled"):
        key = "bert" if cfg.en_mode == "bert" else "mentalbert"
        if cfg.freeze_en:
            h_en = precompute_en(en, key, cfg.max_len)
            if test_en_texts is not None: h_en_test = precompute_en(list(test_en_texts), key, cfg.max_len)
            if train_en_texts is not None: h_en_train = precompute_en(list(train_en_texts), key, cfg.max_len)
        else:
            tok_en = AutoTokenizer.from_pretrained(EN_MODELS[key])
    if cfg.en_mode == "en_only":                       # MentalBERT fine-tuned on translations only
        ar = list(en_texts)
    collate = make_collate(tok_ar, tok_en, cfg.max_len)
    res = {"oof_logits": {}, "mc_samples": None, "labels": labels, "y": y}
    mc_all = np.zeros((mc_T, N, C)) if mc_T else None
    for s_i, seed in enumerate(seeds):
        oof = np.zeros((N, C)); done = set()
        part = f"{save_dir}/partial_seed{seed}.npz" if save_dir else None
        if part and resume and os.path.exists(part):
            z = np.load(part); oof = z["oof"]; done = set(int(d) for d in z["done"])
            if mc_T and s_i == 0 and "mc" in z.files: mc_all = z["mc"]
            print(f"[cv] seed={seed}: resuming, folds already done = {sorted(done)}")
        for k in np.unique(folds):
            if int(k) in done:
                continue
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            ar_tr = ar if train_ar_texts is None else list(train_ar_texts)
            ar_te = ar if test_ar_texts is None else list(test_ar_texts)
            en_tr = None if (tok_en is None) else (en if train_en_texts is None else list(train_en_texts))
            en_te = None if (tok_en is None) else (en if test_en_texts is None else list(test_en_texts))
            ds_tr = PostDS(ar_tr, y, tr, h_en if h_en_train is None else h_en_train, en_tr)
            ds_te = PostDS(ar_te, y, te, h_en if h_en_test is None else h_en_test, en_te)
            model = train_fold(cfg, ds_tr, collate, C, N, y[tr], seed)
            lg, mc = predict(model, ds_te, collate, mc_T if s_i == 0 else 0)
            oof[te] = lg
            if mc is not None: mc_all[:, te] = mc
            if save_dir and save_models and s_i == 0:
                sd = {kk: (v.half() if v.is_floating_point() else v) for kk, v in model.state_dict().items()}
                torch.save(sd, f"{save_dir}/fold{k}_seed{seed}.pt")
            done.add(int(k))
            if part:
                np.savez(part, oof=oof, done=np.array(sorted(done)), **({"mc": mc_all} if (mc_T and s_i == 0) else {}))
            print(f"[cv] seed={seed} fold={k} acc={(lg.argmax(1) == y[te]).mean():.4f}")
            del model; torch.cuda.empty_cache()
        res["oof_logits"][seed] = oof
    res["mc_samples"] = mc_all
    if save_dir:
        np.savez(f"{save_dir}/oof.npz", y=y, folds=folds, labels=np.array(labels),
                 **{f"logits_seed{s}": v for s, v in res["oof_logits"].items()},
                 **({"mc": mc_all} if mc_T else {}))
    return res


def ensemble_probs(res):
    """Seed ensemble (Eq. 5): average softmax of K seeds -> (N,C) and stacked (K,N,C)."""
    P = np.stack([torch.softmax(torch.tensor(v), -1).numpy() for v in res["oof_logits"].values()])
    return P.mean(0), P


def load_fold_model(cfg, path, n_classes, n_posts, attn_impl="eager"):
    """attn_impl='eager' is needed for output_attentions (attention rollout)."""
    m = BiView(cfg, n_classes, n_posts, attn_impl=attn_impl).to(DEV)
    sd = torch.load(path, map_location=DEV)                       # fp16 tensors are cast back to fp32
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}); m.eval()
    return m


# ---------------------------------------------------------------------------
# Explainability (E8): attention rollout (Eq. 10), IG, faithfulness
# ---------------------------------------------------------------------------
@torch.no_grad()
def rollout_words(model, tok_ar, text, h_en_vec=None, max_len=160, top_k=5):
    """Word-level attention rollout over whitespace words of `text`.
    Returns [(word, score), ...] sorted, plus predicted probs."""
    words = text.split()
    enc = tok_ar([words], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
    b = {"input_ids": enc["input_ids"].to(DEV), "attention_mask": enc["attention_mask"].to(DEV), "pid": torch.tensor([0], device=DEV)}
    if h_en_vec is not None: b["h_en"] = h_en_vec.view(1, -1).to(DEV)
    logits, att = model(output_attentions=True, **b)
    L = att[0].shape[-1]; R = torch.eye(L, device=DEV)
    for A in att:                                   # A: (1, heads, L, L)
        Q = 0.5 * A[0].mean(0) + 0.5 * torch.eye(L, device=DEV)
        Q = Q / Q.sum(-1, keepdim=True)
        R = Q @ R
    cls_row = R[0].cpu().numpy()
    wid = enc.word_ids(0); scores = {}
    for pos, w in enumerate(wid):
        if w is not None:
            scores[w] = scores.get(w, 0.0) + float(cls_row[pos])
    ranked = sorted(((words[w], s) for w, s in scores.items()), key=lambda x: -x[1])
    return ranked[:top_k], torch.softmax(logits.float(), -1)[0].cpu().numpy()


def keyword_hit_rate(top_words_list, pred_labels, kw, normalize, min_len=3):
    """Share of posts whose top-k rollout words cover a collection keyword of the
    predicted class: every content token (>= min_len chars) of the keyword must be
    among the top-k words. Short function words (e.g., "مو") are ignored."""
    hits = 0
    for words, lab in zip(top_words_list, pred_labels):
        top = {normalize(w) for w, _ in words}
        for k in kw.get(lab, []):
            content = [t for t in k.split() if len(t) >= min_len]
            if content and all(t in top for t in content):
                hits += 1
                break
    return hits / max(1, len(pred_labels))


@torch.no_grad()
def _prob_of(model, tok_ar, words, cls_idx, h_en_vec=None, max_len=160):
    if not words: words = [tok_ar.unk_token]
    enc = tok_ar([words], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
    b = {"input_ids": enc["input_ids"].to(DEV), "attention_mask": enc["attention_mask"].to(DEV), "pid": torch.tensor([0], device=DEV)}
    if h_en_vec is not None: b["h_en"] = h_en_vec.view(1, -1).to(DEV)
    return float(torch.softmax(model(**b)[0].float(), -1)[0, cls_idx])


def faithfulness(model, tok_ar, text, top_words, cls_idx, h_en_vec=None):
    """ERASER-style comprehensiveness and sufficiency on the Arabic view
    (English view held fixed at the original translation)."""
    words = text.split(); top = {w for w, _ in top_words}
    p = _prob_of(model, tok_ar, words, cls_idx, h_en_vec)
    p_wo = _prob_of(model, tok_ar, [w for w in words if w not in top], cls_idx, h_en_vec)
    p_only = _prob_of(model, tok_ar, [w for w in words if w in top], cls_idx, h_en_vec)
    return {"comprehensiveness": p - p_wo, "sufficiency": p - p_only}


def integrated_gradients_words(model, tok_ar, text, cls_idx, h_en_vec=None, steps=50, top_k=5, max_len=160):
    """Optional: requires `pip install captum`. Word-level IG on Arabic input embeddings."""
    from captum.attr import LayerIntegratedGradients
    words = text.split()
    enc = tok_ar([words], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
    ids, mask = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
    base = ids.clone(); special = torch.tensor(tok_ar.all_special_ids, device=DEV)
    base[~torch.isin(base, special)] = tok_ar.pad_token_id
    hv = None if h_en_vec is None else h_en_vec.view(1, -1).to(DEV)

    def f(input_ids):
        n = input_ids.shape[0]
        b = {"input_ids": input_ids, "attention_mask": mask.expand(n, -1), "pid": torch.zeros(n, dtype=torch.long, device=DEV)}
        if hv is not None: b["h_en"] = hv.expand(n, -1)
        return torch.softmax(model(**b)[0].float(), -1)[:, cls_idx]
    lig = LayerIntegratedGradients(f, model.ar.embeddings)
    attr = lig.attribute(ids, baselines=base, n_steps=steps).sum(-1)[0].detach().cpu().numpy()
    wid = enc.word_ids(0); scores = {}
    for pos, w in enumerate(wid):
        if w is not None: scores[w] = scores.get(w, 0.0) + float(attr[pos])
    return sorted(((words[w], s) for w, s in scores.items()), key=lambda x: -x[1])[:top_k]


# ---------------------------------------------------------------------------
# External prediction (E6): average the 5 fold models (+ MC dropout)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_external(cfg, model_paths, ext_ar, ext_en=None, n_classes=9, n_posts=1, mc_T=20):
    tok_ar = AutoTokenizer.from_pretrained(cfg.ar_model)
    h_en = precompute_en(list(ext_en), "bert" if cfg.en_mode == "bert" else "mentalbert", cfg.max_len) \
        if cfg.en_mode in ("mentalbert", "bert") else None
    collate = make_collate(tok_ar, None, cfg.max_len)
    ds = PostDS(list(ext_ar), np.zeros(len(ext_ar), dtype=int), np.arange(len(ext_ar)), h_en)
    det, mcs = [], []
    for p in model_paths:
        m = load_fold_model(cfg, p, n_classes, n_posts)
        lg, mc = predict(m, ds, collate, mc_T)
        det.append(torch.softmax(torch.tensor(lg), -1).numpy())
        if mc is not None: mcs.append(mc)
        del m; torch.cuda.empty_cache()
    out = {"fold_ensemble_probs": np.mean(det, 0), "fold_member_probs": np.stack(det)}
    if mcs: out["mc_probs"] = np.concatenate(mcs).mean(0); out["mc_samples"] = np.concatenate(mcs)
    return out
