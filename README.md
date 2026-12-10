# crossmentalnet-arabic-symptom-classification

Code and results for the article:

> Jaffali, S., Khelifi, N., Alaya, B. *Calibrated and Explainable Cross-Lingual Transformer Fusion for Trustworthy Multi-Symptom Mental Health Screening from Arabic Social Media Text.* Arabian Journal for Science and Engineering (under revision, manuscript AJSE-D-26-14658).

The task is **post-level classification** of Arabic tweets into nine symptom categories mapped to the item domains of the PHQ-9. It is **not** a clinical screening instrument: the labels come from keyword-based distant supervision and are not clinically validated, and no output of this code should be used to assess a person.

## Contents

- **Benchmark** of 16 models (6 classical TF–IDF, 3 embedding-based, 2 transformer, 2 hybrid, and the proposed AraMentalNet-A, AraMentalNet-M and CrossMentalNet) on a leakage-audited corpus, with identical five-fold splits for every model.
- **Revision run**: paired statistical tests, an ablation of the English view of CrossMentalNet, a group-aware leakage sensitivity analysis, and a matched comparison of Monte Carlo dropout and a deep ensemble for calibration.
- **Duplicate audit and translation-quality checks** (`code/revision_experiments.py`).

## Data

| Dataset | Link | Use |
|---|---|---|
| Source corpus (Maghraby and Ali) | https://doi.org/10.17632/myrb2gky8w.1 | 1,229 rows; 1,221 after dropping empty rows |
| Deduplicated corpus (1,066 posts, CC BY 4.0) | https://www.kaggle.com/datasets/jaffalisoufiene/corpus-dedup | All experiments |

Post texts are not copied into this repository; the notebooks read them from the datasets above. English versions of the posts were produced once with `Helsinki-NLP/opus-mt-ar-en` (default generation settings, maximum length 160 tokens).

## Repository layout

| Path | Contents | Article |
|---|---|---|
| `notebooks/benchmark-group-a.ipynb` | Classical TF–IDF models: Linear SVM, Random Forest, Gradient Boosting, Decision Tree, k-NN, Multinomial NB | Table 3 |
| `notebooks/benchmark-group-b.ipynb` | Embedding-based CNN, BiLSTM, CNN–BiLSTM | Table 3 |
| `notebooks/benchmark-group-c.ipynb` | AraBERT and MARBERT fine-tuning | Table 3 |
| `notebooks/benchmark-group-d.ipynb` | Hybrid AraBERT–BiLSTM and MARBERT–CNN | Table 3 |
| `notebooks/re-run-aramentalnet.ipynb` | AraMentalNet-A, AraMentalNet-M and CrossMentalNet (Eqs. 1–2) | Table 3 |
| `notebooks/calibrated-cross-mentalnet.ipynb` | Revision run: duplicate audit, paired tests, ablation, group-aware sensitivity, matched calibration, per-symptom results | Tables 1, 2, 4, 5, 6, 8; Figures 3, 4 |
| `code/trust_utils.py` | Loading, Arabic normalization, duplicate audit, folds, metrics, statistics, calibration | — |
| `code/train_transformers.py` | Model, training, MC dropout, seed ensembles, attention rollout (revision run) | — |
| `code/keywords_template.json` | Keyword lists used by exploratory analyses in the revision notebook | — |
| `code/revision_experiments.py` | Re-deduplication at stricter thresholds (0.85, 0.80) and translation-quality check | Section 6 |
| `results/` | Output tables (CSV, JSON), fold assignment (`folds.npz`) and figures of the revision run | — |

**Folds.** Every model uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the deduplicated corpus in its released row order. The assignment is saved in `results/folds.npz` (key `main`).

**Revision run.** The revision notebook re-trains the transformer-based and classical models with one code base on the identical folds. Its settings differ slightly from the benchmark notebooks: the Arabic input is normalized, training uses mixed precision, the AraMentalNet head adds a 256-dimensional projection, the CrossMentalNet fusion head has no ReLU, and the classical models use unigram-to-trigram TF–IDF features with balanced class weights. Appendix Table A1 of the article lists all settings.

The revision notebook also contains exploratory analyses that are not reported in the article (keyword lookup and keyword masking, explanation faithfulness, external validation). They are kept for completeness.

## Reproducing the results

The runs in the article used Kaggle notebooks with one NVIDIA T4 GPU.

1. **Inputs.** Add to a Kaggle notebook (GPU on):
   - the deduplicated corpus dataset;
   - local copies of `aubmindlab/bert-base-arabertv2`, `UBC-NLP/MARBERT` and `mental/mental-bert-base-uncased` (MentalBERT is gated on Hugging Face: accept its terms first);
   - the `code/` folder of this repository, uploaded as a Kaggle dataset.
2. **Benchmark (Table 3).** Run the four `benchmark-group-*` notebooks and `re-run-aramentalnet.ipynb`. Groups C and D and the AraMentalNet notebook need a GPU.
3. **Revision analyses.** Open `calibrated-cross-mentalnet.ipynb`, set the paths in the *Configuration* cell, and run the cells in order. The transformer runs take about 3–4 hours on one T4; finished runs are saved and skipped when the notebook is run again.
4. **Optional checks** (from a terminal or, with `main("...")`, from a notebook cell):

   ```bash
   # Re-deduplicate at stricter thresholds
   python code/revision_experiments.py dedup --csv <full corpus CSV>

   # Retrain CrossMentalNet and its Arabic-only variant on a stricter corpus
   python code/revision_experiments.py ablation --csv revision_out/corpus_thr0.80.csv \
       --variants cross arabic_only --marbert <MARBERT folder> --mentalbert <MentalBERT folder>

   # Translation quality (LaBSE similarity and a sample for human rating)
   python code/revision_experiments.py mtqa --csv <deduplicated corpus CSV> --en_col en
   ```

   Results are written to `revision_out/`.

## Installation outside Kaggle

```bash
git clone https://github.com/Jaffali/crossmentalnet-arabic-symptom-classification.git
cd crossmentalnet-arabic-symptom-classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is needed for the transformer models. TensorFlow is needed only for the embedding-based baselines (benchmark group B).

## Citation

Please cite the article and the source dataset (see `CITATION.cff`).

## License

Code: MIT (see `LICENSE`). Data: see the licenses of the datasets linked above.
