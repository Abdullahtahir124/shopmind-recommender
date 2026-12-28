# ShopMind: E-Commerce Product Recommendation System

Data Mining project, DS-01, Institute of Space Technology
**Group:** Abdullah Tahir, Sidra Noor, Haleema Mudassar

ShopMind is an online video-game store where every shelf is produced by an algorithm from the course.
Its **Algorithm Lab** page shows how each algorithm performed. Data: **Amazon Reviews 2023** (McAuley Lab, UCSD), category `Video_Games`.

| Lecture | Where it is used | Code |
|---|---|---|
| L2 Know your data | attribute types, central tendency, five-number summary, boxplots, sparsity, long tail | `recsys/eda.py`, notebook 01 |
| L3 Preprocessing | cleaning, k-core reduction, integration, min-max / z-score, binning, chi-square, correlation, PCA, stratified sampling | `recsys/data.py`, `recsys/segments.py`, notebooks 01 + 04 |
| L4 Apriori | frequent itemsets, level by level, with pruning | `recsys/association.py`, notebook 02 |
| L5 FP-Growth | FP-tree + conditional trees, "Frequently bought together" | `recsys/association.py`, notebook 02 |
| L6 Decision tree | entropy / information gain, depth (pre-pruning) chosen by 5-fold CV, readable rules | `recsys/classify.py`, notebook 04 |
| L7 KNN | k nearest users / items, KNN regression, KNN classifier, choosing k by K-fold CV | `recsys/models.py`, `recsys/classify.py` |
| L8 Naive Bayes | "will the shopper like it?" from scratch, Laplace smoothing, checked against sklearn | `recsys/classify.py`, notebook 04 |
| L9 Unsupervised learning | K-Means from scratch (SSE elbow, silhouette), hierarchical clustering + dendrogram; Jaccard, cosine, centred cosine, Euclidean | `recsys/segments.py`, `recsys/similarity.py`, notebook 04 |
| L10 Evaluation | RMSE, MAE, confusion matrix, accuracy, precision, recall, specificity, F1, balanced accuracy, ZeroR baseline, precision@10, recall@10, holdout + K-fold CV | `recsys/evaluation.py`, notebooks 03 + 04 |
| L11 Recommender systems | popularity, content-based (TF-IDF), user-user CF, item-item CF, global baseline + CF, hybrid | `recsys/models.py`, notebooks 02 + 03 |
| L12 PageRank | co-purchase graph, power iteration, teleports, topic-specific + personalised PageRank | `recsys/pagerank.py`, notebook 01 |

All algorithms are **written from scratch**. `tests/test_algorithms.py` checks them against the lecture's worked
example (sim = 0.41 / 0.59, prediction = 2.6) and against `mlxtend` and `networkx`; notebook 04 checks K-Means and
Naive Bayes against scikit-learn. **All 12 lectures are used.**

---

## Live demo (Streamlit)

**Live app:** LIVE_DEMO_URL

The Streamlit app (`streamlit_app.py`) is the deployed demo. It has seven pages:
* **Store:** pick a shopper. The hero shows their taste (TF-IDF profile) and K-Means segment, and you can switch between 7 recommenders.
* **Build your taste:** pick games you like and get live recommendations (item-item CF + content similarity + association rules).
* **Browse** and **Product:** search and filter, then see bundles (lift, confidence, support), CF neighbours and content neighbours.
* **Cart:** "frequently bought together" suggestions found live from the FP-Growth rules.
* **Algorithm Lab:** data, recommender comparison, rule explorer with sliders, PageRank graph plus a live β playground,
  segments (PCA map) and classifiers.
* **About:** the team and the lecture-by-lecture map.

Run it locally: double-click `run_streamlit.bat`, or run `streamlit run streamlit_app.py` (opens http://localhost:8501).

**Deploying (Streamlit Community Cloud):** push this folder to a public GitHub repository. Then go to
share.streamlit.io → *Create app* → choose the repository, branch `main` and main file `streamlit_app.py` → *Deploy*.

## Results on the real data (Video_Games, Amazon Reviews 2023)

42,261 shoppers × 2,999 products, 343,394 ratings (99.73% of the utility matrix is empty).
20% of every shopper's ratings were hidden for testing.

| Model | RMSE | MAE | Precision@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|---|---|
| Popularity | 1.0994 | 0.8230 | 0.65% | 5.29% | 6.4% |
| Global Baseline | 1.0184 | 0.6747 | 0.06% | 0.60% | 0.6% |
| Global Baseline (regularised) | 0.9925 | 0.6949 | 0.08% | 0.73% | 0.8% |
| Content-Based | 1.0499 | 0.6898 | 0.83% | 6.90% | 7.8% |
| User-User CF | 1.0425 | 0.6777 | 0.86% | 6.90% | 8.5% |
| Item-Item CF | 1.0789 | 0.8074 | 0.50% | 3.74% | 4.9% |
| Item-Item CF + Baseline | 0.9893 | 0.6903 | 0.48% | 3.54% | 4.7% |
| Personalised PageRank | n/a | n/a | 1.26% | 10.51% | 12.0% |
| Hybrid | 0.9943 | 0.6813 | 1.06% | 8.37% | 10.0% |

* **Best rating prediction:** global baseline + item-item CF (with a regularised baseline and shrinkage).
* **Best top-10 lists:** personalised PageRank, then the hybrid model.
* **Association rules:** 41,081 baskets, 5,346 frequent itemsets, 3,608 rules. FP-Growth took 0.999 s and Apriori 27.298 s, with identical results.

* **Shopper segments (K-Means, k = 5):** Casual Video Games fans (8%), Critical PC fans (22%), Happy Nintendo Switch fans (9%), Casual PlayStation 4 fans (22%), Happy Legacy Systems fans (39%).
* **Will they like it?** ZeroR has 81.6% accuracy but 50% balanced accuracy; best model: Decision tree (entropy, depth 4) with 72.8% balanced accuracy.

## 1. Setup (once): double-click `setup.bat`

You need **Python 3.10+ (or Anaconda)** and **Node.js 18+** (LTS from https://nodejs.org).
`setup.bat` installs the Python packages (`requirements.txt`) and the website packages (`npm install`).

## 2. Start the website: double-click `start.bat`

This opens two windows (API and website; keep them open) and then your browser at **http://localhost:3000**.
The results in `artifacts/` are already computed from the real data, so the website works immediately.
API docs: http://localhost:8000/docs

Manual way:
```bash
python -m uvicorn backend.main:app --port 8000      # terminal 1, project folder
cd frontend && npm run dev                          # terminal 2
```

## 3. Re-run the data-mining pipeline (optional, about 5 min): double-click `run_pipeline.bat`

This reads `data/raw/Video_Games.csv.gz` (the official 5-core ratings) and `data/raw/meta_Video_Games.jsonl.gz` (product metadata),
then rebuilds `data/processed/` and `artifacts/`. Restart `start.bat` afterwards. Manual way:
`python -m recsys.pipeline --review-file data/raw/Video_Games.csv.gz --meta-file data/raw/meta_Video_Games.jsonl.gz`

If the files are missing, `python -m recsys.pipeline` downloads them, or you can get them from https://amazon-reviews-2023.github.io
(the "meta" link for Video_Games, plus the Video_Games link on the "Pure IDs (5-Core)" page).

## 4. Notebooks (one per member)

Run notebook 01 first: it creates `data/processed/`, which notebooks 02 and 03 use.

| Notebook | Member | Content |
|---|---|---|
| `01_data_eda_pagerank_Abdullah.ipynb` | Abdullah Tahir | download, know your data, preprocessing, PageRank |
| `02_content_association_Sidra.ipynb` | Sidra Noor | popularity, content-based filtering, Apriori, FP-Growth, rules |
| `03_cf_evaluation_Haleema.ipynb` | Haleema Mudassar | similarity, user-user CF, item-item CF, global baseline, choosing k, evaluation |
| `04_segments_classification_Group.ipynb` | Whole group | K-Means shopper segments, PCA map, dendrogram, decision tree / Naive Bayes / KNN classification |

The notebooks are saved **with their outputs from the real data**. The charts are saved in `report/figures/` for the report and slides.

## 5. Check the algorithms

```bash
python tests/test_algorithms.py
```

`tests/make_sample_data.py` makes a small **fake** dataset in the same file format, for testing without internet:
`python tests/make_sample_data.py` then
`python -m recsys.pipeline --review-file data/sample/Sample.jsonl.gz --meta-file data/sample/meta_Sample.jsonl.gz --category Sample`.
**Never use fake-data numbers in the report.**

---

## How it works

```
Amazon .jsonl.gz ──► recsys/data.py (clean, 5-core, top 3,000 products, prices)
                         │
           ┌─────────────┼───────────────────────────────┐
           ▼             ▼                               ▼
   models.py        association.py                  pagerank.py
   popularity       Apriori + FP-Growth             co-purchase graph
   content-based    → rules (support,               power iteration
   user-user CF       confidence, lift)             topic / personalised
   item-item CF                                          │
   baseline + CF ── evaluation.py (RMSE, P@10, CV for k) │
           └─────────────┬───────────────────────────────┘
                         ▼
             artifacts/*.json  ──►  FastAPI (backend/main.py)  ──►  Next.js store (frontend/)
```

**Website pages**
* **Store:** pick a shopper. The hero shows their taste (content-based profile terms). "Picked for you" can be switched between all 7 algorithms,
  each recommendation explains itself ("Because you liked …"), and there are trending shelves (PageRank) and best sellers.
* **Product page:** frequently bought together (lift, confidence, support), "shoppers also liked" (item-item CF) and similar by description (TF-IDF).
* **Cart:** suggestions update live from the association rules as products are added.
* **Algorithm Lab:** data stats, the model comparison table and charts, confusion matrix, k selection, all algorithms side by side,
  Apriori vs FP-Growth, a rule explorer, PageRank convergence and graph, shopper segments (PCA map) and the classifiers.
* **Design:** dark, frosted-glass interface; each shopper's K-Means segment is shown in the store's hero.

**Design decisions to explain in the viva**
* A *basket* is the set of products a shopper rated 4★ or more (Amazon reviews have no order IDs).
* The PageRank edge A → B means "a shopper bought B right after A".
* The data is 99.7% empty, so two standard fixes are used (lecture formula = parameter 0, shown in notebook 03):
  a **regularised baseline** b = Σ(r − μ)/(n + 3), and **shrinkage** of the neighbour correction Σ s·(r − b)/(Σ s + 1).
  Without them, item-item CF + baseline was worse than the baseline alone (RMSE 1.105 vs 1.018).
* Rating prediction otherwise follows the lecture formulas. For the **top-10 ranking**, each model multiplies the predicted rating by a
  confidence weight `sum_sims / (sum_sims + 2)`, so a 5★ prediction from one weak neighbour does not beat a 4.5★ prediction from many strong ones.
* The best RMSE model is not always the best top-10 model: RMSE measures stars, top-N measures what people actually pick.
