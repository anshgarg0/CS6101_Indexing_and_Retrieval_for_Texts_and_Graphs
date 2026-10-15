
# CS6101 PA2: Approximate Nearest Neighbour Search with Vamana
Ansh Garg (24B1066) , Sparsh Gupta (24B1043) , Medhansh Verma (24B0948) , Jovita Bhasin (24B0939)

## 0. Setup
- Machine: Intel Core Ultra 9 185H, 22 hardware threads; WSL2 Ubuntu 22.04.
- Software: Python 3.11, NumPy, pandas, FAISS 1.15.1, Numba 0.68, scikit-learn 1.9.1.
- Data sources: SIFT1M from Hugging Face `fzliu/sift1m` (SHA-256 checked); Cohere embeddings from
  `CohereLabs/beir-embed-english-v3` 
- Timing protocol (all methods): 1 thread, one query per call, 1,000 fixed timing queries (seed 2026), 100 warm-up
  queries, median of 3 runs; recall over all queries; index loading excluded.
- Code: notebooks 01–04, `helpers.py`, `vamana_fast.py`.

## 1. Dataset preparation
<dataset summary table>. PCA: scikit-learn, covariance_eigh, fitted on 200,000 random corpus vectors (seed 0), same
transform for the queries, float32, L2-normalised. Ground truth: exact FAISS top-100 on the 128-d vectors.

## 2. Part 1: exact search and HNSW
<3 tables + the M/efConstruction table + 3 plots + the summary from Notebook 2 section 4>

## 3. Part 2: Vamana
- Implementation: GreedySearch, RobustPrune, BuildVamana in plain Python, plus a Numba version proven identical
  (0 mismatches; edge-for-edge equal with batches of 1).
- Implementation facts: <the Notebook 3, 5.4 list>. Deviation: batch-parallel construction (no recall loss, 4.9).
- Scaling: <table> → predictions vs measured.
- Build statistics: <table>; max out-degree = R verified.
- One SIFT100K query: <3.2 output>.

## 4. Part 3a: parameter study on SIFT100K
<graphs table, operating-point table, cost table, both plots, the discussion from Notebook 3 section 6.6>

## 5. Part 3b: Vamana vs HNSW vs exact
<3 compact tables, 3 plots, head-to-head ratios, the discussion from Notebook 4 section 2.5>

## 6. LLM usage
Every chat used, what it was used for, and its shareable link:
need to add here
