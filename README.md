# 🎬 Anime Recommender: Two-Stage Hybrid Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![Machine Learning](https://img.shields.io/badge/ML-Surprise%20%7C%20Scikit--Learn-yellow)

An interactive anime recommendation system implementing a **Two-Stage Hybrid Architecture** and a shared, reproducible ranking benchmark:

* Stage 1: Collaborative Filtering (Recall)
* Stage 2: Content-Based Re-ranking (Precision Optimization)

Compare four ranking strategies on the same unseen candidates, inspect recommendation scores, and measure their performance under a train-only warm-start holdout. This is a portfolio/demo application, not a production-serving cluster.

---

# 🌐 Demo (Toy Mode)

![System interface](docs/page.png)

**Try the [Hugging Face Space](https://huggingface.co/spaces/AlyxWang/Anime-Recommender)** for the hosted demo. On December 27, 2026, it reported a scheduling error. If the Space is unavailable, use the [local quick start](#quick-start---no-dataset-required) below to run the app independently of the hosted service.

The demo uses five fictional titles and two synthetic user histories; all four strategies run without a dataset download. Provide local CSV files for real catalogue recommendations. The existing screenshots below illustrate earlier UI versions; the upgraded UI exposes the active strategy and ranking scores.

---

# 🧠 System Architecture

## Two-Stage Recommendation Pipeline

```
User
  ↓
Collaborative Filtering (Top-M Recall)
  ↓
Content-Based Re-Ranking
  ↓
Final Top-N Recommendations
```

---

## Stage 1: Candidate Generation (Recall)

* Algorithm: Item-Item KNN (Surprise)
* Input: User-Item interaction matrix
* Output: Top-M candidate items
* Goal: Retrieve a promising shortlist from unseen candidates; current item-item KNN evaluates the full unseen catalogue before selecting Top-M

---

## Stage 2: Content-Based Re-Ranking

* Text Features:

  * TF-IDF (ngram 1–2)
  * Synopsis + metadata
* Dimensionality Reduction:

  * Truncated SVD
* Numeric Features:

  * Episodes only (catalogue Score, Members and Favorites are not ranking features; they may contain held-out interactions)
* Ranking:

  * Cosine similarity

Goal: Rerank the retrieved shortlist by cosine similarity to a liked-item profile. The benchmark measures whether this actually improves rankings; a hybrid is not guaranteed to win.

---

# ✨ Technical Highlights

## Robust Data Handling

* Automatic fallback to toy dataset
* Safe handling of missing values
* Numeric coercion + NaN replacement
* Dynamic TF-IDF parameter adaptation

---

## Evaluation Framework

The CLI compares observed popularity, content cosine, item-item collaborative filtering, and two-stage hybrid using one deterministic per-user positive holdout.

* Macro Precision@K, Recall@K, Hit Rate@K, nDCG@K and unique item coverage
* Duplicate user-item pairs are consolidated before splitting; selected users retain training history and a positive rating.
* Train-only interactions for popularity, CF estimates, liked-item profile and exclusion.
* All models share identical users, unseen catalogue candidate pool, held-out positives and tie-breaking.
* JSON report includes configuration, evaluated-user count, train/test counts, and limitations.
* Same ranking functions power the Streamlit UI and the benchmark.

---

## Engineering Features

* Streamlit ranking lab: four strategies, user history metrics, real score columns, fallback explanations
* Model caching
* Configurable parameters
* Dockerized deployment
* HuggingFace Spaces deployment
* Binary file handling

---

# 📊 Historical Evaluation Results

Saved outputs from [the exploratory evaluation notebook](notebooks/AnimeRecommender.ipynb), rounded to four decimal places:

| Model                  | Precision@10 | Recall@10  | HitRatio@10 |
| ---------------------- | ------------ | ---------- | ----------- |
| Content (Genres/Type/Episodes) | 0.3000 | 0.1140 | 0.6154 |
| Content (TF-IDF + SVD) | 0.5077 | 0.1807 | 0.9231 |
| CF Only                | 0.1778       | 0.0500     | 0.4815      |
| Hybrid (Two-Stage)     | 0.5750       | 0.1916     | 1.0000      |

These runs used exploratory configurations and are not a verified, controlled comparison of the upgraded app. The original data and outputs have not been rerun. Use the new CLI below to generate a fresh report under a documented common protocol.

---

# 📸 UI Preview

### Content-Only Mode

![Content](docs/Content-only.png)

### Hybrid Mode

![Hybrid](docs/Hybrid.png)

---

# 📂 Project Structure

```
Anime-Recommender/
│
├── src/
│   ├── app.py
│   ├── content_model.py
│   ├── collaborative_model.py
│   ├── app_helpers.py
│   ├── data_loader.py
│   ├── ranking.py        # shared serving/evaluation pipeline
│   ├── evaluation.py     # offline benchmark and metrics
│   └── tests/
│
├── data/ (excluded)
├── docs/
├── notebooks/
├── reports/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# 🚀 Getting Started

## Quick start - no dataset required

Use Python 3.10–3.12 (the Dockerfile uses Python 3.10).

```bash
git clone https://github.com/jokerwolf0917/Anime-Recommender.git
cd Anime-Recommender

python -m venv venv
source venv/bin/activate   # Windows PowerShell: venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
streamlit run src/app.py
```

Open the app at `http://localhost:8501`. With no dataset files, it opens in synthetic toy mode. Click **Recommend (toy)** to see recommendations for the default synthetic user (ID 10).

## Full dataset (optional)

Download the Anime Recommendation Database 2020 from Kaggle and place these files under the project root:

```
data/anime.csv
data/anime_with_synopsis.csv  # optional
data/rating_complete.csv
```

Restart the app after updating local files and choose Hybrid, Content-only, Collaborative filtering or Popularity. The full ratings file is large; the default fast CF option samples training pairs to limit cost while the loaded user history drives profile/exclusion. The popularity mode uses the count of distinct observed raters, not the catalogue Members column.

In the result table, **CF estimate** is a predicted 1–10 rating (possibly the model's global-mean fallback), **CF retrieval rank** is the position before hybrid re-ranking, and **Content cosine** is a similarity rather than a probability. Content falls back to popularity when there is no usable liked-item profile; hybrid falls back to CF. Each result discloses the strategy actually used.

---

## Docker Deployment

```bash
docker compose up --build
```

Access:

```
http://localhost:8501
```

---

# ⚙️ Configurable Parameters

From UI:

* Hybrid / Content-only / Collaborative filtering / Popularity
* Like threshold
* CF candidate size (Top-M)
* Top-N output
* Sample training size

---

# 🧪 Offline Evaluation and Tests

The [evaluation notebook](notebooks/AnimeRecommender.ipynb) contains the original exploratory experiments. Open it with Jupyter from the `notebooks/` directory after preparing the full dataset. The notebook can require substantial memory and time.

Run a reproducible benchmark on the supplied artificial fixture:

```bash
python -m src.evaluation --demo --top-n 3 --candidate-size 6 --seed 42 --output synthetic-report.json
```

This sample is a functional check, **not evidence of accuracy on real anime preferences**. At seed 42 it evaluates 12 synthetic users, holding out 12 positive interactions from 60 unique user-item pairs (48 training pairs).

Benchmark a locally available dataset (no automatic download):

```bash
python -m src.evaluation --anime data/anime.csv --ratings data/rating_complete.csv \
  --synopsis data/anime_with_synopsis.csv --top-n 10 --candidate-size 200 \
  --max-users 100 --seed 42 --output ranking-report.json
```

Omit `--synopsis` if unavailable. Item-item KNN training scales quadratically with catalogue size and the full ratings file can be expensive to load. For a smoke run, pass `--ratings-limit 100000` to constrain input to the first N rows; this is not a representative random sample. `--max-users` limits evaluated users, not CF training data. `--max-users 0` evaluates every eligible user.

**Protocol:** invalid ratings/IDs are removed and repeated user-item ratings averaged before seeded selection. A user is eligible when at least two accepted “liked” ratings exist and at least `--min-train` interactions can remain. Only positives from evaluated users are held out, leaving at least one positive in training; other users remain train-only. The CLI fits CF and popularity on training only and computes each evaluated profile from the same user's training history. All unseen catalogue IDs are eligible, including items lacking CF support; insufficient collaborative evidence may use Surprise's fallback estimate and is not removed from one model's candidate pool.

The JSON contains all parameters and counts, each model's macro user averages, unique recommendation count and coverage against the catalogue and the union of eligible candidate IDs. Precision divides hits by K even with fewer than K candidates. nDCG credits a relevant item only once. Hybrid shortlisting is part of the algorithm, not a different evaluation candidate pool.

This is a **random warm-start positive holdout**, not chronological evaluation, cold-start user evaluation or cross-validation. A timestamped dataset would enable temporal splits; user-grouped splits measure a different, new-user problem. To tune candidate size or other hyperparameters, use a separate validation split or inner fold and keep the final test split fixed; do not pick the best test result and report it as independent evidence. No full-dataset benchmark has yet been rerun for this upgrade.

To run the unit tests (no Kaggle dataset required):

```bash
python -m pip install pytest
python -m pytest src/tests
```

---

# 📌 Why Two-Stage Matters

Single CF:

* Poor explainability
* Cold start issues

Single Content:

* No collaborative signals

Two-Stage:

* Combines collaborative retrieval and content re-ranking
* Offers interpretable retrieval rank and similarity
* Performance trade-offs depend on data and candidate size; measure with the shared benchmark

This architecture is widely used in:

* Netflix
* Amazon
* YouTube
* Spotify

---

# 🛠 Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Surprise
* Streamlit
* Docker
* HuggingFace Spaces

---

# 🎯 Learning Outcomes

This project demonstrates:

* Recommender system design
* Feature engineering
* Ranking metrics
* Offline evaluation protocol
* Docker deployment
* Production-style ML app architecture

---

# 📜 License

MIT License

---

# 👤 Author

GitHub:
[https://github.com/jokerwolf0917](https://github.com/jokerwolf0917)

Hugging Face Space (hosted demo):
[https://huggingface.co/spaces/AlyxWang/Anime-Recommender](https://huggingface.co/spaces/AlyxWang/Anime-Recommender)

---

# 📌 Final Note

This project is structured as a production-style ML system, not just a notebook experiment.

It covers:

* Algorithm design
* Evaluation
* Engineering
* Deployment
* UI interaction
