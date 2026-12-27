# 🎬 Anime Recommender: Two-Stage Hybrid Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![Machine Learning](https://img.shields.io/badge/ML-Surprise%20%7C%20Scikit--Learn-yellow)

A production-style anime recommendation system implementing a **Two-Stage Hybrid Architecture**:

* Stage 1: Collaborative Filtering (Recall)
* Stage 2: Content-Based Re-ranking (Precision Optimization)

Designed to demonstrate scalable recommender system design, offline evaluation, and reproducible deployment.

---

# 🌐 Demo (Toy Mode)

![System interface](docs/page.png)

**Try the [Hugging Face Space](https://huggingface.co/spaces/AlyxWang/Anime-Recommender)** for the hosted demo. On December 27, 2026, it reported a scheduling error. If the Space is unavailable, use the [local quick start](#quick-start---no-dataset-required) below to run the app independently of the hosted service.

The demo uses a small synthetic dataset and the content-only recommendation path. Provide the full Kaggle dataset locally to try collaborative filtering and hybrid recommendations. No Kaggle download is required to try the synthetic demo.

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
* Goal: High recall, fast filtering

---

## Stage 2: Content-Based Re-Ranking

* Text Features:

  * TF-IDF (ngram 1–2)
  * Synopsis + metadata
* Dimensionality Reduction:

  * Truncated SVD
* Numeric Features:

  * Score
  * Members
  * Episodes
* Ranking:

  * Cosine similarity

Goal: Precision optimization on candidate set

---

# ✨ Technical Highlights

## Robust Data Handling

* Automatic fallback to toy dataset
* Safe handling of missing values
* Numeric coercion + NaN replacement
* Dynamic TF-IDF parameter adaptation

---

## Evaluation Framework

Offline ranking metrics implemented:

* Precision@10
* Recall@10
* HitRatio@10
* nDCG@10

Evaluation strategy:

* Per-user holdout
* Remove training interactions from test
* Reproducible random seed

---

## Engineering Features

* Streamlit interactive UI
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

These runs used exploratory configurations and are not a verified, controlled comparison of the current app. The original data and outputs have not been rerun here. For a fair comparison, use the same eligible users, candidate pool, per-user train/test split, and train-only ratings for each model before calculating the metrics.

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
│   ├── evaluation.py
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
data/anime_with_synopsis.csv
data/rating_complete.csv
```

Restart or refresh the app and select Hybrid or Content-only mode. The full ratings file is large; the default fast CF option samples ratings to limit training cost.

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

* Hybrid / Content-only
* Like threshold
* CF candidate size (Top-M)
* Top-N output
* Sample training size

---

# 🧪 Offline Evaluation and Tests

The [evaluation notebook](notebooks/AnimeRecommender.ipynb) contains the original exploratory experiments. Open it with Jupyter from the `notebooks/` directory after preparing the full dataset. The notebook can require substantial memory and time.

`src/evaluation.py` provides ranking metric helper functions; it is not a standalone benchmark runner.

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

* High recall
* High precision
* Balanced personalization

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
