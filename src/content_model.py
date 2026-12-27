from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
import numpy as np


class ContentRecommender:
    def __init__(self, n_components=200):
        if n_components < 1:
            raise ValueError("n_components must be positive")
        self.n_components = n_components
        self.vectorizer = None
        self.svd = None
        self.scaler = MinMaxScaler()
        self.item_matrix = None
        self.item_ids = None

    def fit(self, items, numeric_features):
        items = list(items)
        if not items:
            raise ValueError("At least one item is required")

        # Keep the original TF-IDF settings for large catalogs, but relax
        # document frequency limits for small or very sparse catalogs.
        settings = [(5, 0.6), (1, 1.0)] if len(items) * 0.6 >= 5 else [(1, 1.0)]
        self.vectorizer = None
        self.svd = None
        tfidf = None
        for min_df, max_df in settings:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), min_df=min_df, max_df=max_df
            )
            try:
                tfidf = vectorizer.fit_transform(items)
            except ValueError as exc:
                message = str(exc)
                if "empty vocabulary" not in message and "After pruning, no terms remain" not in message:
                    raise
                continue
            self.vectorizer = vectorizer
            break

        if tfidf is None:
            # No usable text: use the available numeric features alone.
            reduced = np.zeros((len(items), 0), dtype=float)
        elif tfidf.shape[1] == 1:
            # TruncatedSVD requires at least two input features.
            reduced = tfidf.toarray()
        elif tfidf.shape[0] == 1:
            # One document has no meaningful reduction across items.
            reduced = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)))
        else:
            # Cap SVD to the available sample and feature dimensions.
            dimensions = min(self.n_components, *tfidf.shape)
            self.svd = TruncatedSVD(n_components=dimensions, random_state=42)
            reduced = self.svd.fit_transform(tfidf)

        scaled = self.scaler.fit_transform(numeric_features)
        self.item_matrix = np.hstack([reduced, scaled])

    def recommend(self, user_vector, top_n=10):
        sims = self.item_matrix @ user_vector
        top_idx = np.argsort(sims)[::-1][:top_n]
        return top_idx
