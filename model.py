import pickle
import re
import zlib
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
import csv

try:
    from gensim.models import Word2Vec
except Exception:
    Word2Vec = None


BASE_DIR = Path(__file__).resolve().parent
RECIPES_CSV = BASE_DIR / "recipes_data.csv"
if not RECIPES_CSV.exists():
    RECIPES_CSV = BASE_DIR / "recipes.csv"
TFIDF_MODEL_PATH = BASE_DIR / "model_tfidf.pkl"
WORD2VEC_MODEL_PATH = BASE_DIR / "model_word2vec.model"
KMEANS_MODEL_PATH = BASE_DIR / "kmeans.pkl"
CLASSIFIER_PATH = BASE_DIR / "classifier.pkl"

DEFAULT_CLUSTER_COUNT = 5
W2V_DIM = 100
MAX_TRAIN_ROWS = 50000


class SimpleWord2Vec:
    """Fallback embedding model when gensim is unavailable."""

    def __init__(self, token_to_vec):
        self.token_to_vec = token_to_vec

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"token_to_vec": self.token_to_vec}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(payload["token_to_vec"])

    @property
    def wv(self):
        return self

    def __contains__(self, token):
        return token in self.token_to_vec

    def __getitem__(self, token):
        return self.token_to_vec[token]


def _deterministic_vector(token):
    seed = zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, W2V_DIM).astype(float)


def preprocess_text(text):
    cleaned = re.sub(r"[^a-zA-Z0-9,\s]", " ", str(text).lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_ingredients(ingredients_text):
    processed = preprocess_text(ingredients_text)
    tokens = [tok.strip() for tok in re.split(r"[,\s]+", processed) if tok.strip()]
    return tokens


def infer_category_from_name(recipe_name):
    name = str(recipe_name).lower()
    if any(word in name for word in ["toast", "omelette", "pancake", "sandwich", "breakfast"]):
        return "breakfast"
    if any(word in name for word in ["salad", "soup", "lunch", "burger", "wrap"]):
        return "lunch"
    if any(word in name for word in ["pudding", "cake", "cookie", "snack"]):
        return "snack"
    return "dinner"


def recipe_embedding(tokens, w2v_model):
    vectors = [w2v_model.wv[token] for token in tokens if token in w2v_model.wv]
    if not vectors:
        return np.zeros(W2V_DIM, dtype=float)
    return np.mean(vectors, axis=0)


def load_recipe_frame():
    records = []
    with open(RECIPES_CSV, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            recipe_name = str(
                row.get("recipe_name") or row.get("name") or row.get("title") or ""
            ).strip()
            ingredients = str(
                row.get("ingredients")
                or row.get("ingredient_list")
                or row.get("ner")
                or row.get("NER")
                or row.get("recipeingredientparts")
                or ""
            ).strip()
            if not recipe_name or not ingredients:
                continue
            records.append(
                {
                    "recipe_name": recipe_name,
                    "ingredients": ingredients,
                    "ingredients_clean": preprocess_text(ingredients),
                    "tokens": tokenize_ingredients(ingredients),
                    "category": infer_category_from_name(recipe_name),
                }
            )
            if len(records) >= MAX_TRAIN_ROWS:
                break

    if not records:
        raise ValueError("No valid recipe rows found in the selected CSV")
    return records


def train_and_save_models(force_retrain=False):
    model_files_exist = (
        TFIDF_MODEL_PATH.exists()
        and WORD2VEC_MODEL_PATH.exists()
        and KMEANS_MODEL_PATH.exists()
        and CLASSIFIER_PATH.exists()
    )
    if model_files_exist and not force_retrain:
        return

    df = load_recipe_frame()
    tfidf_vectorizer = TfidfVectorizer()
    ingredient_docs = [row["ingredients_clean"] for row in df]
    recipe_names = [row["recipe_name"] for row in df]
    tokenized = [row["tokens"] for row in df]
    categories = [row["category"] for row in df]
    tfidf_matrix = tfidf_vectorizer.fit_transform(ingredient_docs)

    with open(TFIDF_MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "vectorizer": tfidf_vectorizer,
                "recipe_names": recipe_names,
                "ingredient_docs": ingredient_docs,
            },
            f,
        )

    if Word2Vec is not None:
        w2v_model = Word2Vec(
            sentences=tokenized,
            vector_size=W2V_DIM,
            window=5,
            min_count=1,
            workers=1,
            seed=42,
        )
        w2v_model.save(str(WORD2VEC_MODEL_PATH))
        w2v_type = "gensim"
    else:
        vocab = sorted({token for tokens in tokenized for token in tokens})
        token_to_vec = {token: _deterministic_vector(token) for token in vocab}
        w2v_model = SimpleWord2Vec(token_to_vec)
        w2v_model.save(str(WORD2VEC_MODEL_PATH))
        w2v_type = "fallback"

    embeddings = np.vstack([recipe_embedding(tokens, w2v_model) for tokens in tokenized])

    cluster_count = min(DEFAULT_CLUSTER_COUNT, len(df))
    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(embeddings)
    with open(KMEANS_MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "kmeans": kmeans,
                "recipe_names": recipe_names,
                "embeddings": embeddings,
                "cluster_ids": cluster_ids.tolist(),
                "w2v_type": w2v_type,
            },
            f,
        )

    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(tfidf_matrix, categories)
    with open(CLASSIFIER_PATH, "wb") as f:
        pickle.dump({"classifier": classifier, "labels": categories}, f)


def load_models():
    train_and_save_models(force_retrain=False)

    with open(TFIDF_MODEL_PATH, "rb") as f:
        tfidf_bundle = pickle.load(f)
    if Word2Vec is not None:
        try:
            w2v_model = Word2Vec.load(str(WORD2VEC_MODEL_PATH))
        except Exception:
            w2v_model = SimpleWord2Vec.load(str(WORD2VEC_MODEL_PATH))
    else:
        w2v_model = SimpleWord2Vec.load(str(WORD2VEC_MODEL_PATH))
    with open(KMEANS_MODEL_PATH, "rb") as f:
        kmeans_bundle = pickle.load(f)
    with open(CLASSIFIER_PATH, "rb") as f:
        classifier_bundle = pickle.load(f)

    return tfidf_bundle, w2v_model, kmeans_bundle, classifier_bundle


def recommend_tfidf(ingredient_names, top_k=5):
    tfidf_bundle, _, _, _ = load_models()
    vectorizer = tfidf_bundle["vectorizer"]
    recipe_names = tfidf_bundle["recipe_names"]
    ingredient_docs = tfidf_bundle["ingredient_docs"]

    user_doc = preprocess_text(" ".join(ingredient_names))
    if not user_doc:
        return []

    recipe_matrix = vectorizer.transform(ingredient_docs)
    user_vec = vectorizer.transform([user_doc])
    sims = cosine_similarity(user_vec, recipe_matrix).flatten()

    ranked = np.argsort(sims)[::-1][:top_k]
    return [
        {"recipe": recipe_names[i], "score": round(float(sims[i]), 3), "method": "TF-IDF"}
        for i in ranked
    ]


def recommend_word2vec(ingredient_names, top_k=5):
    _, w2v_model, kmeans_bundle, _ = load_models()
    recipe_names = kmeans_bundle["recipe_names"]
    embeddings = np.array(kmeans_bundle["embeddings"])

    user_tokens = tokenize_ingredients(" ".join(ingredient_names))
    if not user_tokens:
        return []

    user_embedding = recipe_embedding(user_tokens, w2v_model).reshape(1, -1)
    sims = cosine_similarity(user_embedding, embeddings).flatten()
    ranked = np.argsort(sims)[::-1][:top_k]
    return [
        {"recipe": recipe_names[i], "score": round(float(sims[i]), 3), "method": "Word2Vec"}
        for i in ranked
    ]


def get_similar_recipes_cluster(ingredient_names, top_k=5):
    _, w2v_model, kmeans_bundle, _ = load_models()
    kmeans = kmeans_bundle["kmeans"]
    recipe_names = kmeans_bundle["recipe_names"]
    embeddings = np.array(kmeans_bundle["embeddings"])
    cluster_ids = np.array(kmeans_bundle["cluster_ids"])

    user_tokens = tokenize_ingredients(" ".join(ingredient_names))
    if not user_tokens:
        return {"cluster_id": None, "recipes": []}

    user_embedding = recipe_embedding(user_tokens, w2v_model).reshape(1, -1)
    predicted_cluster = int(kmeans.predict(user_embedding)[0])

    in_cluster_idx = np.where(cluster_ids == predicted_cluster)[0]
    if len(in_cluster_idx) == 0:
        return {"cluster_id": predicted_cluster, "recipes": []}

    sims = cosine_similarity(user_embedding, embeddings[in_cluster_idx]).flatten()
    ranked_local = np.argsort(sims)[::-1][:top_k]
    recipes = [
        {
            "recipe": recipe_names[in_cluster_idx[i]],
            "score": round(float(sims[i]), 3),
            "cluster_id": predicted_cluster,
            "method": "Cluster",
        }
        for i in ranked_local
    ]
    return {"cluster_id": predicted_cluster, "recipes": recipes}


def predict_category(ingredient_names):
    tfidf_bundle, _, _, classifier_bundle = load_models()
    vectorizer = tfidf_bundle["vectorizer"]
    classifier = classifier_bundle["classifier"]
    user_doc = preprocess_text(" ".join(ingredient_names))
    if not user_doc:
        return "unknown"
    pred = classifier.predict(vectorizer.transform([user_doc]))[0]
    return str(pred)
