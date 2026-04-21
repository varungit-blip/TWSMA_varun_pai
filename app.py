import csv
import json
import os
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

from flask import Flask, jsonify, request, send_file, session
from model import (
    get_similar_recipes_cluster,
    predict_category,
    recommend_tfidf,
    recommend_word2vec,
    train_and_save_models,
)
from chatbot import chatbot_response as aiml_chatbot_response, train_intent_classifier

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "food_waste.db"
RECIPES_CSV = BASE_DIR / "recipes.csv"
SHELF_LIFE_CSV = BASE_DIR / "shelf_life.csv"

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "smart-kitchen-dev-key")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def parse_date(date_string):
    return datetime.strptime(date_string, "%Y-%m-%d").date()


def load_shelf_life():
    shelf_life = {}
    with open(SHELF_LIFE_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            shelf_life[row["ingredient"].strip().lower()] = int(row["shelf_life_days"])
    return shelf_life


SHELF_LIFE = load_shelf_life()


def split_ingredients(raw_text):
    cleaned = raw_text.strip()
    cleaned = cleaned.replace("[", "").replace("]", "").replace('"', "").replace("'", "")
    parts = re.split(r"[,;|/]", cleaned)
    return [item.strip().lower() for item in parts if item.strip()]


def normalize_recipe_row(row):
    lowered = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
    name = lowered.get("recipe_name") or lowered.get("name") or lowered.get("title")
    ingredients_text = (
        lowered.get("ingredients")
        or lowered.get("ingredient_list")
        or lowered.get("ner")
        or lowered.get("recipeingredientparts")
    )
    steps = lowered.get("steps") or lowered.get("instructions") or lowered.get("directions") or "No instructions available."
    if not name or not ingredients_text:
        return None
    ingredients = split_ingredients(ingredients_text)
    if not ingredients:
        return None
    return {"name": name, "ingredients": ingredients, "steps": steps}


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingredients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            expiry_date TEXT NOT NULL,
            added_on TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recipes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            ingredients TEXT NOT NULL,
            steps TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'local'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_metrics (
            metric_date TEXT PRIMARY KEY,
            total_items INTEGER NOT NULL,
            saved_items INTEGER NOT NULL,
            risk_items INTEGER NOT NULL,
            expired_items INTEGER NOT NULL,
            waste_score INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()
    seed_local_recipes_if_empty()


def seed_local_recipes_if_empty():
    conn = get_db()
    count = conn.execute("SELECT COUNT(1) as c FROM recipes").fetchone()["c"]
    if count == 0:
        with open(RECIPES_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                normalized = normalize_recipe_row(row)
                if not normalized:
                    continue
                conn.execute(
                    "INSERT INTO recipes(name, ingredients, steps, source) VALUES (?, ?, ?, ?)",
                    (
                        normalized["name"],
                        json.dumps(normalized["ingredients"]),
                        normalized["steps"],
                        "local",
                    ),
                )
    conn.commit()
    conn.close()


def get_ingredients():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, name, expiry_date, added_on FROM ingredients ORDER BY expiry_date ASC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_recipes():
    conn = get_db()
    rows = conn.execute("SELECT id, name, ingredients, steps, source FROM recipes").fetchall()
    conn.close()
    recipes = []
    for row in rows:
        parsed_ingredients = json.loads(row["ingredients"])
        recipes.append(
            {
                "id": row["id"],
                "name": row["name"],
                "ingredients": parsed_ingredients,
                "steps": row["steps"],
                "source": row["source"],
            }
        )
    return recipes


def build_alerts(ingredients):
    today = date.today()
    alerts = []
    for item in ingredients:
        expiry = parse_date(item["expiry_date"])
        days_left = (expiry - today).days
        if days_left < 0:
            alerts.append(f"{item['name'].title()} is expired. Remove it now.")
        elif days_left == 0:
            alerts.append(f"{item['name'].title()} expires today. Use immediately.")
        elif days_left <= 2:
            alerts.append(f"{item['name'].title()} expires in {days_left} day(s). Plan to use soon.")
    return alerts


def recommend_recipes(ingredients):
    names = [item["name"].strip().lower() for item in ingredients]
    recipes = get_recipes()
    if not names or not recipes:
        return {
            "tfidf_recommendations": [],
            "word2vec_recommendations": [],
            "predicted_category": "unknown",
            "cluster_id": None,
            "cluster_suggestions": [],
            "output_format": [],
        }

    tfidf_results = recommend_tfidf(names, top_k=5)
    w2v_results = recommend_word2vec(names, top_k=5)
    category = predict_category(names)
    cluster_data = get_similar_recipes_cluster(names, top_k=5)
    output_format = tfidf_results[:1] + w2v_results[:1]

    return {
        "tfidf_recommendations": tfidf_results,
        "word2vec_recommendations": w2v_results,
        "predicted_category": category,
        "cluster_id": cluster_data.get("cluster_id"),
        "cluster_suggestions": cluster_data.get("recipes", []),
        "output_format": output_format,
    }


def compute_waste_score(ingredients):
    if not ingredients:
        return {"score": 0, "saved_items": 0, "risk_items": 0, "expired_items": 0, "total_items": 0}

    today = date.today()
    saved_items = 0
    risk_items = 0
    expired_items = 0
    for item in ingredients:
        days_left = (parse_date(item["expiry_date"]) - today).days
        if days_left < 0:
            expired_items += 1
        elif days_left <= 2:
            risk_items += 1
        if days_left >= 0:
            saved_items += 1

    ratio = (saved_items / len(ingredients)) * 100
    return {
        "score": int(round(ratio)),
        "saved_items": saved_items,
        "risk_items": risk_items,
        "expired_items": expired_items,
        "total_items": len(ingredients),
    }


def record_daily_metrics():
    ingredients = get_ingredients()
    score = compute_waste_score(ingredients)
    metric_date = date.today().isoformat()
    conn = get_db()
    conn.execute(
        """
        INSERT INTO daily_metrics(metric_date, total_items, saved_items, risk_items, expired_items, waste_score)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(metric_date) DO UPDATE SET
            total_items = excluded.total_items,
            saved_items = excluded.saved_items,
            risk_items = excluded.risk_items,
            expired_items = excluded.expired_items,
            waste_score = excluded.waste_score
        """,
        (
            metric_date,
            score["total_items"],
            score["saved_items"],
            score["risk_items"],
            score["expired_items"],
            score["score"],
        ),
    )
    conn.commit()
    conn.close()


def expiry_distribution(ingredients):
    today = date.today()
    data = {"expired": 0, "today": 0, "soon": 0, "safe": 0}
    for item in ingredients:
        days_left = (parse_date(item["expiry_date"]) - today).days
        if days_left < 0:
            data["expired"] += 1
        elif days_left == 0:
            data["today"] += 1
        elif days_left <= 3:
            data["soon"] += 1
        else:
            data["safe"] += 1
    return data


def get_metrics_history(days=14):
    start_date = (date.today() - timedelta(days=days - 1)).isoformat()
    conn = get_db()
    rows = conn.execute(
        """
        SELECT metric_date, total_items, saved_items, risk_items, expired_items, waste_score
        FROM daily_metrics
        WHERE metric_date >= ?
        ORDER BY metric_date ASC
        """,
        (start_date,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def chatbot_response(message):
    enable_recipe_methods = os.environ.get("ENABLE_RECIPE_METHODS", "0").lower() in ("1", "true", "yes")
    return aiml_chatbot_response(
        user_input=message,
        context=session,
        get_ingredients_fn=get_ingredients,
        get_recipes_fn=get_recipes,
        recommend_tfidf_fn=recommend_tfidf,
        recommend_word2vec_fn=recommend_word2vec,
        predict_category_fn=predict_category,
        shelf_life_map=SHELF_LIFE,
        include_recipe_methods=enable_recipe_methods,
    )


def import_recipes_from_online_csv(csv_url, limit):
    with urlopen(csv_url) as response:
        content = response.read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(content.splitlines())
    imported = 0
    conn = get_db()
    for row in reader:
        normalized = normalize_recipe_row(row)
        if not normalized:
            continue
        conn.execute(
            "INSERT INTO recipes(name, ingredients, steps, source) VALUES (?, ?, ?, ?)",
            (
                normalized["name"],
                json.dumps(normalized["ingredients"]),
                normalized["steps"],
                "online",
            ),
        )
        imported += 1
        if imported >= limit:
            break
    conn.commit()
    conn.close()
    return imported


@app.route("/")
def home():
    return send_file(BASE_DIR / "index.html")


@app.route("/styles.css")
def styles():
    return send_file(BASE_DIR / "styles.css")


@app.route("/script.js")
def script():
    return send_file(BASE_DIR / "script.js")


@app.route("/api/ingredients", methods=["GET"])
def list_ingredients():
    return jsonify(get_ingredients())


@app.route("/api/ingredients", methods=["POST"])
def add_ingredient():
    payload = request.get_json(force=True)
    name = payload.get("name", "").strip().lower()
    expiry_date = payload.get("expiry_date", "").strip()
    if not name or not expiry_date:
        return jsonify({"error": "name and expiry_date are required"}), 400

    try:
        parse_date(expiry_date)
    except ValueError:
        return jsonify({"error": "expiry_date must be YYYY-MM-DD"}), 400

    conn = get_db()
    conn.execute(
        "INSERT INTO ingredients(name, expiry_date, added_on) VALUES (?, ?, ?)",
        (name, expiry_date, date.today().isoformat()),
    )
    conn.commit()
    conn.close()
    record_daily_metrics()
    return jsonify({"message": "Ingredient added"}), 201


@app.route("/api/ingredients/<int:ingredient_id>", methods=["DELETE"])
def delete_ingredient(ingredient_id):
    conn = get_db()
    conn.execute("DELETE FROM ingredients WHERE id = ?", (ingredient_id,))
    conn.commit()
    conn.close()
    record_daily_metrics()
    return jsonify({"message": "Ingredient removed"})


@app.route("/api/recommendations", methods=["GET"])
def recommendations():
    ingredients = get_ingredients()
    return jsonify(recommend_recipes(ingredients))


@app.route("/recommend", methods=["GET"])
def recommend_route():
    ingredients = get_ingredients()
    return jsonify(recommend_recipes(ingredients))


@app.route("/api/alerts", methods=["GET"])
def alerts():
    ingredients = get_ingredients()
    return jsonify(build_alerts(ingredients))


@app.route("/api/waste-score", methods=["GET"])
def waste_score():
    ingredients = get_ingredients()
    score = compute_waste_score(ingredients)
    record_daily_metrics()
    return jsonify(score)


@app.route("/api/dashboard", methods=["GET"])
def dashboard():
    ingredients = get_ingredients()
    return jsonify(
        {
            "history": get_metrics_history(days=14),
            "expiry_distribution": expiry_distribution(ingredients),
        }
    )


@app.route("/api/recipes/import-online", methods=["POST"])
def import_online_dataset():
    payload = request.get_json(force=True)
    csv_url = payload.get("url", "").strip()
    limit = int(payload.get("limit", 1500))
    if not csv_url:
        return jsonify({"error": "url is required"}), 400
    try:
        imported = import_recipes_from_online_csv(csv_url, max(1, min(limit, 5000)))
        train_and_save_models(force_retrain=True)
        total_recipes = len(get_recipes())
        return jsonify({"imported": imported, "total_recipes": total_recipes})
    except Exception as ex:
        return jsonify({"error": f"dataset import failed: {ex}"}), 500


@app.route("/api/chatbot", methods=["POST"])
def chatbot():
    payload = request.get_json(force=True)
    message = payload.get("message", "")
    return jsonify(chatbot_response(message))


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(force=True)
    message = payload.get("message", "")
    result = chatbot_response(message)
    return jsonify(
        {
            "response": result.get("reply", ""),
            "intent": result.get("intent", "fallback"),
            "source": result.get("source", "aiml-intent"),
        }
    )


init_db()
train_and_save_models(force_retrain=False)
train_intent_classifier(force_retrain=False)
record_daily_metrics()


if __name__ == "__main__":
    app.run(debug=True)
