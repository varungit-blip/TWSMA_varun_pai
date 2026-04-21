import pickle
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
INTENT_MODEL_PATH = BASE_DIR / "intent_model.pkl"
INTENT_VECTORIZER_PATH = BASE_DIR / "intent_vectorizer.pkl"

INTENT_SAMPLES = {
    "recipe_query": [
        "what can i cook with milk and eggs",
        "suggest recipes with tomato",
        "give me meal ideas from my ingredients",
        "can you recommend a recipe",
        "what should i make with bread",
        "show food options for onions and potato",
    ],
    "expiry_query": [
        "what is expiring soon",
        "which ingredients will expire today",
        "show expiry alerts",
        "do i have expired food",
        "what should i use first",
        "tell me pantry items at risk",
    ],
    "storage_query": [
        "how should i store milk",
        "storage tip for eggs",
        "best way to keep tomatoes fresh",
        "where do i keep bread",
        "how to store leftovers",
        "tell me food storage advice",
    ],
    "greeting": [
        "hello",
        "hi",
        "good morning",
        "hey there",
        "good evening",
        "how are you",
    ],
    "fallback": [
        "tell me a joke",
        "what is the weather",
        "who are you",
        "i do not know",
        "help",
        "random question",
    ],
}

STORAGE_TIPS = {
    "milk": "Store milk in the coldest shelf of the fridge, not on the door.",
    "eggs": "Keep eggs in their carton in the fridge to reduce moisture loss.",
    "bread": "Keep bread in a cool, dry place; refrigerate only in hot and humid weather.",
    "tomato": "Store uncut tomatoes at room temperature; refrigerate once cut.",
    "onion": "Store onions in a cool, dark, well-ventilated place away from potatoes.",
    "potato": "Store potatoes in a cool, dark place; avoid the refrigerator.",
    "rice": "Keep cooked rice refrigerated and consume within 1-2 days.",
    "leftovers": "Cool leftovers quickly and refrigerate in airtight containers.",
}

FOLLOWUP_HINTS = ("what about", "how about", "and", "also", "for")
RECIPE_METHOD_HINTS = ("recipe for", "how to make", "method for", "make ")


def _clean_text(text):
    lowered = str(text or "").lower().strip()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def train_intent_classifier(force_retrain=False):
    if INTENT_MODEL_PATH.exists() and INTENT_VECTORIZER_PATH.exists() and not force_retrain:
        return
    texts = []
    labels = []
    for intent, samples in INTENT_SAMPLES.items():
        for sample in samples:
            texts.append(_clean_text(sample))
            labels.append(intent)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(texts)
    model = MultinomialNB()
    model.fit(x_train, labels)

    with open(INTENT_MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(INTENT_VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)


def _load_intent_components():
    train_intent_classifier(force_retrain=False)
    with open(INTENT_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(INTENT_VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def _predict_intent(user_input):
    model, vectorizer = _load_intent_components()
    cleaned = _clean_text(user_input)
    if not cleaned:
        return "fallback"
    vec = vectorizer.transform([cleaned])
    return str(model.predict(vec)[0])


def _extract_ingredients(cleaned_input, known_ingredients):
    found = [name for name in known_ingredients if re.search(rf"\b{re.escape(name)}\b", cleaned_input)]
    return found[:5]


def _format_recipe_reply(ingredients, tfidf_rows, w2v_rows, category):
    if not tfidf_rows and not w2v_rows:
        return "I could not find recipe matches right now. Add more ingredients and try again."
    ingredient_text = ", ".join(ingredients) if ingredients else "your pantry items"
    lines = [f"Based on {ingredient_text}, here are smart recipe ideas:"]
    best = tfidf_rows[:2] + w2v_rows[:1]
    for idx, row in enumerate(best, start=1):
        lines.append(f"{idx}. {row['recipe']} ({row['method']}, score {row['score']})")
    lines.append(f"Likely meal category: {category}.")
    return "\n".join(lines)


def _find_specific_recipe(query, recipes):
    cleaned = _clean_text(query)
    if not cleaned or not any(hint in cleaned for hint in RECIPE_METHOD_HINTS):
        return None
    candidate = cleaned
    for hint in ("recipe for", "how to make", "method for", "make"):
        if hint in cleaned:
            candidate = cleaned.split(hint, 1)[1].strip()
            break
    if not candidate:
        return None
    best_match = None
    best_score = 0.0
    for recipe in recipes:
        name = str(recipe.get("name", "")).strip()
        if not name:
            continue
        name_clean = _clean_text(name)
        score = SequenceMatcher(None, candidate, name_clean).ratio()
        if candidate in name_clean:
            score += 0.25
        if score > best_score:
            best_score = score
            best_match = recipe
    return best_match if best_score >= 0.45 else None


def _steps_from_text(steps_text):
    text = str(steps_text or "").strip()
    if not text:
        return []
    text = text.strip("[]")
    parts = [p.strip().strip('"').strip("'") for p in re.split(r'"\s*,\s*"', text)]
    cleaned = [p for p in parts if p and p.lower() != "no instructions available."]
    if cleaned:
        return cleaned[:6]
    sentences = [s.strip() for s in re.split(r"\.\s+", text) if s.strip()]
    return sentences[:6]


def _build_expiry_message(ingredients):
    today = date.today()
    expiring = []
    for item in ingredients:
        try:
            expiry = datetime.strptime(item["expiry_date"], "%Y-%m-%d").date()
        except Exception:
            continue
        days_left = (expiry - today).days
        if days_left < 0:
            expiring.append(f"- {item['name'].title()}: expired {abs(days_left)} day(s) ago")
        elif days_left <= 2:
            expiring.append(f"- {item['name'].title()}: expires in {days_left} day(s)")
    if not expiring:
        return "Great news: no ingredients are expiring in the next 2 days."
    return "Expiry alert:\n" + "\n".join(expiring[:8])


def chatbot_response(
    user_input,
    context,
    get_ingredients_fn,
    get_recipes_fn,
    recommend_tfidf_fn,
    recommend_word2vec_fn,
    predict_category_fn,
    shelf_life_map,
    include_recipe_methods=False,
):
    cleaned = _clean_text(user_input)
    pantry = get_ingredients_fn()
    pantry_names = [item["name"].strip().lower() for item in pantry if item.get("name")]
    known_ingredients = sorted(set(pantry_names + list(shelf_life_map.keys()) + list(STORAGE_TIPS.keys())))

    intent = _predict_intent(cleaned)
    last_intent = context.get("last_intent")
    if intent == "fallback" and last_intent == "recipe_query":
        if any(hint in cleaned for hint in FOLLOWUP_HINTS) or _extract_ingredients(cleaned, known_ingredients):
            intent = "recipe_query"

    if intent == "greeting":
        reply = "Hello! I can help with recipes, expiry risks, and smart storage tips."
    elif intent == "expiry_query":
        reply = _build_expiry_message(pantry)
    elif intent == "storage_query":
        matched = _extract_ingredients(cleaned, known_ingredients)
        ingredient = matched[0] if matched else ""
        if ingredient in STORAGE_TIPS:
            reply = f"Storage tip for {ingredient}: {STORAGE_TIPS[ingredient]}"
        elif ingredient in shelf_life_map:
            reply = (
                f"{ingredient.title()} usually lasts about {shelf_life_map[ingredient]} day(s). "
                "Store in a cool, appropriate place and check daily."
            )
        else:
            reply = "Storage basics: refrigerate perishables quickly, use airtight containers, and label dates."
    elif intent == "recipe_query":
        if include_recipe_methods:
            recipes = get_recipes_fn() if get_recipes_fn else []
            specific = _find_specific_recipe(cleaned, recipes)
            if specific:
                steps = _steps_from_text(specific.get("steps", ""))
                if steps:
                    lines = [f"Here is the method for {specific.get('name', 'this recipe')}:"]
                    for i, step in enumerate(steps, start=1):
                        lines.append(f"Step {i}: {step}")
                    reply = "\n".join(lines)
                    context["last_intent"] = intent
                    return {"reply": reply, "intent": intent, "source": "aiml-intent"}
        ingredients = _extract_ingredients(cleaned, known_ingredients)
        if not ingredients:
            ingredients = context.get("last_ingredients", [])
        if not ingredients:
            ingredients = pantry_names[:3]
        tfidf_rows = recommend_tfidf_fn(ingredients, top_k=3)
        w2v_rows = recommend_word2vec_fn(ingredients, top_k=3)
        category = predict_category_fn(ingredients)
        reply = _format_recipe_reply(ingredients, tfidf_rows, w2v_rows, category)
        context["last_ingredients"] = ingredients
    else:
        reply = (
            "I can help with recipe recommendations, expiry alerts, and storage tips. "
            "Try: 'what can I cook with eggs and bread?'"
        )
        intent = "fallback"

    context["last_intent"] = intent
    return {"reply": reply, "intent": intent, "source": "aiml-intent"}
