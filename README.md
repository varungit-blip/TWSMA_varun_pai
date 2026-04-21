# Food Waste Reduction Planner

A Flask + SQLite web app to reduce household food waste using:
- ingredient expiry tracking
- recipe recommendations from available ingredients
- expiry alerts
- shelf-life knowledge
- chatbot for quick food queries
- waste score dashboard

## Features

- Add ingredients with expiry date
- View and manage ingredient list
- Recipe suggestions prioritizing soon-to-expire ingredients
- Expiry alerts (expired, today, and near-expiry)
- Shelf-life and recipe knowledge from local + online CSV datasets
- Dialogflow chatbot integration with rule-based fallback
- Better charts: waste-score trend + expiry distribution

## Tech Stack

- Frontend: HTML, CSS, JavaScript
- Backend: Python Flask
- Database: SQLite
- Recommendation: scikit-learn `CountVectorizer` + cosine similarity + urgency bonus
- Charts: Chart.js

## Run Locally

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Start app:
   - `python app.py`
3. Open:
   - [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Import a Larger Online Recipe Dataset

- In the UI, use the **Import Dataset** input under Recipe Suggestions.
- Default URL points to a large public CSV dataset.
- Backend endpoint used: `POST /api/recipes/import-online`

## Dialogflow Setup

1. Create a Dialogflow ES agent and intents.
2. Set environment variables before starting Flask:
   - `DIALOGFLOW_PROJECT_ID=<your-gcp-project-id>`
   - `GOOGLE_APPLICATION_CREDENTIALS=<absolute-path-to-service-account-json>`
3. Restart app and chat responses will use Dialogflow.
4. If not configured, app falls back to rule-based responses automatically.

## Demo Scenario

If user adds `milk (expiring today), bread, eggs`, app should:
- suggest `French Toast`
- show alert `Milk expires today. Use immediately.`

## Datasets Included

- `recipes.csv`: recipe names, ingredient lists, and short steps
- `shelf_life.csv`: ingredient shelf life in days
