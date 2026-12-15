# PricePulse – Adaptive Dynamic Pricing & Revenue Optimization

End-to-end pricing platform: CSV upload → demand models (Random Forest + XGBoost) → price optimiser →
price-aware time-series forecast → Q-learning pricing agent in a simulated store → React dashboard, PDF/CSV reports.

## Important honesty notes
* **Competitor prices are SIMULATED** in the sample dataset (`competitor_source = simulated`). The UI and reports say so.
  Real data is only treated as real if your CSV has `competitor_source = real`. No scraping or live competitor feed exists.
* The sample sales data is **synthetic** (generated with known elasticities + noise), so model scores describe this generator, not the real market.
* RL results come from a **simulator driven by the trained demand model**; they are estimates, not observed outcomes.
* Recommendations are limited to ±20 % of the current price, ≥5 % margin over cost, and 30-day revenue is capped by stock.
* If `xgboost` is not installed the code falls back to scikit-learn `HistGradientBoosting` and **labels it as such**.

## Project layout
```
backend/app/db.py        SQLite schema, admin auth (PBKDF2), validated CSV ingestion
backend/app/ml.py        features, RF/XGBoost, metrics, permutation importance, optimiser, what-if, forecast, Q-learning
backend/app/service.py   business logic (dashboard, recommendations, inventory status, CRUD, model cache)
backend/app/reports.py   CSV + PDF (reportlab)
backend/app/main.py      FastAPI routes (JWT auth, validation, error handling) + serves frontend
backend/scripts/generate_data.py   synthetic data generator
backend/scripts/train.py           CLI training / prediction
backend/tests/test_core.py         tests
frontend/index.html      React 18 + Plotly dashboard (no build step; loaded from CDNs)
data/sample_sales.csv    6,480 rows, 12 products, 540 days
```

## Install & run
Requires Python 3.10+.

**Windows (recommended):** double-click `Start PricePulse.bat` in the project folder. It starts the API in a separate terminal window, waits for it to be ready, and opens `http://127.0.0.1:8000`. Keep the **PricePulse API** window open while using the app; closing it stops the API. Re-run the launcher if Windows restarts or the API window is closed. Do not open `frontend/index.html` directly or use VS Code Live Server: the frontend and API must be served from the same address.

If the Python environment has not been installed yet, run these commands from the project folder:
```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

For manual startup, run the commands below from the `backend` folder:
```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 → sign in `admin` / `admin123` → **Products & Data → Load sample dataset** → **Models → Train models** → Dashboard.
(The frontend loads React/Plotly from CDNs, so the browser needs internet access.)

CLI alternative: `python scripts/train.py --csv ../data/sample_sales.csv --product 3`

## Configuration (environment variables)
`ADMIN_USER`, `ADMIN_PASSWORD` (initial admin, set before first start), `SECRET_KEY` (JWT signing; set it in production),
`PRICEPULSE_DB` (SQLite path), `CORS_ORIGINS`.

## CSV format
Required: `date, product_id, product_name, price, units_sold`.
Optional: `category, cost, competitor_price, competitor_source (real|simulated), inventory`.
Invalid rows (bad date, price ≤ 0, negative units) are rejected and counted; missing cost is assumed at 60 % of price (flagged `*`);
missing competitor price is replaced by own price and labelled `missing`; missing inventory is estimated from average sales.

## API (all `/api/*` except login need `Authorization: Bearer <token>`; docs at `/docs`)
| Method | Path | Purpose |
|---|---|---|
| POST | /auth/login | get JWT |
| GET/POST | /products · PUT/DELETE /products/{id} | product management |
| POST | /upload, /load-sample | ingest CSV / sample data |
| POST | /train · GET /model | train; metrics, importance, actual-vs-predicted |
| GET | /dashboard | KPIs, revenue trend, inventory, recommendations |
| GET | /products/{id}/analysis | history, forecast, price-response curve, recommendation |
| POST | /simulate | what-if price change (−30…+30 %) |
| POST | /products/{id}/strategies | train Q-agent, compare 5 strategies |
| GET | /report/pdf · /report/csv | downloadable reports |

## ML design
* **Demand model** – features: price, price relative to product median, price/competitor ratio, competitor price, inventory,
  weekday, month, annual seasonality (sin/cos), trailing 7-day demand, product id. Chronological 80/20 split (no leakage).
  Metrics MAE/RMSE/R² for both models; best by RMSE is refit on all history. Importance = permutation importance on hold-out.
* **Optimiser** – scans 41 prices (±20 %), predicts units over the next 7 weekdays, scales to 30 days, caps by stock, maximises revenue or profit.
* **Forecast** – price-adjusted Holt-Winters (own numpy implementation; weekly seasonality, damped trend) on price-normalised demand, evaluated on a 28-day hold-out against a seasonal-naive baseline.
  *On the synthetic data it does not consistently beat that baseline (competitor/promo noise); the dashboard shows both numbers instead of hiding this.*
* **Q-learning** – state = stock-cover bucket × weekday (35 states); actions = price multipliers 0.80…1.20; reward = profit; 3 000 episodes, ε-greedy decay.
  Compared against: keep price, cost-plus 40 %, match competitor −2 %, ML fixed price, Q-agent.

## Tests
`python tests/test_core.py` (or `pytest`) – auth, CSV validation, competitor labelling, training/metrics quality, demand falls as price rises,
forecast sanity, recommendation bounds, simulation direction, RL + strategy comparison, dashboard, PDF/CSV, product CRUD.

## Deployment
Docker: `docker build -t pricepulse . && docker run -p 8000:8000 -e SECRET_KEY=... -e ADMIN_PASSWORD=... -v pp:/data pricepulse`.
Production checklist: change admin password, set `SECRET_KEY`, serve behind HTTPS (nginx/Caddy), back up the SQLite volume
(or point to PostgreSQL by replacing `db.conn()` with a SQLAlchemy/psycopg connection – SQL is standard).
