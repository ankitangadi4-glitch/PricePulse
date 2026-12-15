"""Tests for DB ingestion, ML models, forecasting, optimiser, RL, reports. Run: python tests/test_core.py  (or pytest)"""
import os, sys, tempfile, io
os.environ["PRICEPULSE_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from app import db, service, ml, reports
from app.db import ServiceError
from scripts.generate_data import generate

db.init_db()
DF = generate(days=400)

def test_auth():
    assert db.check_login("admin", "admin123") and not db.check_login("admin", "wrong")

def test_ingest_validation():
    for bad, code in [(pd.DataFrame({"date": ["2024-01-01"]}), 400), (pd.DataFrame(), 400)]:
        try: db.ingest_csv(bad); assert False
        except ServiceError as e: assert e.status == code
    junk = pd.DataFrame({"date": ["nope", "2024-01-01"], "product_id": [1, 1], "product_name": ["A", "A"], "price": [-5, 10], "units_sold": [1, 2]})
    r = db.ingest_csv(junk); assert r["rows_rejected"] == 1 and r["rows_imported"] == 1  # bad row dropped, good row kept
    service.delete_product(1)
    try: db.ingest_csv(junk.iloc[:1]); assert False, "all rows invalid"
    except ServiceError as e: assert e.status == 400

def test_ingest_and_competitor_labels():
    r = db.ingest_csv(DF); assert r["products"] == 12 and r["rows_rejected"] == 0
    s = db.load_sales(1); assert service.competitor_info(s)["source"] == "simulated" and not service.competitor_info(s)["is_real"]
    # upload without competitor column -> labelled missing, no crash
    m = DF[DF.product_id == 1][["date", "product_id", "product_name", "price", "units_sold"]].copy(); m["product_id"] = 99
    db.ingest_csv(m); assert service.competitor_info(db.load_sales(99))["source"] == "missing"
    assert service.get_product(99)["cost_assumed"] == 1; service.delete_product(99)

def test_train_metrics_and_quality():
    info = service.train(); assert info["trained"]
    for name, m in info["metrics"].items():
        assert m["R2"] > 0.5, (name, m); assert m["MAE"] > 0 and m["RMSE"] >= m["MAE"]
    assert len(info["importance"]) == len(ml.FEATURES) and len(info["actual_vs_predicted"]) > 10
    print("metrics:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in info["metrics"].items()}, "| top:", [i["feature"] for i in info["importance"][:4]])

def test_price_matters():  # model must respond to price (not hard-coded)
    ctx, *_ = service.make_ctx(1); b = service.get_bundle()
    d = ml.price_response_matrix(b, ctx, [ctx["price"] * .85, ctx["price"] * 1.15]).mean(0)
    assert d[0] > d[1], "demand should fall when price rises"

def test_forecast():
    _, _, s = service.make_ctx(1); i = pd.to_datetime(s.date); f = ml.forecast_demand(s.set_index(i)["units_sold"], s.set_index(i)["price"])
    assert len(f["values"]) == 30 and np.isfinite(f["values"]).all() and min(f["values"]) >= 0 and f["seasonal_naive_MAE"] > 0
    print("forecast holdout:", {k: round(v, 3) for k, v in f["holdout_metrics"].items()}, "naive MAE", round(f["seasonal_naive_MAE"], 2))

def test_recommend_and_simulate():
    ctx, _, _, r = service.recommendation(3)
    assert .8 * ctx["price"] - 1e-6 <= r["recommended_price"] <= 1.2 * ctx["price"] + 1e-6
    assert r["recommended_price"] >= ctx["cost"] * 1.05 and r["revenue_30d_recommended"] >= r["revenue_30d_current"] - 1e-6
    sim = service.simulate(3, 10); assert sim["new_price"] > ctx["price"] and sim["demand_change_pct"] < 0
    print("rec:", round(r["current_price"], 2), "->", round(r["recommended_price"], 2), "| +10% sim demand", round(sim["demand_change_pct"], 1), "%")

def test_rl_and_strategies():
    out = service.strategies(5, episodes=1500)
    names = {s["strategy"] for s in out["strategies"]}; assert "Q-learning agent (dynamic)" in names and len(names) == 5
    assert len(out["learning_curve"]) == 15
    print("strategies:", [(s["strategy"], round(s["profit_30d"])) for s in out["strategies"]])

def test_dashboard_reports_and_crud():
    d = service.dashboard(); assert d["kpis"]["total_products"] == 12 and d["kpis"]["predicted_demand_30d"] > 0
    assert any(r["stock_status"] for r in d["products"])
    assert reports.pdf_report(d["products"], d["kpis"], service.model_info())[:4] == b"%PDF"
    assert pd.read_csv(io.BytesIO(reports.csv_report(d["products"]))).shape[0] == 12
    p = service.upsert_product({"name": "T", "category": "X", "cost": 5, "current_price": 9, "stock": 3}); assert p["id"] == 13
    try: service.upsert_product({"name": "T", "category": "X", "cost": 5, "current_price": 9, "stock": 3, "id": 13}); assert False
    except ServiceError as e: assert e.status == 409
    service.delete_product(13)
    try: service.get_product(13); assert False
    except ServiceError as e: assert e.status == 404

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
