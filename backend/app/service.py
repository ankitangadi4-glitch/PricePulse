"""Business logic orchestrating DB + ML. Routes in main.py are thin wrappers around these functions."""
import os, joblib, numpy as np, pandas as pd
from . import db, ml
from .db import ServiceError, conn

MODEL_PATH = os.path.join(db.BASE, "models", "demand_bundle.joblib")
_bundle = None

def get_bundle(required=True):
    global _bundle
    if _bundle is None and os.path.exists(MODEL_PATH):
        try: _bundle = joblib.load(MODEL_PATH)
        except Exception: _bundle = None
    if _bundle is None and required: raise ServiceError(409, "No trained model yet. Upload data, then click 'Train models'.")
    return _bundle

def train():
    global _bundle
    df = db.load_sales()
    if df.empty: raise ServiceError(409, "No sales data. Upload a CSV or load the sample dataset first.")
    try: b = ml.train_models(df)
    except ValueError as e: raise ServiceError(422, str(e))
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True); joblib.dump(b, MODEL_PATH); _bundle = b
    return model_info()

def model_info():
    b = get_bundle(False)
    if not b: return {"trained": False}
    return {"trained": True, **{k: b[k] for k in ["best", "metrics", "importance", "has_xgboost", "actual_vs_predicted", "n_train", "n_test"]}}

def products():
    with conn() as c: return [dict(r) for r in c.execute("SELECT * FROM products ORDER BY id")]

def get_product(pid):
    with conn() as c: r = c.execute("SELECT * FROM products WHERE id=?", (pid,)).fetchone()
    if not r: raise ServiceError(404, f"Product {pid} not found.")
    return dict(r)

def make_ctx(pid):
    p, s = get_product(pid), db.load_sales(pid)
    if len(s) < 30: raise ServiceError(422, f"Product {pid} has only {len(s)} sales rows; at least 30 are needed.")
    return {"product_id": pid, "price": p["current_price"], "cost": p["cost"], "inventory": p["stock"],
            "competitor_price": float(s.competitor_price.iloc[-1]), "ref_price": float(s.price.median()),
            "lag7": float(s.units_sold.tail(7).mean()), "last_date": s.date.iloc[-1]}, p, s

def competitor_info(s):
    src = s.competitor_source.iloc[-1]
    return {"source": src, "is_real": src == "real",
            "notice": {"simulated": "Competitor prices are SIMULATED sample data, not real market observations.",
                       "real": "Competitor prices were supplied by you in the upload.",
                       "missing": "No competitor prices supplied; a neutral value (own price) was used.",
                       }.get(src, "Competitor price source was not specified in the upload; treat with caution.")}

def recommendation(pid, objective="revenue"):
    ctx, p, s = make_ctx(pid); r = ml.recommend(get_bundle(), ctx, objective)
    return ctx, p, s, r

def product_analysis(pid, objective="revenue"):
    ctx, p, s, r = recommendation(pid, objective)
    idx = pd.to_datetime(s.date)
    try: fc = ml.forecast_demand(s.set_index(idx)["units_sold"], s.set_index(idx)["price"])
    except ValueError as e: fc = {"error": str(e)}
    h = s.tail(180)
    return {"product": p, "history": h[["date", "price", "units_sold", "competitor_price"]].to_dict("records"),
            "forecast": fc, "recommendation": r, "competitor": competitor_info(s)}

def stock_status(stock, avg_daily):
    cover = stock / max(avg_daily, 1e-6)
    return round(cover, 1), ("Low stock" if cover < 14 else "Overstock" if cover > 90 else "Healthy")

def table(objective="revenue"):
    b, rows = get_bundle(False), []
    for p in products():
        s = db.load_sales(p["id"]); avg = float(s.units_sold.tail(28).mean()) if len(s) else 0
        cover, status = stock_status(p["stock"], avg)
        row = {"id": p["id"], "name": p["name"], "category": p["category"], "current_price": p["current_price"], "stock": p["stock"],
               "days_cover": cover, "stock_status": status, "avg_daily_units": avg, "recommended_price": None}
        if b and len(s) >= 30:
            ctx, _, _ = make_ctx(p["id"]); r = ml.recommend(b, ctx, objective)
            row.update(recommended_price=r["recommended_price"], change_pct=r["change_pct"], demand_change_pct=r["demand_change_pct"],
                       pred_demand_30d=float(ml.units_30d(np.array([r["daily_units_recommended"]]), p["stock"])[0]),
                       revenue_30d_current=r["revenue_30d_current"], revenue_30d_recommended=r["revenue_30d_recommended"])
        rows.append(row)
    return rows

def dashboard():
    s = db.load_sales()
    if s.empty: return {"empty": True, "model_trained": False}
    s["revenue"] = s.price * s.units_sold; rows = table()
    trend = s.assign(month=s.date.str[:7]).groupby("month")["revenue"].sum().tail(12)
    rec = [r for r in rows if r["recommended_price"]]
    return {"empty": False, "model_trained": bool(get_bundle(False)),
            "kpis": {"total_revenue": float(s.revenue.sum()), "total_products": len(rows),
                     "avg_selling_price": float(s.revenue.sum() / max(s.units_sold.sum(), 1)),
                     "predicted_demand_30d": float(sum(r["pred_demand_30d"] for r in rec)) if rec else None,
                     "avg_recommended_price": float(np.mean([r["recommended_price"] for r in rec])) if rec else None},
            "revenue_trend": [{"month": m, "revenue": float(v)} for m, v in trend.items()],
            "products": rows,
            "competitor_notice": "Competitor prices shown anywhere in PricePulse are SIMULATED unless your upload marks them as 'real'."}

def simulate(pid, change_pct):
    ctx, _, _ = make_ctx(pid); return ml.simulate_change(get_bundle(), ctx, change_pct)

def strategies(pid, episodes=3000):
    ctx, _, _, rec = recommendation(pid); return ml.compare_strategies(get_bundle(), ctx, rec, episodes)

def upsert_product(d, pid=None):
    with conn() as c:
        if pid is None:
            pid = d.get("id") or ((c.execute("SELECT MAX(id) m FROM products").fetchone()["m"] or 0) + 1)
            if c.execute("SELECT 1 FROM products WHERE id=?", (pid,)).fetchone(): raise ServiceError(409, f"Product id {pid} already exists.")
            c.execute("INSERT INTO products(id,name,category,cost,current_price,stock) VALUES(?,?,?,?,?,?)",
                      (pid, d["name"], d["category"], d["cost"], d["current_price"], d["stock"]))
        else:
            get_product(pid)
            c.execute("UPDATE products SET name=?,category=?,cost=?,current_price=?,stock=?,cost_assumed=0 WHERE id=?",
                      (d["name"], d["category"], d["cost"], d["current_price"], d["stock"], pid))
    return get_product(pid)

def delete_product(pid):
    get_product(pid)
    with conn() as c: c.execute("DELETE FROM sales WHERE product_id=?", (pid,)); c.execute("DELETE FROM products WHERE id=?", (pid,))
