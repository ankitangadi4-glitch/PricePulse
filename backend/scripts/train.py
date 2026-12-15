"""CLI: train models on a CSV, print metrics/importance, and print a recommendation for one product.
Usage: python scripts/train.py --csv ../data/sample_sales.csv --product 3"""
import argparse, os, sys, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--product", type=int, default=1)
ap.add_argument("--objective", default="revenue", choices=["revenue", "profit"]); a = ap.parse_args()
os.environ.setdefault("PRICEPULSE_DB", os.path.join(tempfile.mkdtemp(), "cli.db"))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pandas as pd
from app import db, service
db.init_db(); print("Ingest:", db.ingest_csv(pd.read_csv(a.csv))); info = service.train()
print("Best:", info["best"]); [print(f"  {k}: MAE={v['MAE']:.2f} RMSE={v['RMSE']:.2f} R2={v['R2']:.3f}") for k, v in info["metrics"].items()]
print("Top factors:", [(i["feature"], round(i["importance"], 3)) for i in info["importance"][:5]])
_, p, _, r = service.recommendation(a.product, a.objective)
print(f"{p['name']}: {r['current_price']:.2f} -> {r['recommended_price']:.2f} ({r['change_pct']:+.1f}%), demand {r['demand_change_pct']:+.1f}%, "
      f"30d revenue {r['revenue_30d_current']:.0f} -> {r['revenue_30d_recommended']:.0f}")
