"""Generate realistic SYNTHETIC retail sales data (incl. SIMULATED competitor prices).
Usage: python scripts/generate_data.py [out.csv] [days]"""
import sys, numpy as np, pandas as pd

PRODUCTS = [  # id, name, category, base_price, cost_ratio, base_demand, price_elasticity
    (1, "Wireless Earbuds", "Electronics", 59, .55, 40, 1.8), (2, "Smart Watch", "Electronics", 129, .60, 18, 1.4),
    (3, "Running Shoes", "Fashion", 85, .50, 30, 1.6), (4, "Denim Jacket", "Fashion", 70, .48, 22, 1.9),
    (5, "Espresso Machine", "Home", 199, .62, 9, 1.2), (6, "Air Fryer", "Home", 89, .58, 25, 1.5),
    (7, "Yoga Mat", "Sports", 29, .40, 50, 2.1), (8, "Protein Powder 2kg", "Sports", 45, .55, 35, 1.3),
    (9, "Bluetooth Speaker", "Electronics", 49, .52, 34, 1.7), (10, "Backpack", "Fashion", 39, .45, 38, 1.8),
    (11, "Desk Lamp", "Home", 34, .47, 28, 1.6), (12, "Water Bottle", "Sports", 19, .35, 60, 2.2)]

def generate(days=540, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=days)
    rows = []
    for pid, name, cat, bp, cr, bd, el in PRODUCTS:
        mult, comp_mult, inv = 1.0, rng.uniform(.95, 1.08), bd * 30
        for i, d in enumerate(dates):
            if i % 7 == 0:  # weekly price test / competitor move
                if rng.random() < .6: mult = rng.uniform(.85, 1.15)
                comp_mult = np.clip(comp_mult + rng.normal(0, .02), .9, 1.15)
            price, comp = round(bp * mult, 2), round(bp * comp_mult * (1 + .03 * np.sin(i / 30)), 2)
            season = 1 + .2 * np.sin(2 * np.pi * d.dayofyear / 365.25) + (.35 if d.month == 11 else 0)
            weekly = 1.25 if d.dayofweek >= 5 else 1.0
            lam = bd * season * weekly * (1 + i / days * .15) * (price / bp) ** -el * (comp / price) ** .6
            units = int(min(inv, rng.poisson(max(lam, .1))))
            rows.append((d.date(), pid, name, cat, price, units, comp, "simulated", int(inv), round(bp * cr, 2)))
            inv -= units
            if inv < bd * 5: inv += bd * 25
    return pd.DataFrame(rows, columns=["date", "product_id", "product_name", "category", "price",
                                       "units_sold", "competitor_price", "competitor_source", "inventory", "cost"])

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_sales.csv"
    df = generate(int(sys.argv[2]) if len(sys.argv) > 2 else 540)
    df.to_csv(out, index=False); print(f"Wrote {len(df)} rows -> {out}")
