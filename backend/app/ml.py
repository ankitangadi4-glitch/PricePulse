"""PricePulse ML core: features, RF/XGBoost demand models, Holt-Winters forecast,
price optimiser, and a tabular Q-learning pricing agent in a simulated environment."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:  # minimal installs: documented fallback
    HAS_XGB = False

FEATURES = ["price", "rel_price", "price_ratio", "competitor_price", "inventory",
            "dow", "month", "doy_sin", "doy_cos", "lag7", "product_id"]
HORIZON = 30

def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}

def build_features(df):
    d = df.copy(); d["date"] = pd.to_datetime(d["date"]); d = d.sort_values(["product_id", "date"])
    g = d.groupby("product_id")
    d["lag7"] = g["units_sold"].transform(lambda s: s.rolling(7, min_periods=3).mean().shift(1))
    d["ref_price"] = g["price"].transform("median")
    d["price_ratio"] = (d["price"] / d["competitor_price"].replace(0, np.nan)).fillna(1.0)
    d["rel_price"] = d["price"] / d["ref_price"]
    d["dow"], d["month"] = d.date.dt.dayofweek, d.date.dt.month
    doy = d.date.dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return d.dropna(subset=["lag7"])

# ---------------------------------------------------------------- demand models
def train_models(df, seed=42):
    d = build_features(df)
    dates = np.sort(d["date"].unique()); cut = dates[int(len(dates) * .8)]
    tr, te = d[d.date < cut], d[d.date >= cut]
    if len(tr) < 200 or len(te) < 50:
        raise ValueError("Not enough history: need at least ~300 rows (about 2+ months for several products).")
    makers = {"RandomForest": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=seed)}
    if HAS_XGB:
        makers["XGBoost"] = lambda: XGBRegressor(n_estimators=300, max_depth=5, learning_rate=.05, subsample=.8,
                                                 colsample_bytree=.8, random_state=seed, n_jobs=-1)
    else:  # clearly labelled fallback when xgboost is not installed
        makers["HistGradientBoosting"] = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=seed)
    fitted, res, preds = {}, {}, te[["date", "product_id", "units_sold"]].rename(columns={"units_sold": "actual"}).copy()
    for name, mk in makers.items():
        m = mk().fit(tr[FEATURES], tr["units_sold"]); p = np.clip(m.predict(te[FEATURES]), 0, None)
        fitted[name], res[name], preds[name] = m, metrics(te["units_sold"], p), p
    best = min(res, key=lambda k: res[k]["RMSE"])
    s = te.sample(min(1500, len(te)), random_state=seed)
    pi = permutation_importance(fitted[best], s[FEATURES], s["units_sold"], n_repeats=3, random_state=seed)
    imp = sorted(({"feature": f, "importance": float(v)} for f, v in zip(FEATURES, pi.importances_mean)),
                 key=lambda x: -x["importance"])
    final = makers[best]().fit(d[FEATURES], d["units_sold"])  # refit best on all history
    avp = preds.groupby("date").sum(numeric_only=True).reset_index()
    avp["date"] = avp["date"].dt.strftime("%Y-%m-%d")
    return {"final": final, "best": best, "metrics": res, "importance": imp, "has_xgboost": HAS_XGB,
            "actual_vs_predicted": avp.drop(columns="product_id").to_dict("records"), "n_train": len(tr), "n_test": len(te)}

def price_response_matrix(bundle, ctx, prices):
    """Predicted units for each of the next 7 days (rows) x candidate price (cols)."""
    prices = np.asarray(prices, float); n = len(prices)
    dates = pd.date_range(pd.Timestamp(ctx["last_date"]), periods=8)[1:]
    idx = np.repeat(np.arange(7), n); pr = np.tile(prices, 7); doy = dates.dayofyear.values[idx]
    comp = ctx["competitor_price"]
    X = pd.DataFrame({"price": pr, "rel_price": pr / ctx["ref_price"], "price_ratio": pr / comp if comp else 1.0,
                      "competitor_price": comp, "inventory": ctx["inventory"], "dow": dates.dayofweek.values[idx],
                      "month": dates.month.values[idx], "doy_sin": np.sin(2 * np.pi * doy / 365.25),
                      "doy_cos": np.cos(2 * np.pi * doy / 365.25), "lag7": ctx["lag7"], "product_id": ctx["product_id"]})
    return np.clip(bundle["final"].predict(X[FEATURES]), 0, None).reshape(7, n)

def units_30d(daily, inventory):
    return np.minimum(daily * HORIZON, max(inventory, 0))  # can't sell more than stock

def recommend(bundle, ctx, objective="revenue", lo=.8, hi=1.2, min_margin=.05):
    cur = ctx["price"]; prices = np.unique(np.append(np.linspace(cur * lo, cur * hi, 41), cur))
    ok = prices >= ctx["cost"] * (1 + min_margin)
    prices = prices[ok] if ok.any() else np.array([cur])
    daily = price_response_matrix(bundle, ctx, prices).mean(0)
    units = units_30d(daily, ctx["inventory"]); rev = prices * units; prof = (prices - ctx["cost"]) * units
    k = int(np.argmax(rev if objective == "revenue" else prof)); c = int(np.argmin(np.abs(prices - cur)))
    el = float(np.polyfit(np.log(prices), np.log(np.maximum(daily, 1e-6)), 1)[0]) if len(prices) > 3 else None
    return {"current_price": float(cur), "recommended_price": float(prices[k]),
            "change_pct": float((prices[k] / cur - 1) * 100), "daily_units_current": float(daily[c]),
            "daily_units_recommended": float(daily[k]), "demand_change_pct": float((daily[k] / max(daily[c], 1e-9) - 1) * 100),
            "revenue_30d_current": float(rev[c]), "revenue_30d_recommended": float(rev[k]),
            "profit_30d_current": float(prof[c]), "profit_30d_recommended": float(prof[k]),
            "elasticity_estimate": el, "objective": objective,
            "curve": [{"price": float(p), "daily_units": float(u), "revenue_30d": float(r)} for p, u, r in zip(prices, daily, rev)]}

def simulate_change(bundle, ctx, change_pct):
    new = ctx["price"] * (1 + change_pct / 100)
    d = price_response_matrix(bundle, ctx, [ctx["price"], new]).mean(0)
    u = units_30d(d, ctx["inventory"])
    return {"current_price": ctx["price"], "new_price": float(new), "daily_units_current": float(d[0]), "daily_units_new": float(d[1]),
            "demand_change_pct": float((d[1] / max(d[0], 1e-9) - 1) * 100), "revenue_30d_current": float(ctx["price"] * u[0]),
            "revenue_30d_new": float(new * u[1]), "revenue_change_pct": float((new * u[1]) / max(ctx["price"] * u[0], 1e-9) * 100 - 100),
            "extrapolation_warning": bool(new < ctx["ref_price"] * .7 or new > ctx["ref_price"] * 1.3)}

# ---------------------------------------------------------------- time-series forecast
def _hw(y, a, b, g, m=7, phi=.98):
    lvl, tr = y[:m].mean(), (y[m:2 * m].mean() - y[:m].mean()) / m; s = list(y[:m] - lvl); sse = 0.0
    for t in range(m, len(y)):
        f = lvl + phi * tr + s[t - m]; sse += (y[t] - f) ** 2
        nl = a * (y[t] - s[t - m]) + (1 - a) * (lvl + phi * tr)
        tr = b * (nl - lvl) + (1 - b) * phi * tr; s.append(g * (y[t] - nl) + (1 - g) * s[t - m]); lvl = nl
    return sse, lvl, tr, s

def hw_forecast(y, h, m=7, phi=.98):
    y = np.asarray(y, float)
    best = min(((_hw(y, a, b, g, m, phi)) for a in (.1, .3, .5) for b in (.01, .05) for g in (.1, .3, .5)), key=lambda x: x[0])
    _, lvl, tr, s = best
    return np.clip([lvl + sum(phi ** i for i in range(1, k + 1)) * tr + s[len(y) - m + (k - 1) % m] for k in range(1, h + 1)], 0, None)

def forecast_demand(units: pd.Series, price: pd.Series, horizon=HORIZON, holdout=28):
    """Price-adjusted Holt-Winters: estimate elasticity (log-log OLS), forecast price-normalised demand with
    Holt-Winters, then re-apply price. Future price is assumed to stay at the latest observed price."""
    u = units.asfreq("D").interpolate().fillna(0); pr = price.reindex(u.index).interpolate().bfill()
    if len(u) < holdout + 21: raise ValueError("Need at least ~7 weeks of daily history to forecast.")
    ref = float(pr.median()); x = np.log(pr.values / ref); slope = np.polyfit(x, np.log1p(u.values), 1)[0]
    eps = float(np.clip(-slope, 0, 4)); norm = u.values * (pr.values / ref) ** eps  # demand at the reference price
    tr, te = norm[:-holdout], u.values[-holdout:]
    pred = hw_forecast(tr, holdout) * (pr.values[-holdout:] / ref) ** -eps          # evaluated at actual holdout prices
    naive = np.tile(u.values[:-holdout][-7:], holdout // 7 + 1)[:holdout]
    fut = hw_forecast(norm, horizon) * (pr.values[-1] / ref) ** -eps
    idx = pd.date_range(u.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return {"dates": [d.strftime("%Y-%m-%d") for d in idx], "values": [float(v) for v in fut], "elasticity_used": eps,
            "model": "Price-adjusted Holt-Winters (weekly seasonality, damped trend)",
            "holdout_metrics": metrics(te, pred), "seasonal_naive_MAE": float(mean_absolute_error(te, naive))}

# ---------------------------------------------------------------- reinforcement learning
MULTS = np.round(np.linspace(.8, 1.2, 17), 3)
ACTIONS = np.arange(0, 17, 2)  # multipliers 0.80, 0.85, ... 1.20

def build_env(bundle, ctx):
    prices = ctx["price"] * MULTS; D = price_response_matrix(bundle, ctx, prices).T  # (price idx, day offset)
    return {"prices": prices, "D": D, "cost": ctx["cost"], "inventory": ctx["inventory"], "mean": max(D.mean(), 1e-6)}

def _state(env, inv, t):
    return int(np.searchsorted([7, 14, 30, 60], inv / env["mean"])) * 7 + t % 7

def run_episode(env, choose, rng, days=HORIZON, learn=None):
    inv, rev, prof, ps = env["inventory"], 0., 0., []
    for t in range(days):
        s = _state(env, inv, t); a = choose(s, t); p = env["prices"][a]
        u = min(inv, rng.poisson(env["D"][a, t % 7])); inv -= u; r = u * p; pf = u * (p - env["cost"])
        rev += r; prof += pf; ps.append(p)
        if learn: learn(s, a, pf, _state(env, inv, t + 1), t == days - 1)
    return rev, prof, float(np.mean(ps))

def train_q_agent(env, episodes=3000, alpha=.1, gamma=.95, seed=0):
    rng = np.random.default_rng(seed); Q = np.zeros((35, len(ACTIONS))); scale = env["mean"] * env["prices"].mean()
    curve, buf = [], []
    for ep in range(episodes):
        eps = max(.05, 1 - ep / (episodes * .7))
        def choose(s, t): return ACTIONS[rng.integers(len(ACTIONS))] if rng.random() < eps else ACTIONS[int(Q[s].argmax())]
        def learn(s, a, r, s2, done):
            i = int(np.where(ACTIONS == a)[0][0]); tgt = r / scale + (0 if done else gamma * Q[s2].max())
            Q[s, i] += alpha * (tgt - Q[s, i])
        buf.append(run_episode(env, choose, rng, learn=learn)[1])
        if (ep + 1) % 100 == 0: curve.append(float(np.mean(buf))); buf = []
    return Q, curve

def compare_strategies(bundle, ctx, rec, episodes=3000, sims=300):
    env = build_env(bundle, ctx); Q, curve = train_q_agent(env, episodes)
    near = lambda p: int(np.abs(env["prices"] - p).argmin())
    fixed = {"Keep current price": ctx["price"], "Cost-plus (40% markup)": ctx["cost"] * 1.4,
             "Match competitor (-2%)": (ctx["competitor_price"] or ctx["price"]) * .98, "ML-optimised fixed price": rec["recommended_price"]}
    pol = {k: (lambda a: (lambda s, t: a))(near(v)) for k, v in fixed.items()}
    pol["Q-learning agent (dynamic)"] = lambda s, t: ACTIONS[int(Q[s].argmax())]
    out = []
    for name, ch in pol.items():
        rng = np.random.default_rng(123); r = np.array([run_episode(env, ch, rng) for _ in range(sims)])
        out.append({"strategy": name, "revenue_30d": float(r[:, 0].mean()), "profit_30d": float(r[:, 1].mean()), "avg_price": float(r[:, 2].mean())})
    pcov = [{"cover": c, "price": float(env["prices"][ACTIONS[int(Q[b * 7:(b + 1) * 7].mean(0).argmax())]])}
            for b, c in enumerate(["<7d", "7-14d", "14-30d", "30-60d", ">60d"])]
    return {"strategies": sorted(out, key=lambda x: -x["profit_30d"]), "learning_curve": curve, "episodes": episodes,
            "policy_by_stock_cover": pcov,
            "note": "Simulated environment driven by the trained demand model; results are model-based estimates, not observed outcomes."}
