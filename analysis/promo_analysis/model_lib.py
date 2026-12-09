"""Promotion model library (pandas / numpy / scikit-learn; no Spark needed after the panel is pulled).

Three jobs, one per notebook:
  1. BASELINE  - predict what a store-daypart would sell with NO new promotion (checks and net sales), and use it to
                 rank where a promotion has room to add traffic (idle capacity).
  2. SCENARIOS - turn an offer (percent discount, or a free item with a minimum purchase) into the extra sales it needs
                 to pay for itself (break-even), and design the randomized pilot (arms, strata, power).
  3. READOUT   - after the pilot: lift with randomization inference, guardrails, a scale / stop / inconclusive rule and
                 which stores respond most (uplift targeting, Ascarza 2018).

What the model can and cannot do: observational data can predict demand and size the stakes, but it cannot show that a
promotion CAUSES extra sales (no costs, no promotion calendar, no customer id, no control stores in price events).
The causal answer comes from the pilot; the model makes the pilot smaller, cheaper and easier to read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from pandas.tseries.holiday import USFederalHolidayCalendar

DAYPARTS = ["1_morning", "2_lunch", "3_afternoon", "4_dinner", "5_late"]
ORIGIN = pd.Timestamp("2025-01-06")          # fixed Monday: week_idx is comparable across runs


# ══════════════════════════ 0. DATA ═════════════════════════════════════════════════════════════
def panel_sql(start="2025-05-01", end="2026-09-27", catalog="tacobueno", star="discounting_dim"):
    """Spark SQL for the store x date x daypart panel (only is_analysis_ready rows; 100%-off checks are employee meals, not sales, and are left out)."""
    return f"""
    SELECT c.store_key AS store_id, d.full_date AS txn_date,
           CASE WHEN c.hour_24 < 11 THEN '1_morning' WHEN c.hour_24 < 14 THEN '2_lunch'
                WHEN c.hour_24 < 17 THEN '3_afternoon' WHEN c.hour_24 < 20 THEN '4_dinner' ELSE '5_late' END AS daypart,
           COUNT(*) AS checks, SUM(c.net_sales) AS net_sales, SUM(COALESCE(c.discount_total, 0)) AS discount_total
    FROM {catalog}.{star}.fact_check c JOIN {catalog}.{star}.dim_date d ON c.date_key = d.date_key
    WHERE d.full_date BETWEEN DATE'{start}' AND DATE'{end}' AND c.hour_24 IS NOT NULL
      AND c.is_analysis_ready AND c.store_key <> -1 AND c.promo_program <> 'FREE'
    GROUP BY 1, 2, 3"""


def complete_panel(df: pd.DataFrame, min_open_share: float = 0.2) -> pd.DataFrame:
    """Add explicit zero rows for store-days that traded but had no check in a daypart the store normally opens."""
    df = df.copy()
    df["txn_date"] = pd.to_datetime(df["txn_date"])
    df[["checks", "net_sales", "discount_total"]] = df[["checks", "net_sales", "discount_total"]].astype(float)   # Spark may return Decimal
    active = df[["store_id", "txn_date"]].drop_duplicates()                      # days with any sale
    grid = active.merge(pd.DataFrame({"daypart": DAYPARTS}), how="cross")
    out = grid.merge(df, on=["store_id", "txn_date", "daypart"], how="left")
    out[["checks", "net_sales", "discount_total"]] = out[["checks", "net_sales", "discount_total"]].fillna(0.0)
    open_share = out.assign(o=out["checks"] > 0).groupby(["store_id", "daypart"])["o"].transform("mean")
    return out[open_share >= min_open_share].reset_index(drop=True)


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = pd.to_datetime(df["txn_date"])
    hol = USFederalHolidayCalendar().holidays(d.min() - pd.Timedelta(days=3), d.max() + pd.Timedelta(days=3))
    hol = pd.DatetimeIndex(hol)
    near = hol.union(hol + pd.Timedelta(days=1)).union(hol - pd.Timedelta(days=1))
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["week_idx"] = ((d - ORIGIN).dt.days // 7).astype(int)
    df["is_holiday"] = d.isin(hol).astype(int)
    df["near_holiday"] = d.isin(near).astype(int)
    return df


# ══════════════════════════ 1. BASELINE DEMAND MODEL ════════════════════════════════════════════
class Baseline:
    """Gradient-boosted Poisson model of one target per store x date x daypart (calendar features only).

    No lagged sales are used on purpose: the model can then forecast a whole pilot window ahead of time, and the forecast is
    never contaminated by the pilot itself.
    """
    FEATURES = ["store_code", "daypart_code", "dow", "dom", "month", "week_idx", "is_holiday", "near_holiday"]
    CATEGORICAL = [True, True, False, False, False, False, False, False]

    def __init__(self, target: str = "checks", max_iter: int = 300, random_state: int = 0):
        self.target = target
        self.stores_: list = []
        self.model = HistGradientBoostingRegressor(
            loss="poisson", max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
            categorical_features=self.CATEGORICAL, early_stopping=False, random_state=random_state)

    def _x(self, df):
        d = add_calendar(df)
        smap = {s: i for i, s in enumerate(self.stores_)}
        d["store_code"] = d["store_id"].map(smap).astype(float)            # unseen store -> NaN (treated as missing)
        d["daypart_code"] = d["daypart"].map({p: i for i, p in enumerate(DAYPARTS)}).astype(float)
        return d[self.FEATURES].to_numpy(dtype=float)

    def fit(self, panel: pd.DataFrame):
        self.stores_ = sorted(panel["store_id"].unique())
        self.model.fit(self._x(panel), panel[self.target].to_numpy(dtype=float))
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._x(panel))


def naive_forecast(train: pd.DataFrame, target_rows: pd.DataFrame, target: str = "checks", weeks: int = 4) -> np.ndarray:
    """Benchmark: mean of the last `weeks` same-weekday values of the same store x daypart seen in training."""
    t = add_calendar(train)
    last = t["week_idx"].max()
    t = t[t["week_idx"] > last - weeks]
    ref = t.groupby(["store_id", "daypart", "dow"])[target].mean().rename("naive").reset_index()
    r = add_calendar(target_rows).merge(ref, on=["store_id", "daypart", "dow"], how="left")
    return r["naive"].fillna(0.0).to_numpy()


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def evaluate_baseline(panel: pd.DataFrame, holdout_weeks: int = 8, target: str = "checks") -> dict:
    """Out-of-time test: train before the last `holdout_weeks`, forecast them, compare with the naive benchmark."""
    p = add_calendar(panel)
    cut = p["week_idx"].max() - holdout_weeks
    train, test = p[p["week_idx"] <= cut].copy(), p[p["week_idx"] > cut].copy()
    model = Baseline(target).fit(train)
    test["pred"] = model.predict(test)
    test["naive"] = naive_forecast(train, test, target)
    wk = test.groupby(["store_id", "daypart", "week_idx"], as_index=False).agg(y=(target, "sum"), pred=("pred", "sum"), naive=("naive", "sum"))
    return {"target": target, "train_rows": len(train), "test_rows": len(test),
            "wape_daily_model": wape(test[target], test["pred"]), "wape_daily_naive": wape(test[target], test["naive"]),
            "wape_weekly_model": wape(wk["y"], wk["pred"]), "wape_weekly_naive": wape(wk["y"], wk["naive"]),
            "model": model, "test": test, "weekly": wk}


def opportunity_table(panel: pd.DataFrame, weeks: int = 8) -> pd.DataFrame:
    """Store x daypart: recent traffic, average ticket and an idle-capacity index.

    idle_index = 1 - (store-daypart checks per day / the busiest daypart of the same store): 0 = the store's peak, ->1 = very quiet.
    Hypothesis to be tested by the pilot: the quieter a slot, the more room a promotion has to add traffic.
    """
    p = add_calendar(panel)
    p = p[p["week_idx"] > p["week_idx"].max() - weeks]
    g = p.groupby(["store_id", "daypart"]).agg(days=("txn_date", "nunique"), checks=("checks", "sum"), net_sales=("net_sales", "sum"),
                                              discount_total=("discount_total", "sum")).reset_index()
    g["checks_per_day"] = g["checks"] / g["days"]
    g["weekly_checks"] = g["checks_per_day"] * 7
    g["avg_ticket"] = g["net_sales"] / g["checks"].replace(0, np.nan)
    g["weekly_net_sales"] = g["net_sales"] / g["days"] * 7
    peak = g.groupby("store_id")["checks_per_day"].transform("max")
    g["idle_index"] = 1 - g["checks_per_day"] / peak
    g["discount_rate"] = g["discount_total"] / (g["net_sales"] + g["discount_total"]).replace(0, np.nan)
    return g.drop(columns=["days", "checks", "net_sales", "discount_total"])


# ══════════════════════════ 2. OFFER ECONOMICS (BREAK-EVEN) ═════════════════════════════════════
# Notation: m = contribution margin on list price (assumption: no cost data), T = average ticket, N0 = baseline checks,
# u = relative increase in checks caused by the offer, tau = share of checks that redeem.
def breakeven_discount(m, d, tau=1.0):
    """Offer A: discount d on redeeming checks. Profit change = T*N0*((1+u)(m - d*tau) - m); zero at u* = d*tau / (m - d*tau)."""
    m, d, tau = map(np.asarray, (m, d, tau))
    return d * tau / (m - d * tau)


def breakeven_free_item(m, ticket, item_price, tau, eligible_share, kappa=0.3):
    """Offer B: a free item with a minimum purchase.

    kappa = share of redeemers who would have bought that item anyway (their revenue is lost); the others cost the item's
    variable cost (1 - m) * item_price. Profit change per baseline check = u*m*T - (1+u)*c, with c = tau*e*k, so u* = c / (m*T - c).
    """
    m, ticket, item_price, tau, e, kappa = map(np.asarray, (m, ticket, item_price, tau, eligible_share, kappa))
    k = (1 - kappa) * (1 - m) * item_price + kappa * item_price
    c = tau * e * k
    return c / (m * ticket - c)


def profit_per_week_discount(weekly_checks, ticket, m, d, tau, u):
    return ticket * weekly_checks * ((1 + u) * (m - d * tau) - m)


def profit_per_week_free_item(weekly_checks, ticket, m, item_price, tau, eligible_share, u, kappa=0.3):
    k = (1 - kappa) * (1 - m) * item_price + kappa * item_price
    return weekly_checks * (u * m * ticket - (1 + u) * tau * eligible_share * k)


def contribution(net_sales, discount_total, m):
    """Contribution of a window from observed data: m * net_sales - (1 - m) * discount_total (list sales = net + discounts)."""
    return m * np.asarray(net_sales) - (1 - m) * np.asarray(discount_total)


# ══════════════════════════ 3. PILOT DESIGN ═════════════════════════════════════════════════════
def stratified_assignment(stores: pd.DataFrame, strata_cols, arms=("control", "A", "B"), seed: int = 2026) -> pd.DataFrame:
    """Randomize stores into arms inside strata (balanced to +-1 store per stratum). Same seed -> same assignment."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in stores.groupby(list(strata_cols), observed=True):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        offset = int(rng.integers(len(arms)))
        a = [arms[(i + offset) % len(arms)] for i in range(len(g))]
        out.append(g.assign(arm=a))
    return pd.concat(out).sort_values("store_id").reset_index(drop=True)


def best_assignment(stores: pd.DataFrame, strata_cols, balance_cols, arms=("control", "A", "B"), n_tries: int = 300, seed: int = 2026):
    """Re-randomization: draw `n_tries` stratified assignments and keep the one with the smallest worst |SMD| on `balance_cols`.

    Still a valid random assignment (the rule is fixed before looking at outcomes); record the returned seed. The p-values in
    did_effect re-randomize inside strata only, which is slightly conservative after re-randomization.
    """
    best = None
    for i in range(n_tries):
        s = seed + i
        a = stratified_assignment(stores, strata_cols, arms, seed=s)
        worst = balance_table(a, balance_cols, control=arms[0])["smd"].abs().max()
        if best is None or worst < best[0]:
            best = (worst, s, a)
    return best[2], best[1], float(best[0])


def balance_table(assigned: pd.DataFrame, cols, control="control") -> pd.DataFrame:
    """Standardized mean difference of each arm vs control (|SMD| < 0.1 is well balanced)."""
    rows = []
    for c in cols:
        ctrl = assigned.loc[assigned["arm"] == control, c]
        for arm in sorted(set(assigned["arm"]) - {control}):
            x = assigned.loc[assigned["arm"] == arm, c]
            sd = np.sqrt((x.var(ddof=1) + ctrl.var(ddof=1)) / 2)
            rows.append({"covariate": c, "arm": arm, "mean_arm": x.mean(), "mean_control": ctrl.mean(),
                         "smd": (x.mean() - ctrl.mean()) / sd if sd > 0 else 0.0})
    return pd.DataFrame(rows)


def store_window_metrics(weekly: pd.DataFrame, daypart: str, window: int, pre: int = 4) -> list:
    """Store-level relative metrics for every `window`-week block of a weekly forecast table (cols y, pred, store_id, daypart, week_idx).

    raw_did = ln(post / pre) (what a plain before/after comparison sees); adjusted = ln(post / forecast) (model-adjusted).
    The chain-wide level shift is removed, because arms run at the same time and it cancels in the comparison.
    """
    w = weekly[weekly["daypart"] == daypart]
    weeks = sorted(w["week_idx"].unique())
    out = []
    for s in range(pre, len(weeks) - window + 1):
        post_w, pre_w = weeks[s:s + window], weeks[s - pre:s]
        a = w[w["week_idx"].isin(post_w)].groupby("store_id")[["y", "pred"]].sum()
        b = w[w["week_idx"].isin(pre_w)].groupby("store_id")["y"].sum().rename("y_pre")
        d = a.join(b, how="inner")
        d = d[(d["y"] > 0) & (d["y_pre"] > 0) & (d["pred"] > 0)]
        raw = np.log(d["y"] / d["y_pre"]); adj = np.log(d["y"] / d["pred"])
        out.append({"start": weeks[s], "raw": (raw - raw.median()).to_numpy(), "adjusted": (adj - adj.median()).to_numpy()})
    return out


def empirical_power(vectors, n_per_arm: int, effect: float, n_sim: int = 400, alpha: float = 0.05, seed: int = 0) -> float:
    """Share of simulated pilots (random stores, random arms, effect injected in the treated arm) with Welch p < alpha."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sim):
        v = vectors[int(rng.integers(len(vectors)))]
        if len(v) < 2 * n_per_arm:
            return float("nan")
        idx = rng.permutation(len(v))[: 2 * n_per_arm]
        ctrl, trt = v[idx[:n_per_arm]], v[idx[n_per_arm:]] + np.log1p(effect)
        hits += stats.ttest_ind(trt, ctrl, equal_var=False).pvalue < alpha
    return hits / n_sim


def power_table(weekly, daypart, windows=(4, 6, 8), n_grid=(10, 20, 30, 40), effects=(0.03, 0.05, 0.08, 0.10), n_sim=300, alpha=0.05):
    rows = []
    for w in windows:
        blocks = store_window_metrics(weekly, daypart, w)
        if not blocks:
            continue
        for kind in ("raw", "adjusted"):
            vecs = [b[kind] for b in blocks]
            for n in n_grid:
                for e in effects:
                    rows.append({"weeks": w, "metric": kind, "stores_per_arm": n, "effect": e,
                                 "power": empirical_power(vecs, n, e, n_sim, alpha, seed=w * 1000 + n)})
    return pd.DataFrame(rows)


def mde_from_power(pt: pd.DataFrame, target: float = 0.8) -> pd.DataFrame:
    """Smallest simulated effect with power >= target, by weeks x metric x stores per arm."""
    r = []
    for (w, k, n), g in pt.dropna().groupby(["weeks", "metric", "stores_per_arm"]):
        ok = g[g["power"] >= target].sort_values("effect")
        r.append({"weeks": w, "metric": k, "stores_per_arm": n, "mde": float(ok["effect"].iloc[0]) if len(ok) else np.nan})
    return pd.DataFrame(r)


def eligibility_sql(daypart: str, min_purchase: float, start: str, end: str, catalog="tacobueno", star="discounting_dim"):
    """Store-level share of checks in a daypart that reach the minimum purchase of offer B (net sales >= min_purchase)."""
    return f"""
    SELECT c.store_key AS store_id, AVG(CASE WHEN c.net_sales >= {min_purchase} THEN 1 ELSE 0 END) AS eligible_share
    FROM {catalog}.{star}.fact_check c JOIN {catalog}.{star}.dim_date d ON c.date_key = d.date_key
    WHERE d.full_date BETWEEN DATE'{start}' AND DATE'{end}' AND c.hour_24 IS NOT NULL AND c.store_key <> -1
      AND c.is_analysis_ready AND c.promo_program <> 'FREE' AND {_daypart_filter(daypart)}
    GROUP BY 1"""


def _daypart_filter(daypart: str) -> str:
    lo, hi = {"1_morning": (0, 11), "2_lunch": (11, 14), "3_afternoon": (14, 17), "4_dinner": (17, 20), "5_late": (20, 24)}[daypart]
    return f"c.hour_24 >= {lo} AND c.hour_24 < {hi}"


def pilot_store_sql(daypart: str, pre: tuple, post: tuple, catalog="tacobueno", star="discounting_dim"):
    """One row per store with WEEKLY averages in the pre and post windows: target daypart (checks, net sales, discounts) and
    the other dayparts (net sales, to watch for cannibalization). pre / post = ('YYYY-MM-DD', 'YYYY-MM-DD') inclusive."""
    def weeks(w):
        return f"(CAST(DATEDIFF(DATE'{w[1]}', DATE'{w[0]}') + 1 AS DOUBLE) / 7)"
    in_pre, in_post = f"d.full_date BETWEEN DATE'{pre[0]}' AND DATE'{pre[1]}'", f"d.full_date BETWEEN DATE'{post[0]}' AND DATE'{post[1]}'"
    tgt = _daypart_filter(daypart)
    return f"""
    SELECT c.store_key AS store_id,
      SUM(CASE WHEN {in_pre}  AND {tgt} THEN 1 ELSE 0 END) / {weeks(pre)}  AS checks_pre,
      SUM(CASE WHEN {in_post} AND {tgt} THEN 1 ELSE 0 END) / {weeks(post)} AS checks_post,
      SUM(CASE WHEN {in_pre}  AND {tgt} THEN c.net_sales ELSE 0 END) / {weeks(pre)}  AS net_pre,
      SUM(CASE WHEN {in_post} AND {tgt} THEN c.net_sales ELSE 0 END) / {weeks(post)} AS net_post,
      SUM(CASE WHEN {in_pre}  AND {tgt} THEN COALESCE(c.discount_total, 0) ELSE 0 END) / {weeks(pre)}  AS disc_pre,
      SUM(CASE WHEN {in_post} AND {tgt} THEN COALESCE(c.discount_total, 0) ELSE 0 END) / {weeks(post)} AS disc_post,
      SUM(CASE WHEN {in_pre}  AND NOT ({tgt}) THEN c.net_sales ELSE 0 END) / {weeks(pre)}  AS net_other_pre,
      SUM(CASE WHEN {in_post} AND NOT ({tgt}) THEN c.net_sales ELSE 0 END) / {weeks(post)} AS net_other_post
    FROM {catalog}.{star}.fact_check c JOIN {catalog}.{star}.dim_date d ON c.date_key = d.date_key
    WHERE (({in_pre}) OR ({in_post})) AND c.hour_24 IS NOT NULL AND c.is_analysis_ready AND c.store_key <> -1 AND c.promo_program <> 'FREE'
    GROUP BY 1"""


def simulate_pilot(assigned: pd.DataFrame, effects: dict, idle_slope: float = 0.0, seed: int = 5) -> pd.DataFrame:
    """DEMO ONLY: fabricate pilot outcomes for an assignment table (needs weekly_checks, avg_ticket, idle_index, arm).

    effects = {'A': relative lift in checks, 'B': ...}; idle_slope adds extra lift per SD of idle_index. Discounted checks in arm A
    pay `discount` less. Used to show what the readout looks like before real pilot data exist; never report these numbers.
    """
    rng = np.random.default_rng(seed)
    d = assigned.copy().reset_index(drop=True)
    idle = d["idle_index"].to_numpy(); z = (idle - idle.mean()) / (idle.std() or 1.0)
    lift = np.array([effects.get(a, 0.0) for a in d["arm"]]) + np.where(d["arm"] == "control", 0.0, idle_slope * z)
    d["checks_pre"] = d["weekly_checks"] * rng.normal(1, 0.03, len(d))
    d["checks_post"] = d["weekly_checks"] * np.exp(rng.normal(0, 0.05, len(d))) * (1 + lift)
    price = np.where(d["arm"] == "A", 0.93, 1.0)
    d["net_pre"] = d["checks_pre"] * d["avg_ticket"]; d["net_post"] = d["checks_post"] * d["avg_ticket"] * price
    d["disc_pre"] = d["net_pre"] * 0.07; d["disc_post"] = d["net_post"] * np.where(d["arm"] == "A", 0.14, 0.07)
    d["net_other_pre"] = d["net_pre"] * 2.0; d["net_other_post"] = d["net_other_pre"] * np.exp(rng.normal(0, 0.03, len(d)))
    return d


# ══════════════════════════ 4. PILOT READOUT ════════════════════════════════════════════════════
def _effect(y, arm, treat, control):
    return y[arm == treat].mean() - y[arm == control].mean()


def did_effect(df: pd.DataFrame, y_col: str, arm_col: str = "arm", treat: str = "A", control: str = "control",
               strata_col: str | None = None, n_perm: int = 5000, n_boot: int = 3000, seed: int = 11) -> dict:
    """Mean difference treated - control of a store-level outcome, with a bootstrap CI and a randomization p-value.

    The p-value re-randomizes the arm labels inside strata (exactly how the pilot was randomized), so it needs no distribution assumption.
    """
    d = df[df[arm_col].isin([treat, control])].reset_index(drop=True)
    y, arm = d[y_col].to_numpy(float), d[arm_col].to_numpy()
    est = _effect(y, arm, treat, control)
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(d))] if strata_col is None else [np.where(d[strata_col].to_numpy() == s)[0] for s in d[strata_col].unique()]
    perm = np.empty(n_perm)
    for i in range(n_perm):
        a2 = arm.copy()
        for ix in groups:
            a2[ix] = rng.permutation(arm[ix])
        perm[i] = _effect(y, a2, treat, control)
    p = (np.sum(np.abs(perm) >= abs(est)) + 1) / (n_perm + 1)
    t_ix, c_ix = np.where(arm == treat)[0], np.where(arm == control)[0]
    boots = np.array([y[rng.choice(t_ix, len(t_ix))].mean() - y[rng.choice(c_ix, len(c_ix))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi), "p_value": float(p), "n_treat": len(t_ix), "n_control": len(c_ix)}


def decision(effect: dict, hurdle: float = 0.0) -> str:
    """Scale if the whole CI is above the hurdle, stop if the whole CI is below it, otherwise inconclusive."""
    if effect["ci_low"] > hurdle:
        return "SCALE"
    if effect["ci_high"] < hurdle:
        return "STOP"
    return "INCONCLUSIVE (extend the pilot or redesign the offer)"


def store_outcomes(pilot_store: pd.DataFrame, margins=(0.55, 0.65, 0.75)) -> pd.DataFrame:
    """Store-level outcomes from pre/post weekly totals of the target daypart.

    Needs: store_id, arm, and for target daypart weeks: net_pre, net_post, disc_pre, disc_post, checks_pre, checks_post
    (weekly averages), plus optional pred_net_post (forecast of net sales for the post window).
    """
    d = pilot_store.copy()
    d["ln_checks"] = np.log(d["checks_post"] / d["checks_pre"])
    d["ln_net"] = np.log(d["net_post"] / d["net_pre"])
    if "pred_net_post" in d:
        d["ln_net_adj"] = np.log(d["net_post"] / d["pred_net_post"])
    if "net_other_pre" in d:                       # guardrail: other dayparts of the same store (cannibalization)
        d["ln_net_other"] = np.log((d["net_other_post"] + 1) / (d["net_other_pre"] + 1))
    for m in margins:
        d[f"dcontrib_m{int(m * 100)}"] = contribution(d["net_post"], d["disc_post"], m) - contribution(d["net_pre"], d["disc_pre"], m)
    return d


def uplift_targeting(df: pd.DataFrame, x_cols, y_col: str, treat: str, control: str = "control", arm_col: str = "arm",
                     k_folds: int = 5, n_perm: int = 300, alpha_ridge: float = 5.0, seed: int = 3) -> dict:
    """Which stores respond most? Cross-fitted ridge T-learner + realized lift of the predicted top half vs bottom half.

    Ascarza (2018): target by predicted SENSITIVITY to the offer (uplift), not by risk or baseline level. The comparison is done
    on held-out stores only, and its p-value re-runs the whole procedure with shuffled arm labels. Treat it as exploratory:
    with ~40 stores per arm the power to detect heterogeneity is low.
    """
    d = df[df[arm_col].isin([treat, control])].reset_index(drop=True)
    X = d[list(x_cols)].to_numpy(float)
    X = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    y = d[y_col].to_numpy(float)

    def run(arm_bool, rng):
        pred = np.zeros(len(d))
        folds = rng.permutation(len(d)) % k_folds
        for k in range(k_folds):
            tr, te = folds != k, folds == k
            mt = Ridge(alpha=alpha_ridge).fit(X[tr & arm_bool], y[tr & arm_bool])
            mc = Ridge(alpha=alpha_ridge).fit(X[tr & ~arm_bool], y[tr & ~arm_bool])
            pred[te] = mt.predict(X[te]) - mc.predict(X[te])
        top = pred >= np.median(pred)
        eff = lambda msk: y[msk & arm_bool].mean() - y[msk & ~arm_bool].mean()
        return eff(top) - eff(~top), pred, eff(top), eff(~top)

    arm_bool = (d[arm_col] == treat).to_numpy()
    obs, pred, top_eff, bot_eff = run(arm_bool, np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    null = np.array([run(rng.permutation(arm_bool), rng)[0] for _ in range(n_perm)])
    return {"top_half_effect": top_eff, "bottom_half_effect": bot_eff, "difference": obs,
            "p_value": float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)),
            "predicted_uplift": pd.Series(pred, index=d["store_id"] if "store_id" in d else None)}


# ══════════════════════════ 5. OFFER DESIGN AND ALTERNATIVE ANALYSES ════════════════════════════
def evaluate_offer(offer: dict, ticket, weekly_checks, m=0.65, eligible_share=1.0, mde=None, stores=38, weeks=6) -> dict:
    """Economics of one candidate offer for a typical store-daypart.

    offer = {'name', 'kind': 'pct' | 'free', 'tau', and 'd' (pct) or 'item_price', 'e', 'kappa' (free; BOGO uses the same math)}.
    Returns the break-even uplift, the weekly and pilot cost if the offer adds no traffic, the share of redeemers that must be
    NEW customers for the offer to pay, and (if mde is given) the 'blind zone': lifts that pay but the pilot cannot detect.
    """
    tau = offer["tau"]
    if offer["kind"] == "pct":
        be = float(breakeven_discount(m, offer["d"], tau)); share = tau
        cost = -float(profit_per_week_discount(weekly_checks, ticket, m, offer["d"], tau, 0.0))
    else:
        e = offer.get("e", eligible_share); kappa = offer.get("kappa", 0.3)
        be = float(breakeven_free_item(m, ticket, offer["item_price"], tau, e, kappa)); share = tau * e
        cost = -float(profit_per_week_free_item(weekly_checks, ticket, m, offer["item_price"], tau, e, 0.0, kappa))
    out = {"offer": offer["name"], "breakeven_uplift": be, "share_of_redeemers_that_must_be_new": be / share,
           "weekly_cost_if_no_lift_per_store": cost, "pilot_cost_if_no_lift": cost * stores * weeks}
    if mde is not None:
        out["blind_zone_pp"] = max(0.0, mde - be)
    return out


def simulate_pilot_offers(assigned: pd.DataFrame, offers: dict, cannibal: float = 0.0, other_ratio: float = 3.5,
                          base_disc_rate: float = 0.019, seed: int = 5) -> pd.DataFrame:
    """DEMO ONLY: fabricate pilot outcomes that are consistent with the offer economics (never report these numbers).

    offers = {'A': {'kind': 'pct', 'd', 'tau', 'u'}, 'B': {'kind': 'free', 'item_price', 'tau', 'e', 'kappa', 'u'}}, where u is
    the relative lift in checks. cannibal = share of the extra checks that are taken away from the other dayparts.
    """
    rng = np.random.default_rng(seed)
    d = assigned.copy().reset_index(drop=True)
    n = len(d)
    T = d["avg_ticket"].to_numpy(float)
    u = np.array([offers.get(a, {}).get("u", 0.0) for a in d["arm"]], dtype=float)
    d["checks_pre"] = d["weekly_checks"] * rng.normal(1, 0.03, n)
    d["checks_post"] = d["weekly_checks"] * np.exp(rng.normal(0, 0.05, n)) * (1 + u)
    net_per, disc_per = T.copy(), T * base_disc_rate
    for arm, o in offers.items():
        k = (d["arm"] == arm).to_numpy()
        if o["kind"] == "pct":
            net_per[k] = T[k] * (1 - o["d"] * o["tau"]); disc_per[k] = T[k] * (base_disc_rate + o["d"] * o["tau"])
        else:
            net_per[k] = T[k] - o["tau"] * o["e"] * o.get("kappa", 0.3) * o["item_price"]
            disc_per[k] = T[k] * base_disc_rate + o["tau"] * o["e"] * o["item_price"]
    d["net_pre"] = d["checks_pre"] * T; d["disc_pre"] = d["net_pre"] * base_disc_rate
    d["net_post"] = d["checks_post"] * net_per; d["disc_post"] = d["checks_post"] * disc_per
    d["net_other_pre"] = d["net_pre"] * other_ratio
    extra = d["weekly_checks"] * u
    d["net_other_post"] = d["net_other_pre"] * np.exp(rng.normal(0, 0.03, n)) - cannibal * extra * T
    return d


def store_window_blocks(panel: pd.DataFrame, daypart: str, window: int, pre: int = 4, stride: int = 2) -> list:
    """Store-level pre/post blocks from the checks panel (needs txn_date, store_id, daypart, checks).

    y = ln(post weekly checks / pre weekly checks), x = ln(pre / the 4 weeks before pre) = the store's own recent trend.
    Both are centred on the chain median, which removes chain-wide shifts (they cancel between arms that run together).
    """
    p = add_calendar(panel[panel["daypart"] == daypart])
    wk = p.groupby(["store_id", "week_idx"])["checks"].sum().unstack()
    weeks = list(wk.columns)[1:-1]                      # first and last week are partial
    out = []
    for s in range(2 * pre, len(weeks) - window + 1, stride):
        d = pd.concat({"post": wk[weeks[s:s + window]].sum(axis=1) / window,
                       "cur": wk[weeks[s - pre:s]].sum(axis=1) / pre,
                       "prev": wk[weeks[s - 2 * pre:s - pre]].sum(axis=1) / pre}, axis=1)
        d = d[(d > 0).all(axis=1)]
        if len(d) < 30:
            continue
        y, x = np.log(d["post"] / d["cur"]), np.log(d["cur"] / d["prev"])
        out.append({"y": (y - y.median()).to_numpy(), "x": (x - x.median()).to_numpy()})
    return out


def _ols_treatment_p(y, trt, x) -> float:
    X = np.column_stack([np.ones(len(y)), trt, x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    cov = (resid @ resid / df) * np.linalg.inv(X.T @ X)
    return float(2 * stats.t.sf(abs(beta[1] / np.sqrt(cov[1, 1])), df))


def empirical_power_methods(blocks, n_per_arm: int, effect: float, method: str = "raw", n_sim: int = 400,
                            alpha: float = 0.025, seed: int = 0) -> float:
    """Power of three analyses of the same simulated pilots (random stores and arms, known lift injected in the treated arm).

    raw    = Welch t-test on the store change ln(post/pre).
    ancova = same change, adjusted by regression for each store's own recent trend (x).
    paired = stores are sorted by recent trend and paired; arms are randomized INSIDE each pair; paired t-test.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sim):
        b = blocks[int(rng.integers(len(blocks)))]
        if len(b["y"]) < 2 * n_per_arm:
            return float("nan")
        idx = rng.permutation(len(b["y"]))[: 2 * n_per_arm]
        y, x = b["y"][idx], b["x"][idx]
        lift = np.log1p(effect)
        if method == "paired":
            o = np.argsort(x); y = y[o]
            a, c = y[0::2], y[1::2]
            flip = rng.integers(0, 2, n_per_arm) == 1
            p = stats.ttest_rel(np.where(flip, a, c) + lift, np.where(flip, c, a)).pvalue
        else:
            trt = np.r_[np.zeros(n_per_arm), np.ones(n_per_arm)]
            yy = y + trt * lift
            p = (stats.ttest_ind(yy[trt == 1], yy[trt == 0], equal_var=False).pvalue if method == "raw"
                 else _ols_treatment_p(yy, trt, x))
        hits += p < alpha
    return hits / n_sim


def power_table_methods(panel, daypart, windows=(4, 6, 8), n_grid=(25, 37, 56), effects=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08),
                        n_sim=300, alpha=0.025, methods=("raw", "ancova", "paired")) -> pd.DataFrame:
    rows = []
    for w in windows:
        blocks = store_window_blocks(panel, daypart, w)
        if not blocks:
            continue
        for m in methods:
            for n in n_grid:
                for e in effects:
                    rows.append({"weeks": w, "metric": m, "stores_per_arm": n, "effect": e,
                                 "power": empirical_power_methods(blocks, n, e, m, n_sim, alpha, seed=w * 1000 + n)})
    return pd.DataFrame(rows)


# ══════════════════════════ 4. SALES BRIDGE (price / mix / basket / traffic) ═════════════════════
# Question: between two comparable windows, how much of the change in net sales (and in the average ticket) comes from
# traffic, basket size, product mix, list price, new / dropped items and discounts?
# Everything reconciles to fact_check.net_sales by construction: the last bucket ("other") is the remainder.
#
# Per-check algebra (a = net_sales / checks; q_i = units of item i per check; P_i = average list price per unit):
#   a = sum_i q_i P_i  (continuing items)  +  new-item gross  -  deductions
#   basket = (u1 - u0) * Pbar0                         u = units per check, Pbar0 = base average price of continuing items
#   mix    = sum_i q1_i P0_i - u1 * Pbar0              same total units, different product shares, base prices
#   price  = sum_i q1_i (P1_i - P0_i)                  same units as the comparison period, new vs base list price
#   new    = (new-item gross per check in 1) - (dropped-item gross per check in 0)
#   coupons / check discount / other = minus the change of each deduction per check
#   total sales bridge: traffic = (N1 - N0) * a0 ; every other bucket = N1 * its per-check value.
_BRIDGE_FILTER = "NOT c.has_void AND c.is_analysis_ready AND c.promo_program <> 'FREE'"   # same filter as the dashboards


def bridge_period_case(base: tuple, comp: tuple, col="d.full_date") -> str:
    return (f"CASE WHEN {col} BETWEEN DATE'{base[0]}' AND DATE'{base[1]}' THEN 'base' "
            f"WHEN {col} BETWEEN DATE'{comp[0]}' AND DATE'{comp[1]}' THEN 'comp' END")


def bridge_items_sql(base: tuple, comp: tuple, catalog="tacobueno", star="discounting_dim") -> str:
    """Units and gross list-price sales of sale lines by period x report group x menu item (the filter matches the dashboards).
    Items are keyed by NAME, not by POS code, because the code format changed on 2026-07-19/20."""
    return f"""
    SELECT {bridge_period_case(base, comp)} AS period, i.report_group, i.menu_item,
           SUM(l.quantity) AS units, SUM(l.gross_amount) AS gross
    FROM {catalog}.{star}.fact_transaction_line l
    JOIN {catalog}.{star}.fact_check c ON l.check_key = c.check_key
    JOIN {catalog}.{star}.dim_date d ON l.date_key = d.date_key
    JOIN {catalog}.{star}.dim_item i ON l.item_key = i.item_key
    WHERE ((d.full_date BETWEEN DATE'{base[0]}' AND DATE'{base[1]}') OR (d.full_date BETWEEN DATE'{comp[0]}' AND DATE'{comp[1]}'))
      AND l.is_analysis_ready AND l.is_sale_line AND NOT l.is_voided AND {_BRIDGE_FILTER}
    GROUP BY 1, 2, 3"""


def bridge_checks_sql(base: tuple, comp: tuple, catalog="tacobueno", star="discounting_dim") -> str:
    """Check-level totals by period: checks, net sales and the deductions that separate sale-line gross from net sales."""
    return f"""
    SELECT {bridge_period_case(base, comp)} AS period, COUNT(*) AS checks, SUM(c.net_sales) AS net_sales,
           SUM(COALESCE(c.coupon_amount, 0)) AS coupon_amount, SUM(COALESCE(c.check_discount, 0)) AS check_discount,
           SUM(COALESCE(c.item_discount, 0)) AS item_discount
    FROM {catalog}.{star}.fact_check c JOIN {catalog}.{star}.dim_date d ON c.date_key = d.date_key
    WHERE ((d.full_date BETWEEN DATE'{base[0]}' AND DATE'{base[1]}') OR (d.full_date BETWEEN DATE'{comp[0]}' AND DATE'{comp[1]}'))
      AND {_BRIDGE_FILTER}
    GROUP BY 1"""


def sales_bridge(items: pd.DataFrame, checks: pd.DataFrame, level: str = "menu_item") -> dict:
    """Decompose the change in average ticket and in total net sales between period 'base' and 'comp'.

    items : columns period, report_group, menu_item, units, gross      (sale lines only)
    checks: columns period, checks, net_sales, coupon_amount, check_discount[, item_discount]
    level : 'menu_item' (finest) or 'report_group' (more robust if names changed).
    Returns {'aov': DataFrame, 'total': DataFrame, 'summary': dict, 'items': DataFrame (continuing items with their price change)}.
    """
    it = items.copy()
    it[["units", "gross"]] = it[["units", "gross"]].astype(float)
    it = it[it["period"].isin(["base", "comp"])]
    # Sale lines whose item has no name / group in dim_item must NOT be dropped by the pandas group-by (it ignores NULL keys):
    # that would remove their gross from the buckets but not from the totals and leave an unexplained gap.
    it["report_group"] = it["report_group"].fillna("(no group)")
    it["menu_item"] = it["menu_item"].fillna("(no name)")
    unnamed = it[(it["report_group"] == "(no group)") | (it["menu_item"] == "(no name)")].groupby("period")["gross"].sum()
    ck = checks.set_index("period").astype(float)           # Spark returns Decimal for SUM of money columns
    N0, N1 = float(ck.loc["base", "checks"]), float(ck.loc["comp", "checks"])
    S0, S1 = float(ck.loc["base", "net_sales"]), float(ck.loc["comp", "net_sales"])
    a0, a1 = S0 / N0, S1 / N1

    key = ["report_group"] if level == "report_group" else ["report_group", "menu_item"]
    g = it.groupby(["period"] + key)[["units", "gross"]].sum().reset_index()
    w = g.pivot_table(index=key, columns="period", values=["units", "gross"], aggfunc="sum").fillna(0.0)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    for c in ["units_base", "units_comp", "gross_base", "gross_comp"]:
        if c not in w.columns:
            w[c] = 0.0
    cont = (w["units_base"] > 0) & (w["units_comp"] > 0) & (w["gross_base"] > 0) & (w["gross_comp"] > 0)
    c_, new_, drop_ = w[cont], w[(w["units_base"] == 0) & (w["units_comp"] > 0)], w[(w["units_base"] > 0) & (w["units_comp"] == 0)]
    # items that exist in both periods but with a non-positive gross are treated like dropped / new ones
    odd = w[~cont & (w["units_base"] > 0) & (w["units_comp"] > 0)]
    new_gross1 = new_["gross_comp"].sum() + odd["gross_comp"].sum()
    drop_gross0 = drop_["gross_base"].sum() + odd["gross_base"].sum()

    P0 = c_["gross_base"] / c_["units_base"]
    P1 = c_["gross_comp"] / c_["units_comp"]
    q0, q1 = c_["units_base"] / N0, c_["units_comp"] / N1                       # units per check
    u0, u1 = q0.sum(), q1.sum()
    Pbar0 = (q0 * P0).sum() / u0
    basket = (u1 - u0) * Pbar0
    mix = (q1 * P0).sum() - u1 * Pbar0
    price = (q1 * (P1 - P0)).sum()
    new = new_gross1 / N1 - drop_gross0 / N0

    G0, G1 = it[it.period == "base"]["gross"].sum(), it[it.period == "comp"]["gross"].sum()     # all sale-line gross
    D0, D1 = (G0 - S0) / N0, (G1 - S1) / N1                                                      # deductions per check
    cp0, cp1 = float(ck.loc["base", "coupon_amount"]) / N0, float(ck.loc["comp", "coupon_amount"]) / N1
    cd0, cd1 = float(ck.loc["base", "check_discount"]) / N0, float(ck.loc["comp", "check_discount"]) / N1
    coupons = -(cp1 - cp0)
    chk_disc = -(cd1 - cd0)
    other = -(D1 - D0) - coupons - chk_disc

    rows = [("Basket size (more or fewer units per check)", basket), ("Product mix", mix), ("List price", price),
            ("New vs dropped items", new), ("Coupon lines", coupons), ("Check discounts", chk_disc), ("Other (remainder)", other)]
    aov = pd.DataFrame(rows, columns=["bucket", "usd_per_check"])
    aov["pct_of_base_aov"] = aov["usd_per_check"] / a0
    # Reconciliation: the buckets add up to the change in AOV except for sale-line gross of items with zero / negative units,
    # which belong to no bucket. That (normally ~0) gap is reported in the summary and folded into 'other' so the table always adds up.
    gap = aov["usd_per_check"].sum() - (a1 - a0)
    aov.loc[aov.bucket == "Other (remainder)", "usd_per_check"] -= gap
    aov["pct_of_base_aov"] = aov["usd_per_check"] / a0

    tot = aov.copy()
    tot["usd"] = tot["usd_per_check"] * N1
    tot = pd.concat([pd.DataFrame([{"bucket": "Traffic (more or fewer checks, at base ticket)", "usd": (N1 - N0) * a0}]),
                     tot[["bucket", "usd"]]], ignore_index=True)
    tot["pct_of_base_sales"] = tot["usd"] / S0
    items_out = c_.assign(price_base=P0, price_comp=P1, price_change=P1 / P0 - 1, units_per_check_base=q0, units_per_check_comp=q1)
    items_out = items_out.sort_values("gross_comp", ascending=False).reset_index()
    coverage = c_["gross_comp"].sum() / max(G1, 1e-9)
    summary = dict(checks_base=N0, checks_comp=N1, net_sales_base=S0, net_sales_comp=S1, aov_base=a0, aov_comp=a1,
                   aov_change=a1 / a0 - 1, sales_change=S1 / S0 - 1, traffic_change=N1 / N0 - 1,
                   gross_per_check_base=G0 / N0, gross_per_check_comp=G1 / N1, gross_per_check_change=(G1 / N1) / (G0 / N0) - 1,
                   units_per_check_base=u0, units_per_check_comp=u1, price_index=float((q1 * P1).sum() / (q1 * P0).sum() - 1),
                   continuing_share_of_comp_gross=float(coverage), n_continuing=int(len(c_)), n_new=int(len(new_)), n_dropped=int(len(drop_)),
                   item_discount_base=float(ck.loc["base"].get("item_discount", np.nan)) / N0,
                   item_discount_comp=float(ck.loc["comp"].get("item_discount", np.nan)) / N1,
                   unnamed_gross_share_base=float(unnamed.get("base", 0.0) / max(G0, 1e-9)),
                   unnamed_gross_share_comp=float(unnamed.get("comp", 0.0) / max(G1, 1e-9)),
                   reconciliation_gap=float(gap))
    return {"aov": aov, "total": tot, "summary": summary, "items": items_out}


def waterfall(ax, labels, values, start_label, end_label, start_value, fmt="{:,.2f}", title=None, unit=""):
    """Plain matplotlib waterfall (start bar, one bar per bucket, end bar)."""
    levels = [start_value]
    for v in values:
        levels.append(levels[-1] + v)
    xs = range(len(values) + 2)
    ax.bar(0, start_value, color="#6b7280")
    for i, v in enumerate(values, start=1):
        ax.bar(i, v, bottom=levels[i - 1], color="#16a34a" if v >= 0 else "#dc2626")
        ax.text(i, max(levels[i - 1], levels[i]), ("+" if v >= 0 else "") + fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.bar(len(values) + 1, levels[-1], color="#6b7280")
    ax.text(0, start_value, fmt.format(start_value), ha="center", va="bottom", fontsize=8)
    ax.text(len(values) + 1, levels[-1], fmt.format(levels[-1]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(xs)); ax.set_xticklabels([start_label] + list(labels) + [end_label], rotation=30, ha="right", fontsize=8)
    lo, hi = min(levels), max(levels)
    pad = (hi - lo) * 0.25 + 1e-9
    ax.set_ylim(max(lo - pad, 0), hi + pad)
    if title:
        ax.set_title(title)
    if unit:
        ax.set_ylabel(unit)


# ══════════════════════════ 5. STORE ARCHETYPES (PCA + clustering) ═══════════════════════════════
def store_profile_sql(start: str, end: str, catalog="tacobueno", star="discounting_dim") -> str:
    """One row per store: size, ticket, daypart / weekend / channel mix and promotion intensity over [start, end]
    (same filter as the dashboards: no voids, analysis-ready, employee meals out)."""
    return f"""
    WITH c AS (
      SELECT c.store_key AS store_id, d.full_date, c.net_sales, c.priced_units, c.discount_rate, c.is_promo_check, c.hour_24,
             COALESCE(ch.channel_group, 'Unknown') AS channel_group
      FROM {catalog}.{star}.fact_check c
      JOIN {catalog}.{star}.dim_date d ON c.date_key = d.date_key
      LEFT JOIN {catalog}.{star}.dim_channel ch ON c.channel_key = ch.channel_key
      WHERE d.full_date BETWEEN DATE'{start}' AND DATE'{end}' AND c.store_key <> -1
        AND NOT c.has_void AND c.is_analysis_ready AND c.promo_program <> 'FREE')
    SELECT store_id, COUNT(*) AS checks, COUNT(DISTINCT full_date) AS active_days, SUM(net_sales) AS net_sales,
           SUM(priced_units) AS units,
           SUM(CASE WHEN hour_24 < 11 THEN 1 ELSE 0 END) AS n_morning, SUM(CASE WHEN hour_24 >= 11 AND hour_24 < 14 THEN 1 ELSE 0 END) AS n_lunch,
           SUM(CASE WHEN hour_24 >= 14 AND hour_24 < 17 THEN 1 ELSE 0 END) AS n_afternoon, SUM(CASE WHEN hour_24 >= 17 AND hour_24 < 20 THEN 1 ELSE 0 END) AS n_dinner,
           SUM(CASE WHEN hour_24 >= 20 THEN 1 ELSE 0 END) AS n_late,
           SUM(CASE WHEN DAYOFWEEK(full_date) IN (1, 7) THEN 1 ELSE 0 END) AS n_weekend,
           SUM(CASE WHEN is_promo_check THEN 1 ELSE 0 END) AS n_promo, SUM(COALESCE(discount_rate, 0)) AS disc_rate_sum,
           channel_group
    FROM c GROUP BY store_id, channel_group"""


def build_store_features(raw: pd.DataFrame, min_checks: int = 500) -> pd.DataFrame:
    """Turn store_profile_sql output (one row per store x channel group) into one row of comparable features per store."""
    r = raw.copy()
    num = [c for c in r.columns if c not in ("store_id", "channel_group")]
    r[num] = r[num].astype(float)
    ch = r.pivot_table(index="store_id", columns="channel_group", values="checks", aggfunc="sum").fillna(0.0)
    ch = ch.div(ch.sum(axis=1), axis=0).add_prefix("share_channel_")
    # hours / weekend / promo columns repeat per channel group row (they are counts of checks of that group): sum them
    s = r.groupby("store_id")[["checks", "net_sales", "units", "n_morning", "n_lunch", "n_afternoon", "n_dinner", "n_late",
                               "n_weekend", "n_promo", "disc_rate_sum"]].sum()
    days = r.groupby("store_id")["active_days"].max()
    f = pd.DataFrame(index=s.index)
    f["checks"] = s["checks"]
    f["weekly_checks"] = s["checks"] / days * 7.0
    f["aov"] = s["net_sales"] / s["checks"]
    f["units_per_check"] = s["units"] / s["checks"]
    for dp_ in ["morning", "lunch", "afternoon", "dinner", "late"]:
        f[f"share_{dp_}"] = s[f"n_{dp_}"] / s["checks"]
    f["share_weekend"] = s["n_weekend"] / s["checks"]
    f["promo_check_share"] = s["n_promo"] / s["checks"]
    f["avg_discount_rate"] = s["disc_rate_sum"] / s["checks"]
    f = f.join(ch)
    f = f[f["checks"] >= min_checks]
    # drop channel groups that are tiny everywhere (they only add noise) and constant columns
    drop = [c for c in f.columns if c.startswith("share_channel_") and f[c].mean() < 0.02]
    f = f.drop(columns=drop)
    f = f.loc[:, f.std() > 1e-12]
    return f.reset_index()


ARCHETYPE_FEATURES_DEFAULT = ["weekly_checks", "aov", "units_per_check", "share_morning", "share_lunch", "share_afternoon",
                              "share_dinner", "share_late", "share_weekend", "promo_check_share", "avg_discount_rate"]


def fit_archetypes(feat: pd.DataFrame, cols=None, k_range=range(2, 8), var_target: float = 0.85, seed: int = 0, max_k: int = 5) -> dict:
    """Standardize -> PCA (keep var_target of the variance) -> KMeans for each k, choose k by silhouette (at most max_k so every
    archetype stays easy to describe), and report how stable the grouping is (adjusted Rand index across restarts)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    cols = [c for c in (cols or ARCHETYPE_FEATURES_DEFAULT + [c for c in feat.columns if c.startswith("share_channel_")]) if c in feat.columns]
    X = feat[cols].copy()
    lo, hi = X.quantile(0.02), X.quantile(0.98)
    Xw = X.clip(lo, hi, axis=1)                                   # winsorize: one odd store must not define a cluster
    Z = StandardScaler().fit_transform(Xw)
    pca = PCA().fit(Z)
    n_comp = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), var_target) + 1)
    pca = PCA(n_components=max(n_comp, 2), random_state=seed).fit(Z)
    T = pca.transform(Z)
    rows, models = [], {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(T)
        labs = [KMeans(n_clusters=k, n_init=1, random_state=seed + 1 + j).fit_predict(T) for j in range(8)]
        ari = float(np.mean([adjusted_rand_score(km.labels_, l) for l in labs]))
        sil = float(silhouette_score(T, km.labels_))
        rows.append({"k": k, "silhouette": sil, "stability_ari": ari, "min_cluster_size": int(np.bincount(km.labels_).min())})
        models[k] = km
    sel = pd.DataFrame(rows)
    ok = sel[(sel.k <= max_k) & (sel.min_cluster_size >= 5)]
    best_k = int((ok if len(ok) else sel).sort_values(["silhouette", "stability_ari"], ascending=False).iloc[0]["k"])
    labels = models[best_k].labels_
    # order the archetypes by size so the numbering is stable: 1 = largest volume
    order = feat.assign(_l=labels).groupby("_l")["weekly_checks"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order, start=1)}
    labels = np.array([remap[l] for l in labels])
    out = feat.copy()
    out["archetype"] = labels
    out[["pc1", "pc2"]] = T[:, :2]
    return {"features": out, "cols": cols, "pca": pca, "selection": sel, "k": best_k, "n_components": pca.n_components_,
            "loadings": pd.DataFrame(pca.components_[:min(3, pca.n_components_)].T, index=cols, columns=[f"PC{i + 1}" for i in range(min(3, pca.n_components_))]),
            "explained": pca.explained_variance_ratio_}


def describe_archetypes(res: dict) -> pd.DataFrame:
    """Average of each feature per archetype, plus a plain-words tag built from the two most distinctive features."""
    f, cols = res["features"], res["cols"]
    prof = f.groupby("archetype")[cols].mean()
    prof.insert(0, "stores", f.groupby("archetype").size())
    z = (prof[cols] - f[cols].mean()) / f[cols].std().replace(0, np.nan)
    words = {"weekly_checks": ("high volume", "low volume"), "aov": ("high ticket", "low ticket"),
             "units_per_check": ("big baskets", "small baskets"), "share_morning": ("morning-heavy", "few mornings"),
             "share_lunch": ("lunch-heavy", "light lunch"), "share_afternoon": ("strong afternoon", "weak afternoon"),
             "share_dinner": ("dinner-heavy", "light dinner"), "share_late": ("late-night", "closes early"),
             "share_weekend": ("weekend-heavy", "weekday-heavy"), "promo_check_share": ("promo-heavy", "few promotions"),
             "avg_discount_rate": ("deep discounts", "shallow discounts")}
    tags = []
    for a in prof.index:
        zz = z.loc[a].dropna()
        top = zz.reindex(zz.abs().sort_values(ascending=False).index)[:2]
        parts = []
        for c, v in top.items():
            if c.startswith("share_channel_"):
                parts.append(("more " if v > 0 else "less ") + c.replace("share_channel_", "").lower())
            else:
                parts.append(words.get(c, (c + " high", c + " low"))[0 if v > 0 else 1])
        tags.append(", ".join(parts))
    prof.insert(1, "tag", tags)
    return prof.round(3).reset_index()
