# Databricks notebook source
# MAGIC %md
# MAGIC # Price elasticity - configurable price event (list-price increase or end of a promo)
# MAGIC
# MAGIC **Design.** This business's price events reach almost every store in the same week, so there are no control stores.
# MAGIC The variation comes from the **items**: some changed price (treated) and others did not (control), within the same weeks.
# MAGIC The relevant price is the **effective price** (gross minus discount, per unit), so that the end of a promo counts as an increase.
# MAGIC
# MAGIC **Model.** Poisson regression (PPML): `units ~ ln(price) + item fixed effect + week fixed effect`.
# MAGIC The coefficient of `ln(price)` reads directly as the **elasticity**.
# MAGIC
# MAGIC **Rules.** Only units with a positive price (`is_sale_line`); with the effective price, free lines are excluded too;
# MAGIC do not mix POS regimes within a window; the event week is excluded. With ~10 treated items there are few "clusters", so besides clustered errors
# MAGIC there is a **permutation test** and an **event study** with a pre-trends test.

# COMMAND ----------

%pip install statsmodels 
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# --- Configuration ---------------------------------------------------------
# Event 1 (recommended): end of the $2.00 promo, chain-wide on Saturday 2025-03-15
PANEL_START = "2025-01-27"      # Monday; first full day with data
PANEL_END = "2025-04-20"        # Sunday; right before the 2025-04-21 list-price increase
EVENT_WEEK = "2025-03-17"       # event week (Monday)
# Event 2: April 2025 list-price increase -> PANEL_START="2025-03-17", PANEL_END="2025-07-13", EVENT_WEEK="2025-04-21"
# Event 3 (descriptive only): July 2026 increase -> "2026-02-02", "2026-09-27", "2026-07-06", TXN_TYPES=("Regular Sale",)
TOP_N_ITEMS = 40                # items with the most units in the window
THRESHOLD = 1.03                # an item "went up" if its median price rises >= 3%
GREY_ZONE_MIN = 1.005           # between 0.5% and 3%: ambiguous, excluded
SEGMENT = "daypart"             # "daypart" | "channel_group" | "all"
MIN_PRE_UNITS = 200             # minimum units per item in the 4 previous weeks
N_PERM = 500                    # permutations for the randomization test
MIN_CONTROLS = 10               # fewer control items than this => the design is not reliable
# Transaction types that count as a sale. New regime (2026): only "Regular Sale".
# For 2025 (old regime) use ("Regular Sale", "Discount"): discounted items were sold too.
TXN_TYPES = ("Regular Sale", "Discount")
# "effective": effective price = (gross - discount) / units (recommended: captures promos that start or end)
# "list": median menu_price (list price)
PRICE_BASIS = "effective"
# Items that are not products with a comparable menu price (donations, extras/modifiers)
EXCLUDE_ITEM_REGEX = "(?i)donation|^extra |substitut"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Weekly panel per item (Spark -> pandas)

# COMMAND ----------

if SEGMENT == "daypart":
    seg_expr = """CASE WHEN f.hour_24 IS NULL THEN 'unknown'
                       WHEN f.hour_24 < 11 THEN '1_morning'
                       WHEN f.hour_24 < 14 THEN '2_lunch'
                       WHEN f.hour_24 < 17 THEN '3_afternoon'
                       WHEN f.hour_24 < 20 THEN '4_dinner'
                       ELSE '5_late' END"""
elif SEGMENT == "channel_group":
    seg_expr = "ch.channel_group"
else:
    seg_expr = "'all'"

types_sql = ",".join("'" + t + "'" for t in TXN_TYPES)
# With the effective price, free lines are excluded (a free item is a different program, not a response to price)
free_filter = ("AND (f.gross_amount - f.discount_amount) / NULLIF(f.quantity, 0) > 0.01"
               if PRICE_BASIS == "effective" else "")
base_sql = f"""
SELECT f.item_key,
       CAST(date_trunc('WEEK', d.full_date) AS DATE) AS week_start,
       {seg_expr} AS seg,
       f.quantity, f.menu_price, f.gross_amount, f.discount_amount
FROM tacobueno.discounting_dim.fact_transaction_line f
JOIN tacobueno.discounting_dim.dim_date d ON f.date_key = d.date_key
JOIN tacobueno.discounting_dim.dim_transaction_type t
     ON f.transaction_type_key = t.transaction_type_key
JOIN tacobueno.discounting_dim.dim_channel ch ON f.channel_key = ch.channel_key
WHERE f.is_sale_line
  AND t.transaction_type IN ({types_sql})
  AND d.full_date BETWEEN DATE'{PANEL_START}' AND DATE'{PANEL_END}'
  {free_filter}
"""
spark.sql(base_sql).createOrReplaceTempView("el_base")

items_pd = spark.sql(f"""
    SELECT b.item_key, i.menu_item, SUM(b.quantity) AS units
    FROM el_base b
    JOIN tacobueno.discounting_dim.dim_item i ON b.item_key = i.item_key
    WHERE i.menu_item IS NOT NULL AND NOT (i.menu_item RLIKE '{EXCLUDE_ITEM_REGEX}')
    GROUP BY 1, 2 ORDER BY units DESC LIMIT {TOP_N_ITEMS}
""").toPandas()
ids = ",".join(str(int(x)) for x in items_pd["item_key"])

units_pd = spark.sql(f"""
    SELECT item_key, week_start, seg, SUM(quantity) AS units
    FROM el_base WHERE item_key IN ({ids}) GROUP BY 1, 2, 3
""").toPandas()

if PRICE_BASIS == "effective":
    price_expr = "SUM(gross_amount - discount_amount) / SUM(quantity)"
else:
    price_expr = "percentile_approx(menu_price, 0.5)"
# The column is called list_price for compatibility, but it holds the price according to PRICE_BASIS
price_pd = spark.sql(f"""
    SELECT item_key, week_start, {price_expr} AS list_price
    FROM el_base WHERE item_key IN ({ids}) GROUP BY 1, 2
""").toPandas()

print(units_pd.shape, price_pd.shape, items_pd.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Functions (preparation and estimation)

# COMMAND ----------

def prepare(units_pd, price_pd, event_week, thr=THRESHOLD, grey_min=GREY_ZONE_MIN,
            min_pre_units=MIN_PRE_UNITS):
    """Fill the item x week x segment grid with zeros and flag treated items."""
    u = units_pd.copy()
    p = price_pd.copy()
    u["week_start"] = pd.to_datetime(u["week_start"])
    p["week_start"] = pd.to_datetime(p["week_start"])
    ev = pd.Timestamp(event_week)

    items = sorted(u["item_key"].unique())
    weeks = sorted(p["week_start"].unique())
    segs = sorted(u["seg"].unique())
    grid = pd.MultiIndex.from_product([items, weeks, segs],
                                      names=["item_key", "week_start", "seg"]).to_frame(index=False)
    df = grid.merge(u, how="left", on=["item_key", "week_start", "seg"])
    df["units"] = df["units"].fillna(0).astype(float)
    df = df.merge(p, how="left", on=["item_key", "week_start"])
    df = df.sort_values(["item_key", "week_start", "seg"])
    df["list_price"] = df.groupby("item_key")["list_price"].transform(lambda s: s.ffill().bfill())
    df["rel_week"] = ((df["week_start"] - ev).dt.days // 7).astype(int)

    # Price before (rel -5..-2) vs. after (rel +1..+4), per item
    wk = df.drop_duplicates(["item_key", "week_start"])
    pre = wk[wk["rel_week"].between(-5, -2)].groupby("item_key")["list_price"].median()
    post = wk[wk["rel_week"].between(1, 4)].groupby("item_key")["list_price"].median()
    ratio = (post / pre).rename("price_ratio")
    pre_units = df[df["rel_week"].between(-5, -2)].groupby("item_key")["units"].sum().rename("pre_units")
    info = pd.concat([ratio, pre_units], axis=1).dropna()
    info["treated"] = info["price_ratio"] >= thr
    info["grey"] = (info["price_ratio"] > grey_min) & (info["price_ratio"] < thr)
    keep = info[(~info["grey"]) & (info["pre_units"] >= min_pre_units)].index
    df = df[df["item_key"].isin(keep)].merge(info[["price_ratio", "treated"]],
                                             left_on="item_key", right_index=True)
    df["treated"] = df["treated"].astype(int)
    df["ln_price"] = np.log(df["list_price"])
    df["week_idx"] = df["week_start"].rank(method="dense").astype(int)
    return df, info


def fit_ppml(df, cluster=True):
    """Poisson with item and week fixed effects. beta(ln_price) = elasticity."""
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["item_key"])[0]}) if cluster else {}
    return smf.glm("units ~ ln_price + C(item_key) + C(week_idx)", data=df,
                   family=sm.families.Poisson()).fit(**kw)


def perm_test(df, n_perm=N_PERM, seed=1):
    """Randomization test: randomly reassign the price paths across items."""
    rng = np.random.default_rng(seed)
    obs = fit_ppml(df, cluster=False).params["ln_price"]
    wk = df.drop_duplicates(["item_key", "week_start"]).copy()
    pre = wk[wk["rel_week"].between(-5, -2)].groupby("item_key")["ln_price"].mean()
    wk["dev"] = wk["ln_price"] - wk["item_key"].map(pre)
    paths = wk.pivot(index="week_start", columns="item_key", values="dev")
    items = list(paths.columns)
    betas = []
    for _ in range(n_perm):
        mapping = dict(zip(items, rng.permutation(items)))
        d = df.copy()
        look = paths.stack().rename("dev_perm").reset_index()
        look.columns = ["week_start", "src_item", "dev_perm"]
        d["src_item"] = d["item_key"].map(mapping)
        d = d.merge(look, on=["week_start", "src_item"], how="left")
        d["ln_price"] = d["dev_perm"]
        betas.append(fit_ppml(d, cluster=False).params["ln_price"])
    betas = np.array(betas)
    pval = (np.sum(np.abs(betas) >= abs(obs)) + 1) / (n_perm + 1)
    return obs, betas, pval


def event_study(df, ref=-1):
    """Effect per relative week for treated vs. control items (Poisson, ref = week -1).

    The "treated x relative week" variables are built by hand (without the reference week)
    so the design is not collinear with the item and week fixed effects.
    """
    d = df.copy()
    rels = sorted(r for r in d["rel_week"].unique() if r != ref)

    def col(r):
        return f"es_{'m' if r < 0 else 'p'}{abs(int(r))}"

    for r in rels:
        d[col(r)] = (d["treated"] * (d["rel_week"] == r)).astype(float)
    f = "units ~ " + " + ".join(col(r) for r in rels) + " + C(item_key) + C(week_idx)"
    m = smf.glm(f, data=d, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["item_key"])[0]})
    rows = []
    for r in rels:
        b, se = m.params[col(r)], m.bse[col(r)]
        rows.append((r, b, b - 1.96 * se, b + 1.96 * se, col(r)))
    es = pd.DataFrame(rows, columns=["rel_week", "coef", "lo", "hi", "name"]).sort_values("rel_week")
    # Pre-trends test with ONE restriction: mean of the pre-period effects = 0.
    # (A joint test with ~20 restrictions and only ~30 items as clusters is not reliable.)
    pre_names = list(es.loc[es["rel_week"] < ref, "name"])
    p_pre = np.nan
    if pre_names:
        names = list(m.params.index)
        R = np.zeros((1, len(names)))
        for n in pre_names:
            R[0, names.index(n)] = 1.0 / len(pre_names)
        p_pre = float(m.wald_test(R, scalar=True).pvalue)
    return es, p_pre


def by_segment(df):
    """Elasticity per segment (daypart or channel) + joint test of equality."""
    out = []
    for s, g in df.groupby("seg"):
        g = g[g["item_key"].isin(g.groupby("item_key")["units"].sum().loc[lambda x: x > 0].index)]
        if g["treated"].sum() == 0 or g["item_key"].nunique() < 8:
            continue
        m = fit_ppml(g)
        b, se = m.params["ln_price"], m.bse["ln_price"]
        out.append((s, b, se, b - 1.96 * se, b + 1.96 * se, g["units"].sum()))
    seg_tab = pd.DataFrame(out, columns=["seg", "elasticity", "se", "lo", "hi", "units"])

    # Pooled model with its own slope per segment and errors clustered by item
    d = df.copy()
    d["item_seg"] = d["item_key"].astype(str) + "_" + d["seg"]
    d["week_seg"] = d["week_idx"].astype(str) + "_" + d["seg"]
    segs = sorted(d["seg"].unique())
    for k, s in enumerate(segs):
        d[f"lnp_{k}"] = d["ln_price"] * (d["seg"] == s)
    f = "units ~ " + " + ".join(f"lnp_{k}" for k in range(len(segs))) + " + C(item_seg) + C(week_seg)"
    # The item_seg and week_seg fixed effects share one constant per segment (rank-deficient on
    # purpose); the per-segment slopes are identified, so the warning is silenced.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.glm(f, data=d, family=sm.families.Poisson()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d["item_key"])[0]})
    names = list(m.params.index)
    idx = [names.index(f"lnp_{k}") for k in range(len(segs))]
    R = np.zeros((len(segs) - 1, len(names)))
    for r in range(len(segs) - 1):
        R[r, idx[r]], R[r, idx[r + 1]] = 1.0, -1.0
    p_equal = float(m.wald_test(R, scalar=True).pvalue)
    return seg_tab, p_equal


def plot_event_study(es, p_pre, path=None):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhline(0, color="gray", lw=1)
    ax.axvline(-0.5, color="red", ls="--", lw=1)
    ax.errorbar(es["rel_week"], es["coef"], yerr=[es["coef"] - es["lo"], es["hi"] - es["coef"]],
                fmt="o", capsize=2)
    ax.set_xlabel("Weeks relative to the event (0 = event week)")
    ax.set_ylabel("Log effect on units (treated vs. control)")
    ax.set_title(f"Event study (p-value of the mean pre-period effect = {p_pre:.2f})")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Prepare and review treated vs. control

# COMMAND ----------

df, info = prepare(units_pd, price_pd, EVENT_WEEK)
names = items_pd.set_index("item_key")["menu_item"]
info_view = info.join(names).sort_values("price_ratio", ascending=False)
display(info_view.reset_index())   # price_ratio = price after / before; treated = rises >= 3%

n_items = df["item_key"].nunique()
n_treated = int(df.drop_duplicates("item_key")["treated"].sum())
n_control = n_items - n_treated
print("Items in the sample:", n_items, "| treated:", n_treated, "| control:", n_control)
if n_control < MIN_CONTROLS or n_treated < MIN_CONTROLS:
    print(f"WARNING: with fewer than {MIN_CONTROLS} treated or control items the design does not identify "
          "the effect well; check the table above before interpreting the elasticity.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Main elasticity (all dayparts together, without the week of the increase)

# COMMAND ----------

main = df[(df["rel_week"] != 0)]
main_all = main.groupby(["item_key", "week_start", "week_idx", "rel_week", "treated", "ln_price"],
                        as_index=False)["units"].sum()
m_main = fit_ppml(main_all)
b, se = m_main.params["ln_price"], m_main.bse["ln_price"]
print(f"Price elasticity: {b:.2f}  (95% CI {b - 1.96*se:.2f} to {b + 1.96*se:.2f}, errors clustered by item)")

obs, perm_betas, p_perm = perm_test(main_all)
print(f"Permutation test (items): observed beta = {obs:.2f}, p-value = {p_perm:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Event study and pre-trends test

# COMMAND ----------

es_all = df.groupby(["item_key", "week_start", "week_idx", "rel_week", "treated"],
                    as_index=False)["units"].sum()
es, p_pre = event_study(es_all)
print(f"Pre-trends test (H0: mean of pre-period effects = 0): p = {p_pre:.3f}")
plot_event_study(es, p_pre)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Heterogeneity by segment (daypart or channel)

# COMMAND ----------

if SEGMENT != "all":
    seg_tab, p_equal = by_segment(main)
    display(seg_tab)
    print(f"Test of equal elasticities across segments: p = {p_equal:.3f}")
