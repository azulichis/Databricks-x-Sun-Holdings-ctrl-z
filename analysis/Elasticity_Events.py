# Databricks notebook source
# MAGIC %md
# MAGIC # Elasticidad de precio - evento de precio configurable (aumento de lista o fin de una promo)
# MAGIC
# MAGIC **Diseño.** Los eventos de precio de este negocio llegan a casi todas las tiendas en la misma semana, así que no hay tiendas de control.
# MAGIC La variación viene de los **ítems**: algunos cambiaron de precio (tratados) y otros no (control), dentro de las mismas semanas.
# MAGIC El precio relevante es el **precio efectivo** (bruto menos descuento, por unidad), para que el fin de una promo cuente como un aumento.
# MAGIC
# MAGIC **Modelo.** Regresión de Poisson (PPML): `units ~ ln(precio) + efecto fijo de ítem + efecto fijo de semana`.
# MAGIC El coeficiente de `ln(precio)` se lee directo como **elasticidad**.
# MAGIC
# MAGIC **Reglas.** Solo unidades con precio positivo (`is_sale_line`); con precio efectivo se excluyen también las líneas gratis;
# MAGIC no mezcles regímenes del POS dentro de una ventana; se excluye la semana del evento. Con ~10 ítems tratados hay pocos "clusters", por eso además de errores agrupados
# MAGIC se hace una **prueba de permutación** y un **event study** con prueba de tendencias previas.

# COMMAND ----------

%pip install statsmodels 
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# --- Configuración ---------------------------------------------------------
# Evento 1 (recomendado): fin de la promo de $2.00, la cadena completa el sábado 15-mar-2025
PANEL_START = "2025-01-27"      # lunes; primer día completo con datos
PANEL_END = "2025-04-20"        # domingo; justo antes del aumento de lista del 21-abr-2025
EVENT_WEEK = "2025-03-17"       # semana del evento (lunes)
# Evento 2: aumento de lista de abril de 2025 -> PANEL_START="2025-03-17", PANEL_END="2025-07-13", EVENT_WEEK="2025-04-21"
# Evento 3 (solo descriptivo): aumento de julio de 2026 -> "2026-02-02", "2026-09-27", "2026-07-06", TXN_TYPES=("Regular Sale",)
TOP_N_ITEMS = 40                # ítems con más unidades en la ventana
THRESHOLD = 1.03                # un ítem "subió" si su mediana de precio sube >= 3%
GREY_ZONE_MIN = 1.005           # entre 0.5% y 3%: ambiguo, se excluye
SEGMENT = "daypart"             # "daypart" | "channel_group" | "all"
MIN_PRE_UNITS = 200             # unidades mínimas por ítem en las 4 semanas previas
N_PERM = 500                    # permutaciones para la prueba de aleatorización
MIN_CONTROLS = 10               # menos ítems de control que esto => el diseño no es confiable
# Tipos de transacción que cuentan como venta. Régimen nuevo (2026): solo "Regular Sale".
# Para 2025 (régimen viejo) usa ("Regular Sale", "Discount"): los ítems con descuento también se vendieron.
TXN_TYPES = ("Regular Sale", "Discount")
# "effective": precio efectivo = (bruto - descuento) / unidades (recomendado: captura promos que empiezan o terminan)
# "list": mediana de menu_price (precio de lista)
PRICE_BASIS = "effective"
# Ítems que no son productos con precio de menú comparable (donaciones, extras/modificadores)
EXCLUDE_ITEM_REGEX = "(?i)donation|^extra |substitut"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Panel semanal por ítem (Spark -> pandas)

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
# Con precio efectivo se excluyen las líneas gratis (ítem gratis = programa distinto, no respuesta al precio)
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
# La columna se llama list_price por compatibilidad, pero contiene el precio según PRICE_BASIS
price_pd = spark.sql(f"""
    SELECT item_key, week_start, {price_expr} AS list_price
    FROM el_base WHERE item_key IN ({ids}) GROUP BY 1, 2
""").toPandas()

print(units_pd.shape, price_pd.shape, items_pd.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Funciones (preparación y estimación)

# COMMAND ----------

def prepare(units_pd, price_pd, event_week, thr=THRESHOLD, grey_min=GREY_ZONE_MIN,
            min_pre_units=MIN_PRE_UNITS):
    """Completa la malla ítem x semana x segmento con ceros y marca ítems tratados."""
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

    # Precio previo (rel -5..-2) vs posterior (rel +1..+4), por ítem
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
    """Poisson con efectos fijos de ítem y semana. beta(ln_price) = elasticidad."""
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["item_key"])[0]}) if cluster else {}
    return smf.glm("units ~ ln_price + C(item_key) + C(week_idx)", data=df,
                   family=sm.families.Poisson()).fit(**kw)


def perm_test(df, n_perm=N_PERM, seed=1):
    """Prueba de aleatorización: reasigna al azar las trayectorias de precio entre ítems."""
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
    """Efecto por semana relativa para ítems tratados vs control (Poisson, ref = semana -1).

    Las variables "tratado x semana relativa" se construyen a mano (sin la semana de referencia)
    para que el diseño no quede colineal con los efectos fijos de ítem y de semana.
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
    # Prueba de tendencias previas con UNA sola restricción: promedio de los efectos previos = 0.
    # (Una prueba conjunta con ~20 restricciones y solo ~30 ítems como clusters no es confiable.)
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
    """Elasticidad por segmento (franja horaria o canal) + prueba conjunta de igualdad."""
    out = []
    for s, g in df.groupby("seg"):
        g = g[g["item_key"].isin(g.groupby("item_key")["units"].sum().loc[lambda x: x > 0].index)]
        if g["treated"].sum() == 0 or g["item_key"].nunique() < 8:
            continue
        m = fit_ppml(g)
        b, se = m.params["ln_price"], m.bse["ln_price"]
        out.append((s, b, se, b - 1.96 * se, b + 1.96 * se, g["units"].sum()))
    seg_tab = pd.DataFrame(out, columns=["seg", "elasticity", "se", "lo", "hi", "units"])

    # Modelo agrupado con pendiente propia por segmento y errores agrupados por ítem
    d = df.copy()
    d["item_seg"] = d["item_key"].astype(str) + "_" + d["seg"]
    d["week_seg"] = d["week_idx"].astype(str) + "_" + d["seg"]
    segs = sorted(d["seg"].unique())
    for k, s in enumerate(segs):
        d[f"lnp_{k}"] = d["ln_price"] * (d["seg"] == s)
    f = "units ~ " + " + ".join(f"lnp_{k}" for k in range(len(segs))) + " + C(item_seg) + C(week_seg)"
    # Los efectos fijos item_seg y week_seg comparten una constante por segmento (rango deficiente a
    # propósito); las pendientes por segmento sí están identificadas, por eso se silencia el aviso.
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
    ax.set_xlabel("Semanas relativas al evento (0 = semana del evento)")
    ax.set_ylabel("Efecto log en unidades (tratados vs control)")
    ax.set_title(f"Event study (p-valor del promedio de efectos previos = {p_pre:.2f})")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Preparar y revisar tratados vs control

# COMMAND ----------

df, info = prepare(units_pd, price_pd, EVENT_WEEK)
names = items_pd.set_index("item_key")["menu_item"]
info_view = info.join(names).sort_values("price_ratio", ascending=False)
display(info_view.reset_index())   # price_ratio = precio posterior / previo; treated = sube >= 3%

n_items = df["item_key"].nunique()
n_treated = int(df.drop_duplicates("item_key")["treated"].sum())
n_control = n_items - n_treated
print("Ítems en la muestra:", n_items, "| tratados:", n_treated, "| control:", n_control)
if n_control < MIN_CONTROLS or n_treated < MIN_CONTROLS:
    print(f"ADVERTENCIA: con menos de {MIN_CONTROLS} ítems tratados o de control el diseño no identifica "
          "bien el efecto; revisa la tabla de arriba antes de interpretar la elasticidad.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Elasticidad principal (todas las franjas juntas, sin la semana del aumento)

# COMMAND ----------

main = df[(df["rel_week"] != 0)]
main_all = main.groupby(["item_key", "week_start", "week_idx", "rel_week", "treated", "ln_price"],
                        as_index=False)["units"].sum()
m_main = fit_ppml(main_all)
b, se = m_main.params["ln_price"], m_main.bse["ln_price"]
print(f"Elasticidad de precio: {b:.2f}  (IC95% {b - 1.96*se:.2f} a {b + 1.96*se:.2f}, errores agrupados por ítem)")

obs, perm_betas, p_perm = perm_test(main_all)
print(f"Prueba de permutación (ítems): beta observado = {obs:.2f}, p-valor = {p_perm:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Event study y prueba de tendencias previas

# COMMAND ----------

es_all = df.groupby(["item_key", "week_start", "week_idx", "rel_week", "treated"],
                    as_index=False)["units"].sum()
es, p_pre = event_study(es_all)
print(f"Prueba de tendencias previas (H0: promedio de efectos previos = 0): p = {p_pre:.3f}")
plot_event_study(es, p_pre)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Heterogeneidad por segmento (franja horaria o canal)

# COMMAND ----------

if SEGMENT != "all":
    seg_tab, p_equal = by_segment(main)
    display(seg_tab)
    print(f"Prueba de igualdad de elasticidades entre segmentos: p = {p_equal:.3f}")
