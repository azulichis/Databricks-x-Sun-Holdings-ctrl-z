# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Lectura del piloto
# MAGIC
# MAGIC **Qué hace:** cuando termine el piloto, compara cada oferta contra el control con inferencia por aleatorización, mide la contribución incremental,
# MAGIC vigila la canibalización de otras franjas, aplica la regla **escalar / detener / no concluyente** y sugiere qué tiendas responden más
# MAGIC (focalización por sensibilidad, Ascarza 2018).
# MAGIC
# MAGIC **Modo DEMO (`DEMO = True`):** fabrica un piloto de ejemplo para ver cómo se ve el resultado. **Esos números no son reales y no deben reportarse.**
# MAGIC Con datos reales: `DEMO = False`, fechas del piloto y la tabla de asignación del notebook 2.

# COMMAND ----------

import numpy as np, pandas as pd
import sys, os
# model_lib.py debe estar como ARCHIVO (no como notebook) en esta misma carpeta. Esto agrega la carpeta del notebook al path.
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import model_lib as L

DEMO = True                              # True = ensayo con datos FABRICADOS; False = piloto real
DEMO_SCENARIO = "gana"                   # "gana" | "no_concluyente" | "pierde"  (solo cambia el ensayo)
TARGET_DAYPART = "3_afternoon"
PRE = ("2026-09-07", "2026-10-04")      # 4 semanas antes del piloto
POST = ("2026-10-05", "2026-11-29")     # semanas del piloto
ASSIGNMENT_TABLE = "tacobueno.discounting_gold.promo_pilot_assignment"
MARGINS = (0.55, 0.65, 0.75)            # ASSUMPTION: sin datos de costo, la decisión se muestra con tres márgenes
HURDLE = 0.0                            # contribución incremental mínima para escalar (dólares por tienda por semana)
STRATA = "vol_t"

# Mundos del ensayo: la oferta hace lo que dice el diccionario (lift u = aumento relativo de tickets). TODO ES INVENTADO.
_A10 = {"kind": "pct", "d": 0.10, "tau": 0.10}
_B = {"kind": "free", "item_price": 2.0, "tau": 0.10, "e": 0.73, "kappa": 0.3}
DEMO_SCENARIOS = {
    "gana":           ({"A": {**_A10, "u": 0.07}, "B": {**_B, "u": 0.05}}, 0.15),                               # las dos suman tráfico
    "no_concluyente": ({"A": {**_A10, "u": 0.02}, "B": {**_B, "u": 0.02}}, 0.15),                               # se pagan, pero poco
    "pierde":         ({"A": {"kind": "pct", "d": 0.20, "tau": 0.20, "u": 0.01}, "B": {**_B, "u": 0.0}}, 0.30), # descuento fuerte, sin tráfico
}

# COMMAND ----------

if DEMO:
    try:                                  # si ya guardaste la asignación del notebook 2, el ensayo usa tus tiendas reales
        base = spark.table(ASSIGNMENT_TABLE).toPandas()
    except Exception:
        rng = np.random.default_rng(8)
        base = pd.DataFrame({"store_id": range(113), "weekly_checks": rng.uniform(130, 600, 113), "avg_ticket": rng.normal(14.2, 1.1, 113),
                             "idle_index": rng.uniform(0.2, 0.6, 113)})
        base["vol_t"] = pd.qcut(base["weekly_checks"], 3, labels=False)
        base = L.stratified_assignment(base, ["vol_t"], seed=8)
    offers, cannibal = DEMO_SCENARIOS[DEMO_SCENARIO]
    pilot = L.simulate_pilot_offers(base, offers, cannibal=cannibal)
    print(f"*** ENSAYO ('{DEMO_SCENARIO}'): datos FABRICADOS, NO son resultados reales ***")
else:
    assigned = spark.table(ASSIGNMENT_TABLE).toPandas()
    sales = spark.sql(L.pilot_store_sql(TARGET_DAYPART, PRE, POST)).toPandas().astype(float)
    pilot = assigned.merge(sales, on="store_id", how="inner")
    print(f"{len(pilot)} tiendas con datos | {pilot['arm'].value_counts().to_dict()}")

out = L.store_outcomes(pilot, MARGINS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resultados por oferta
# MAGIC Cada fila es la diferencia entre la oferta y el control (intervalo de confianza 95% por bootstrap y p por re-aleatorización dentro de estratos).
# MAGIC - `ln_checks` y `ln_net`: cambio relativo (0.05 ≈ +5%) en tickets y en venta neta de la franja.
# MAGIC - `dcontrib_m*`: cambio en contribución semanal por tienda (dólares), con cada margen. **Es la métrica de decisión.**
# MAGIC - `ln_net_other`: venta de las demás franjas de la misma tienda; un valor negativo sugiere canibalización.

# COMMAND ----------

metrics = ["ln_checks", "ln_net"] + [f"dcontrib_m{int(m*100)}" for m in MARGINS] + ["ln_net_other"]
rows = []
for arm in sorted(set(out["arm"]) - {"control"}):
    for y in metrics:
        e = L.did_effect(out, y, treat=arm, strata_col=STRATA if STRATA in out else None, n_perm=3000, n_boot=2000)
        rows.append({"offer": arm, "metric": y, **{k: round(v, 4) for k, v in e.items() if k in ("estimate", "ci_low", "ci_high", "p_value")},
                     "decision": L.decision(e, HURDLE) if y.startswith("dcontrib") else ""})
res = pd.DataFrame(rows)
display(res)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Regla de decisión
# MAGIC - **SCALE:** todo el intervalo de la contribución incremental está por encima de 0 con el margen supuesto.
# MAGIC - **STOP:** todo el intervalo está por debajo de 0.
# MAGIC - **INCONCLUSIVE:** el intervalo cruza 0. Se alarga el piloto o se rediseña la oferta.
# MAGIC
# MAGIC Si la decisión cambia entre márgenes, la oferta depende del costo: hay que pedírselo al cliente antes de escalar.

# COMMAND ----------

summary = res[res["metric"].str.startswith("dcontrib")].pivot(index="offer", columns="metric", values="decision")
display(summary.reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## ¿Qué tiendas responden más? (exploratorio)
# MAGIC Se predice el efecto de cada tienda con variables de la tienda (volumen, ticket, ineficiencia) usando validación cruzada: el efecto de la mitad
# MAGIC "más sensible" contra la otra mitad se mide solo en tiendas que el modelo no vio. Con ~40 tiendas por brazo la potencia es baja:
# MAGIC si `p_value` es alto, **no** hay evidencia de que unas tiendas respondan más que otras, y se escala parejo o se repite el piloto.

# COMMAND ----------

X_COLS = [c for c in ("idle_index", "weekly_checks", "avg_ticket") if c in out]
het = []
for arm in sorted(set(out["arm"]) - {"control"}):
    h = L.uplift_targeting(out, X_COLS, "ln_checks", treat=arm, n_perm=300)
    het.append({"offer": arm, **{k: round(v, 4) for k, v in h.items() if k != "predicted_uplift"}})
display(pd.DataFrame(het))
