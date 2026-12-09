# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 2. Escenarios de oferta y diseño del piloto
# MAGIC
# MAGIC **Qué hace:**
# MAGIC 1. Calcula cuánto tienen que subir los tickets para que cada oferta se pague sola (punto de equilibrio).
# MAGIC 2. Estima los dólares en juego por tienda si la oferta no suma tráfico.
# MAGIC 3. Reparte las tiendas al azar en control / oferta A / oferta B, balanceadas.
# MAGIC 4. Calcula cuántas tiendas y semanas hacen falta, usando el modelo base para reducir el ruido.
# MAGIC
# MAGIC **Supuestos que hay que reemplazar con datos del cliente** (están marcados con `ASSUMPTION`): margen de contribución, precio y costo del ítem
# MAGIC gratis, compra mínima, tasa de canje.

# COMMAND ----------

import numpy as np, pandas as pd
import sys, os
# model_lib.py debe estar como ARCHIVO (no como notebook) en esta misma carpeta. Esto agrega la carpeta del notebook al path.
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import model_lib as L

# --- diseño
TARGET_DAYPART = "3_afternoon"       # elegida en el notebook 1: tranquila pero con volumen
TRAIN_START, DATA_END = "2025-05-01", "2026-09-27"
MIN_WEEKLY_CHECKS = 30               # una tienda con menos tickets en la franja no entra al piloto
ARMS = ("control", "A", "B")
SEED = 2026
WRITE_TABLE = True                  # True: guarda la asignación en tacobueno.discounting_gold.promo_pilot_assignment

# --- oferta A: descuento porcentual en la franja
A_DISCOUNT = 0.10
# Referencia observada (tarde, sep-2026): 3% de los tickets traen cupón con código y 11.5% traen cualquier descuento.
# Un canje de 35% o 50% estaría muy por encima de todo lo que se ve hoy, por eso el caso central es 10%.
A_TAU = (0.05, 0.10, 0.20)           # ASSUMPTION: porcentaje de tickets de la franja que canjean la oferta
# --- oferta B: ítem gratis con compra mínima
B_MIN_PURCHASE = 8.0                 # ASSUMPTION: compra mínima en dólares (ticket neto)
B_ITEM_PRICE = 2.0                   # ASSUMPTION: precio de lista del ítem gratis (ej. una bebida o un complemento)
B_TAU = (0.05, 0.10, 0.20)           # ASSUMPTION: canje entre los tickets elegibles
KAPPA = 0.30                         # ASSUMPTION: parte de los que canjean que lo habrían comprado de todos modos
MARGINS = (0.55, 0.65, 0.75)         # ASSUMPTION: margen de contribución sobre precio de lista (sin datos de costo)

# COMMAND ----------

raw = spark.sql(L.panel_sql(TRAIN_START, DATA_END)).toPandas()
panel = L.complete_panel(raw)
opp = L.opportunity_table(panel, weeks=8)
elig = spark.sql(L.eligibility_sql(TARGET_DAYPART, B_MIN_PURCHASE, "2026-07-06", DATA_END)).toPandas().astype(float)
slot = opp[opp["daypart"] == TARGET_DAYPART].merge(elig, on="store_id", how="left")
slot["eligible_share"] = slot["eligible_share"].fillna(slot["eligible_share"].median())
slot = slot[slot["weekly_checks"] >= MIN_WEEKLY_CHECKS].reset_index(drop=True)
print(f"{len(slot)} tiendas con >= {MIN_WEEKLY_CHECKS} tickets semanales en {TARGET_DAYPART}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Punto de equilibrio (cadena)
# MAGIC `u*` = aumento relativo de tickets que la oferta necesita para no perder contribución. Menor `u*` = oferta más fácil de justificar.
# MAGIC - **A:** `u* = d·τ / (m − d·τ)`  (d = descuento, τ = tickets que canjean, m = margen).
# MAGIC - **B:** `u* = c / (m·T − c)`, con `c = τ·e·k`: e = tickets elegibles, k = costo esperado por canje (costo variable del ítem, o su precio si lo habrían comprado igual).

# COMMAND ----------

T = float(slot["avg_ticket"].median()); e_med = float(slot["eligible_share"].median())
rows = []
for d in (0.05, 0.10, 0.15, 0.20):
    for tau in A_TAU:
        for m in MARGINS:
            rows.append({"offer": f"A {int(d*100)}% off", "redeem_rate": tau, "margin": m, "breakeven_uplift": float(L.breakeven_discount(m, d, tau))})
for tau in B_TAU:
    for m in MARGINS:
        rows.append({"offer": "B free item", "redeem_rate": tau, "margin": m,
                     "breakeven_uplift": float(L.breakeven_free_item(m, T, B_ITEM_PRICE, tau, e_med, KAPPA))})
be = pd.DataFrame(rows)
print(f"Ticket neto mediano de la franja: ${T:.2f} | tickets elegibles para B (compra mínima ${B_MIN_PURCHASE:.0f}): {e_med:.0%}")
display(be.pivot_table(index=["offer", "redeem_rate"], columns="margin", values="breakeven_uplift").round(3).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Dólares en juego por tienda
# MAGIC `cost_if_no_lift_*` = lo que cuesta la oferta cada semana si **no** suma tickets (el riesgo). `profit_at_*` = contribución semanal si los tickets suben u.

# COMMAND ----------

m0, tauA, tauB = 0.65, A_TAU[1], B_TAU[1]
slot["be_A"] = L.breakeven_discount(m0, A_DISCOUNT, tauA)
slot["be_B"] = L.breakeven_free_item(m0, slot["avg_ticket"], B_ITEM_PRICE, tauB, slot["eligible_share"], KAPPA)
for u in (0.0, 0.03, 0.06, 0.10):
    slot[f"profit_A_u{int(u*100)}"] = L.profit_per_week_discount(slot["weekly_checks"], slot["avg_ticket"], m0, A_DISCOUNT, tauA, u)
    slot[f"profit_B_u{int(u*100)}"] = L.profit_per_week_free_item(slot["weekly_checks"], slot["avg_ticket"], m0, B_ITEM_PRICE, tauB, slot["eligible_share"], u, KAPPA)
exposure = pd.DataFrame({"offer": ["A", "B"],
    "weekly_cost_if_no_lift_per_store": [-slot["profit_A_u0"].median(), -slot["profit_B_u0"].median()],
    "weekly_cost_if_no_lift_all_stores": [-slot["profit_A_u0"].sum(), -slot["profit_B_u0"].sum()],
    "median_breakeven_uplift": [slot["be_A"].median(), slot["be_B"].median()]}).round(3)
print(f"Con margen {m0:.0%} y canje A {tauA:.0%} / B {tauB:.0%}")
display(exposure)
display(slot[["store_id", "weekly_checks", "avg_ticket", "idle_index", "eligible_share", "be_A", "be_B", "profit_A_u0", "profit_A_u6", "profit_B_u0", "profit_B_u6"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Asignación aleatoria de tiendas
# MAGIC La unidad es la **tienda**: la oferta corre solo en la franja objetivo y el resultado principal se mide en esa franja; las demás franjas de la misma tienda
# MAGIC vigilan canibalización. Se estratifica por volumen e ineficiencia (`idle_index`) y se repite el sorteo hasta lograr buen balance (re-aleatorización).
# MAGIC Guarda la semilla: la asignación es reproducible. Si tus compañeros entregan arquetipos de tienda (PCA o clustering), agrégalos como `strata`.

# COMMAND ----------

st = slot.copy()
st["vol_t"] = pd.qcut(st["weekly_checks"], 3, labels=False, duplicates="drop")
st["idle_t"] = pd.qcut(st["idle_index"], 3, labels=False, duplicates="drop")
BAL_COLS = ["weekly_checks", "avg_ticket", "idle_index", "weekly_net_sales"]
assigned, used_seed, worst = L.best_assignment(st, ["vol_t", "idle_t"], BAL_COLS, ARMS, n_tries=300, seed=SEED)
print(f"Semilla usada: {used_seed} | peor |SMD| entre brazos: {worst:.3f} (menor a 0.1 es muy bien balanceado)")
display(assigned["arm"].value_counts().rename_axis("arm").reset_index(name="stores"))
display(L.balance_table(assigned, BAL_COLS).round(3))

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(assigned).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_pilot_assignment")
display(assigned[["store_id", "arm", "vol_t", "idle_t", "weekly_checks", "avg_ticket", "idle_index"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Tamaño del piloto (potencia)
# MAGIC Se simulan pilotos en un periodo pasado (14 semanas que el modelo no vio): se sortean tiendas, se les inyecta un aumento conocido de tickets y se prueba
# MAGIC si se detecta. **Efecto mínimo detectable (MDE)** = el menor aumento que se detecta el 80% de las veces.
# MAGIC `raw` compara contra las 4 semanas previas de cada tienda; `adjusted` compara contra el pronóstico del modelo (menos ruido, menos tiendas).
# MAGIC Se usa alfa de 0.025 porque cada oferta se compara contra el control (dos comparaciones).

# COMMAND ----------

ev = L.evaluate_baseline(panel, holdout_weeks=14, target="checks")
# Malla fina de efectos (2% a 10%): con una malla gruesa el MDE solo puede ser 3%, 5%, 8%... y se pierde la zona donde cae el equilibrio.
# 37 = tiendas por brazo con 3 brazos (113/3). 56 = tiendas por brazo si solo se prueba UNA oferta contra control (113/2).
pt = L.power_table(ev["weekly"], TARGET_DAYPART, windows=(4, 6, 8), n_grid=(25, 37, 56),
                   effects=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10), n_sim=400, alpha=0.025)
mde = L.mde_from_power(pt)
display(mde.pivot_table(index=["weeks", "stores_per_arm"], columns="metric", values="mde").reset_index())

# COMMAND ----------

n_arm = int(assigned["arm"].value_counts().min())
print(f"Con {n_arm} tiendas por brazo:")
chosen = mde[mde["stores_per_arm"] == min(mde["stores_per_arm"].unique(), key=lambda x: abs(x - n_arm))]
display(chosen)
print(f"Aumento de tickets que cada oferta necesita (equilibrio, margen {m0:.0%}): A {slot['be_A'].median():.1%} | B {slot['be_B'].median():.1%}")
print("Regla: si el MDE del piloto es MAYOR que el equilibrio, el piloto no puede distinguir una oferta que se paga de una que no; "
      "se alarga (más semanas) o se mide con más tiendas.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Variantes del análisis para ver aumentos más chicos
# MAGIC Se comparan tres formas de analizar el MISMO piloto simulado (misma malla de efectos y misma alfa):
# MAGIC - **raw:** compara el cambio de cada tienda contra su periodo previo (lo que usamos arriba).
# MAGIC - **ancova:** igual, pero ajusta con una regresión por la tendencia reciente de cada tienda.
# MAGIC - **paired:** empareja tiendas con tendencia parecida y reparte los grupos al azar dentro de cada par.
# MAGIC Si `ancova` o `paired` bajan el MDE, conviene usarlas en el piloto real. `NaN` = ningún efecto de la malla llegó a 80% de potencia.

# COMMAND ----------

pt2 = L.power_table_methods(panel, TARGET_DAYPART, windows=(4, 6, 8), n_grid=(25, 37, 56),
                            effects=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08), n_sim=300, alpha=0.025)
mde2 = L.mde_from_power(pt2)
display(mde2.pivot_table(index=["weeks", "stores_per_arm"], columns="metric", values="mde").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Diseñador de ofertas
# MAGIC Compara ofertas candidatas con las mismas reglas. Todo lo marcado `ASSUMPTION` se reemplaza con datos del cliente.
# MAGIC - `breakeven_uplift`: aumento de tickets para no perder dinero.
# MAGIC - `share_of_redeemers_that_must_be_new`: de cada 100 clientes que usan la oferta, cuántos tienen que ser clientes que NO habrían venido. Más bajo = más fácil de lograr.
# MAGIC - `pilot_cost_if_no_lift`: lo máximo que cuesta el piloto si la oferta no suma tickets.
# MAGIC - `blind_zone_pp`: aumentos que ya se pagan pero que el piloto no alcanza a ver (puntos porcentuales). Más chico = piloto más concluyente.
# MAGIC Una buena oferta para probar: pocos clientes nuevos necesarios (menos de ~25%), costo máximo aceptable para el cliente y zona ciega chica.

# COMMAND ----------

MDE_REF = 0.04      # MDE (raw, 6 semanas, ~37 tiendas por brazo) de la sección 4; cámbialo si tu tabla dice otra cosa
MIN_PURCHASES = (8.0, 12.0)
e_by_min = {mp: float(spark.sql(L.eligibility_sql(TARGET_DAYPART, mp, "2026-07-06", DATA_END)).toPandas().astype(float)["eligible_share"].median())
            for mp in MIN_PURCHASES}
print("Tickets elegibles por compra mínima:", {k: round(v, 2) for k, v in e_by_min.items()})
OFFERS = [
    {"name": "A1  10% de descuento (canje 10%)",             "kind": "pct",  "d": 0.10, "tau": 0.10},
    {"name": "A2  20% de descuento (canje 10%)",             "kind": "pct",  "d": 0.20, "tau": 0.10},
    {"name": "A3  20% de descuento (canje 20%)",             "kind": "pct",  "d": 0.20, "tau": 0.20},
    {"name": f"B1  taco gratis, compra mín. ${MIN_PURCHASES[0]:.0f}", "kind": "free", "item_price": 2.0, "tau": 0.10, "e": e_by_min[MIN_PURCHASES[0]]},  # ASSUMPTION precio
    {"name": f"B2  taco gratis, compra mín. ${MIN_PURCHASES[1]:.0f}", "kind": "free", "item_price": 2.0, "tau": 0.10, "e": e_by_min[MIN_PURCHASES[1]]},
    {"name": "C1  2x1 en tacos (40% de tickets con 2+ tacos)", "kind": "free", "item_price": 2.5, "tau": 0.10, "e": 0.40},                           # ASSUMPTION
]
cmp_ = pd.DataFrame([L.evaluate_offer(o, T, float(slot["weekly_checks"].median()), m0, mde=MDE_REF, stores=n_arm, weeks=6) for o in OFFERS])
display(cmp_.round(3))