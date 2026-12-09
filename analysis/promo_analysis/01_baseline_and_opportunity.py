# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 1. Modelo base de demanda y mapa de oportunidades
# MAGIC
# MAGIC **Qué hace:** predice cuántos tickets y cuánta venta neta tendría cada tienda en cada franja horaria **sin** una promoción nueva,
# MAGIC y con eso identifica dónde una promoción tiene espacio para sumar tráfico (franjas tranquilas con volumen suficiente).
# MAGIC
# MAGIC **Para qué sirve:** (1) elegir franjas y tiendas del piloto, (2) saber cuántos dólares hay en juego, (3) reducir el ruido al leer el piloto.
# MAGIC
# MAGIC **Qué NO hace:** no estima si una promoción funciona. Con estos datos eso no se puede identificar; lo mide el piloto.
# MAGIC
# MAGIC Requiere `model_lib.py` en la misma carpeta. Lee `tacobueno.discounting_dim.fact_check` y `dim_date`.

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import model_lib as L

TRAIN_START, DATA_END = "2025-05-01", "2026-09-27"   # desde que la tasa de promociones se estabiliza (abr 2025)
HOLDOUT_WEEKS = 8                                     # semanas finales que el modelo no ve, para medir su error
WRITE_TABLE = False                                   # True: guarda el mapa en tacobueno.discounting_gold.promo_opportunity_slots

# COMMAND ----------

raw = spark.sql(L.panel_sql(TRAIN_START, DATA_END)).toPandas()
panel = L.complete_panel(raw)       # agrega ceros en franjas que la tienda normalmente abre
print(f"{len(raw):,} filas -> {len(panel):,} con ceros | {panel.store_id.nunique()} tiendas | "
      f"{panel.txn_date.min().date()} a {panel.txn_date.max().date()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Qué tan bueno es el modelo
# MAGIC Se entrena sin las últimas semanas y se compara contra un benchmark simple (el promedio de las últimas 4 semanas del mismo día, tienda y franja).
# MAGIC **WAPE** = error absoluto total / venta total (menor es mejor). El nivel semanal por tienda y franja es el que importa para leer un piloto.

# COMMAND ----------

ev_checks = L.evaluate_baseline(panel, HOLDOUT_WEEKS, "checks")
ev_sales = L.evaluate_baseline(panel, HOLDOUT_WEEKS, "net_sales")
summary = pd.DataFrame([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k.startswith("wape") or k == "target"}
                        for e in (ev_checks, ev_sales)])
summary["gain_weekly_vs_naive"] = (1 - summary["wape_weekly_model"] / summary["wape_weekly_naive"]).round(3)
display(summary)

# COMMAND ----------

wk = ev_checks["weekly"].groupby("week_idx")[["y", "pred", "naive"]].sum()
wk.index = (L.ORIGIN + pd.to_timedelta(wk.index * 7, unit="D"))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(wk.index, wk["y"], marker="o", label="Real"); ax.plot(wk.index, wk["pred"], marker="s", label="Modelo"); ax.plot(wk.index, wk["naive"], ls="--", label="Benchmark")
ax.set_title("Tickets semanales de la cadena en las semanas que el modelo no vio"); ax.legend(); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Mapa de oportunidades (tienda x franja)
# MAGIC `idle_index` = 1 - (tickets por día de la franja / franja más ocupada de la misma tienda). 0 = el pico de la tienda; cerca de 1 = muy tranquila.
# MAGIC **Hipótesis (la prueba el piloto):** mientras más tranquila la franja, más espacio tiene una promoción para sumar tráfico.
# MAGIC Una buena franja objetivo es tranquila pero con volumen: si hay muy pocos tickets, el piloto no detecta nada.

# COMMAND ----------

opp = L.opportunity_table(panel, weeks=8)
by_dp = (opp.groupby("daypart").agg(stores=("store_id", "nunique"), weekly_checks_per_store=("weekly_checks", "median"),
                                   avg_ticket=("avg_ticket", "median"), idle_index=("idle_index", "median"),
                                   discount_rate=("discount_rate", "median")).round(3))
display(by_dp.reset_index())

# COMMAND ----------

display(opp.sort_values(["daypart", "weekly_checks"], ascending=[True, False]).round(3))

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(opp).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_opportunity_slots")

# COMMAND ----------

# MAGIC %md
# MAGIC **Cómo elegir la franja objetivo para el notebook 2:** busca una franja con `idle_index` alto (mediana arriba de ~0.5) y
# MAGIC `weekly_checks_per_store` de al menos ~30. Con los números típicos de comida rápida, suele ser la tarde (14 a 17 h) o la noche tardía.

# COMMAND ----------

