# Databricks-x-Sun-Holdings-ctrl-z

A data pipeline with a **medallion** architecture (bronze → silver → gold) that ingests Taco Bueno's daily transactions from POS CSV files, normalizes them to the current POS format, and publishes them into a **star schema** plus analytical views for discounts and promotions.

- **Pipeline**: `Taco Bueno Descuentos - Medallion`
- **Catalog**: `tacobueno`
- **Output schemas**: `discounting_bronze` (ingestion), `discounting_silver` (cleaning), `discounting_dim` (star schema), `discounting_gold` (analytics)
- **Compute**: serverless + Photon, `current` channel

> **Technical documentation:** [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md) covers the architecture, data model, data quality, the promotion model and pilot design (methods, formulas, assumptions, results), limitations, and how to run everything.

## Bronze: `tb_transactions_raw`

**Table**: `tacobueno.discounting_bronze.tb_transactions_raw` (streaming table)

Raw ingestion of the daily transaction CSV files (`TB_Daily_TLD_MM-DD-YYYY-m.csv`) with Auto Loader (`cloudFiles`):

- **Schema evolution handled by column name**: the POS produced 3 file versions (19 columns up to 2025-06-28, 21 from 2025-06-29, 22 from about 2026-07-01). The 22-column schema is declared with the raw header names, with `enforceSchema: false` and a `rescuedDataColumn`, so the versions line up on their own: a column missing from a file is read as NULL and unexpected ones land in `_rescued_data`.
- Everything is kept as `STRING` (raw fidelity); the mapping to `snake_case` (`Store #` to `store_id`, and so on) happens in the projection because Delta does not accept the raw column names.
- Lineage metadata: `source_file` (`_metadata.file_path`) and `ingested_at`.
- The 24 empty files (header only) are ingested without error (0 rows).

## Silver: `tb_transactions_clean`

**Table**: `tacobueno.discounting_silver.tb_transactions_clean`

Types, cleans, and **harmonizes** transactions to the current POS structure (the migration happened between 2025-11 and 2026-01; the structure from 2026-02 onward is the one that remains):

- **Grain: one row per unit sold** (`quantity = 1`). Legacy lines with `quantity = 0` (combo components and modifiers, ~19% of legacy lines) are converted into 1-unit, no-charge rows and flagged `is_component_line`; lines with quantity 2–50 are exploded into one row per unit, with the line discount split evenly; more than 50 units are bulk orders (`is_bulk_line`, kept as a single row).
- **Totals restatement**: the legacy `Total` (excluding tax and discount) is re-expressed as `check_total = gross − discount + tax`. The original values remain traceable via `pos_regime` (`legacy` / `current`).
- **Channels**: current taxonomy of Drive Thru / Dine-In / Carry Out / Online / Mobile. Legacy codes (`To Go`, `Inside`, `3`) have no reliable mapping → `Legacy (unmapped)`.
- **Business flags** (computed here and reused in gold): `is_coupon_line`, `is_donation`, `is_void_line`, `is_component_line`, `is_addon_line`, `is_sale_line`, `is_bulk_line`, `has_valid_keys`, plus `hour_24`, `channel_group`, `pos_regime`, `promo_type`, and `promo_code`.
- **No record is dropped**: silver keeps every bronze row (no date window), so it reconciles with bronze row for row. `has_valid_keys` marks the rows that have date, store, and check number; the rows that cannot be used are excluded in gold, never here.
- **Data quality**: ALL of the project's expectations live here (19 in total: 3 key rules and 16 monitors, such as future dates, negative discounts, or voids with value). All of them are `@dp.expect`: violations are counted in the pipeline UI and the row is kept, because the anomalies are informative (e.g., coupon lines carry a negative price on purpose).
- Redundant raw columns are not carried over (`total`, `order_voided`, `item_voided`, `item_discount`).

## Gold: Star schema (`discounting_dim`)

Defined in `gold_star_schema.py`. It reads only the harmonized silver table; fact and dimension keys are built with the **same helpers**, so referential integrity holds by construction (nulls map to the `Unknown` member, e.g. `date_key = -1`).

Gold does not drop records either: every silver row is modeled. Rows that cannot be analyzed (missing date, store, or check number, or dated before `ANALYSIS_START_DATE` = 2025-01-01) carry `is_analysis_ready = FALSE` in `fact_transaction_line` and `fact_check`. The analytical views filter on that flag, and `discounting_gold.dq_gold_exclusions` counts the flagged rows by reason, so nothing disappears silently.

**Dimensions**:

| Table | Key | Contents |
| --- | --- | --- |
| `dim_date` | `date_key` (yyyymmdd) | Calendar from 2025-01-01 (or the earliest date in silver, if earlier) → +12 months: year, quarter, month (EN/ES), third of month, ISO weekday, `is_weekend`; `-1` = Unknown date |
| `dim_month` | `month_year` (YYYY-MM) | Monthly aggregate derived from `dim_date` |
| `dim_store` | `store_key` | POS stores (`-1` = Unknown) |
| `dim_channel` | `channel_key` | Order channel (`pop`) and its group, classified in silver |
| `dim_item` | `item_key` | Grain: `pos_code`; includes `is_coupon`, `is_donation`, `is_addon`, `promo_type`, `promo_code` |
| `dim_transaction_type` | hash | `Regular Sale` / `Discount` / `Void` with flags `is_discount`, `is_void` |

**Facts** (materialized views, deliberately narrow, with no expectations to avoid a full refresh of ~90M rows on every run):

- `fact_transaction_line`: grain is one row per unit sold; FKs to the 6 dimensions; keeps voided lines with a flag.
- `fact_check`: grain is one check (order); check-level measures: `net_sales` (pre-tax, after discounts, excluding donations and voids), `discount_total` (check discount + discount lines), `promo_program` (`FREE`, `P10`, `P20`, `P50`, `COUPON_LINE`, `PARTIAL_OR_OTHER`, `NONE`), `priced_units`, `donation_amount`, `pos_regime`.

## Gold: Analytical views (`discounting_gold`)

| Table | What it answers |
| --- | --- |
| `tb_monthly_sales_summary` | Monthly summary comparable across POS regimes: checks, `net_sales`, AOV, units/check, % of checks with a promo and with FREE, discount cost, and `pct_current_regime` (how much of the month already runs on the current POS) |
| `tb_promo_program_summary` | Where the discount money goes: checks, % of checks, net sales, average ticket, and cost per promotion program, split legacy/current |
| `tb_promo_catalog` | Catalog of promotions from the current POS's **discount lines** (`Coupon`, `OrderReduction`, `Bogo` with their code): first/last day, active days, uses, checks, stores, and amount. Check-level discounts (10/20/50%/FREE) have no identifier and do not appear here |
| `tb_item_discount_summary` | Item-level discounts from the **legacy** POS only (in the current one, the discount lives at check level or as a line): units, gross sales, discount dollars, and rate by menu item and report group |
| `tb_store_ranking` | Store ranking: checks, active days, net sales, AOV, discount cost, % of promo checks, and free checks per 1,000 (current regime only, since its level changed with the migration) |
| `dq_gold_exclusions` | Audit: how many rows are kept but flagged `is_analysis_ready = FALSE`, by reason (reasons overlap; do not add them up) |

> Note: `tb_item_discount_summary` and `tb_promo_catalog` are complementary: they cover the two POS eras (legacy item-level vs. current discount lines).
>
> All analytical views read only the rows with `is_analysis_ready = TRUE`.

## Analysis notebooks (`analysis/`)

Databricks notebooks in source format (`.py`). Import them into the workspace with *Import → File* or sync the repo with Git folders. They are outside `src/transformations`, so the pipeline does not pick them up.

| Notebook | What it does |
| --- | --- |
| `EDA.py` | Exploratory analysis: data quality, sales and discounts by item, store, day, hour, and month, coupon lines, check-level discounts by channel, and validation of the POS migration |
| `Despues_del_EDA.py` | Follow-up on `fact_check`: cost by promotion program, concentration of free (FREE) checks by store and hour, and the August 2025 promo spike |
| `promos_query.py` | Combos: what each combo includes (drinks, sides, sauces), net revenue per combo, and the price history of Combo 2 for a price-increase proposal |
| `Elasticidad_de_precios.py` | Month-over-month price elasticity per product and classification into elastic / inelastic products |
| `ElasticityApril2025.py` | Price elasticity of the April 2025 list-price increase (PPML with item and week fixed effects, permutation test, event study) |
| `ElasticityJuly.py` | Same model for the July 2026 list-price increase (current POS) |
| `Elasticity_Events.py` | Configurable version of the model for any price event (list increase or end of a promo), using effective or list price |

> Some cells in `EDA.py` and `Despues_del_EDA.py` were written against an earlier version of silver/gold and reference columns or values that changed (`item_discount`, `total_discount`, `sales_amount`, `item_discount_amount`, `net_sales_pre_tax`, `pos_regime = 'A_old' / 'B_new'`). They are marked with `NOTE` comments.

### Promotion model (`analysis/promo_analysis/`)

A promotion model that sizes the opportunity and designs a randomized store pilot. Observational data can predict demand and size what is at stake, but it cannot prove that a promotion causes extra sales; that answer comes from the pilot.

| File | What it does |
| --- | --- |
| `model_lib.py` | Shared Python library (pandas, numpy, scikit-learn, scipy) used by notebooks 01–05: demand baseline, break-even, pilot design and power, readout, sales bridge, and store archetypes. It must stay a **file** (not a notebook) in the same folder as the notebooks |
| `Initial Analysis.py` | Initial checks: when coded coupons appear (by month, POS regime, store, and code), and how many rows are analysis-ready |
| `01_baseline_and_opportunity.py` | Demand baseline per store and daypart without a new promotion (evaluated with WAPE against a naive benchmark) and an opportunity map of quiet dayparts with enough volume |
| `02_scenarios_and_pilot_design.py` | Break-even lift for each offer, dollars at stake, stratified random assignment of stores to control / offer A / offer B, and power (stores and weeks needed) |
| `03_pilot_readout.py` | Pilot readout: lift vs. control with randomization inference, incremental contribution, cannibalization guardrails, a scale / stop / inconclusive rule, and uplift targeting. `DEMO = True` generates a fake pilot (not real numbers) |
| `04_sales_bridge.py` | Sales bridge between two periods: traffic, basket, mix, list price, new or retired items, and discounts; the bars add up exactly to the change in `fact_check.net_sales` |
| `05_store_archetypes.py` | Store archetypes with PCA + K-means (k chosen by silhouette and stability), for use as pilot strata |

> Assumptions such as contribution margin, free-item price and cost, minimum purchase, and redemption rate are marked `ASSUMPTION` in notebook 02 and should be replaced with client data. Notebook 01 can write `tacobueno.discounting_gold.promo_opportunity_slots` when `WRITE_TABLE = True`.

## Deployment and execution (DAB)

```bash
databricks bundle validate --target dev     
databricks bundle deploy --target dev       
databricks bundle run taco_bueno_descuentos_medallion  
```

A run recalculates all layers in dependency order: bronze → silver → star schema → analytical views.

### Reruns and backfills

- The daily job (`tacobueno_daily_pipeline`) runs at 06:00 (America/Chicago), allows one run at a time, retries twice with a 5-minute wait, and emails on failure.
- It always runs with `full_refresh: false`. Auto Loader keeps a checkpoint of the files already read, so a rerun ingests only new files and does not duplicate rows; the silver and gold layers are recomputed from what is in bronze.
- To backfill, drop the new daily files in `/Volumes/tacobueno/discounting/csvfiles/` and run the job again. Set `full_refresh` to `true` only on purpose and by hand (for example after changing a column definition), never in the scheduled run.ma → analytical views.
