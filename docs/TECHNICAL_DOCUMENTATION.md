# Technical documentation

Team Ctrl Z · Databricks x Sun Holdings hackathon · Taco Bueno promotions

This document explains how the pipeline, the data model and the promotion model work, which assumptions they rest on, what the results are and what they do not prove. The repository `README.md` describes each table and file; this document explains the design and the reasoning.

## 1. Problem and approach

Taco Bueno wants to know which promotions pay for themselves, in which dayparts and in which stores. The data is two years of daily point-of-sale (POS) files from two different POS systems, with no cost data, no customer identifier and no control stores.

Our approach has three parts:

1. **Pipeline.** Turn the raw files from both POS systems into one comparable star schema, without dropping any record.
2. **Dashboards and analysis.** Describe cost, coverage and sales with the same definitions everywhere.
3. **Model and pilot.** Find where there is room for an offer, compute how much extra traffic each offer needs to pay for itself, and design a randomized store pilot that can confirm or reject it. Historical data cannot prove that a promotion causes extra sales, so the pilot is the proof.

## 2. Architecture

```
CSV files (/Volumes/tacobueno/discounting/csvfiles/)
   |  Auto Loader
   v
BRONZE  discounting_bronze.tb_transactions_raw      streaming table, all columns as STRING
   |
   v
SILVER  discounting_silver.tb_transactions_clean    normalized POS, business flags, 19 expectations
   |
   v
GOLD    discounting_dim   star schema: 6 dimensions + fact_check + fact_transaction_line
        discounting_gold  aggregates (5) + dq_gold_exclusions
   |
   +--> Databricks AI/BI dashboards: Promotion Monitor, Comparable Sales
   +--> analysis/promo_analysis notebooks 01 to 05 (model, pilot, bridge, store types)
```

- **Orchestration:** one Lakeflow pipeline (`Taco Bueno Descuentos - Medallion`, serverless, Photon) deployed with a Databricks Asset Bundle. A daily job runs it at 06:00 America/Chicago with 2 retries and an email on failure, always with `full_refresh: false`.
- **Why this shape:** bronze keeps raw fidelity, silver is the only place where cleaning and typing happen, and gold only reads rows that are marked analysis-ready.

## 3. Data and the POS change

- **Coverage:** 100.4M rows in silver, 13.8M checks and 119 stores, January 2025 to September 2026.
- **Two POS systems.** Stores migrated gradually between November 2025 and January 2026. What changed:
  - *Check total.* In the legacy POS, `Total` excludes tax and discount. In the current one it includes them. Silver restates the legacy total as `check_total = gross - discount + tax`.
  - *Row grain.* Legacy lines could carry a quantity. Silver explodes them to one row per unit sold. Legacy lines with quantity 0 (combo components and modifiers) become 1-unit, no-charge rows flagged `is_component_line`.
  - *Discounts.* Item-level discounts exist only in the legacy POS. Coded coupon lines exist only in the current POS. Check-level discounts exist in both.
  - *Channels.* The current taxonomy is Drive Thru, Dine-In, Carry Out, Online and Mobile. Legacy codes with no reliable mapping become `Legacy (unmapped)`.
  - *Item codes.* The code format changed again on 19 and 20 July 2026, so products are matched by **name**, not by code.
- **Promotion program.** Each check gets a `promo_program`: `FREE` (100% discount, which are employee meals), `P10`, `P20`, `P50`, `COUPON_LINE`, `PARTIAL_OR_OTHER` or `NONE`. When there is no code it is inferred from the discounted percentage, so it describes how much was discounted, not which campaign it was.
- **Standard filter used in every analysis and dashboard:** `NOT has_void AND is_analysis_ready AND promo_program <> 'FREE'`. Employee meals are excluded because they are not promotions.

## 4. Data quality

- **Nothing is deleted.** Silver keeps every bronze row. Gold models every silver row. Rows that cannot be analyzed carry `is_analysis_ready = FALSE` (missing date, store or check number, or a date before 2025-01-01).
- **19 expectations in silver** (3 key rules and 16 monitors). All use `@dp.expect`, so violations are counted in the pipeline UI and the row stays, because many anomalies are informative (for example, coupon lines carry a negative price on purpose).
- **Audit:** `discounting_gold.dq_gold_exclusions` counts the flagged rows by reason (reasons overlap, so do not add them up).
- **Reconciliation:** after the silver update, `fact_check` and the analysis-ready checks match (13,788,596 checks) and no record was discarded.
- **Known data issue:** in store 5262, 72 check keys combine different purchases. Sales are kept, but check counts, average ticket and daypart for those rows need correction. The store sits in pilot arm B and can be excluded.

## 5. Promotion model

All notebooks are in `analysis/promo_analysis/` and share `model_lib.py`, which must stay a file in the same folder as the notebooks.

### 5.1 Baseline and idle index (notebook 01)

- **Method:** gradient-boosted Poisson regression (scikit-learn `HistGradientBoostingRegressor` with Poisson loss) on a store x daypart x week panel, with calendar features only (day of week, month, holidays), and a temporal holdout.
- **Evaluation:** weekly WAPE of 7.8% against 7.3% for a naive average of the last weeks. The model does **not** beat the naive benchmark, so its value is not forecasting; it gives a fair baseline and the map of where there is room.
- **Idle index by daypart** (how empty a daypart is compared with the store's busiest one):

| Daypart | Idle index | Weekly checks per store |
| --- | --- | --- |
| Morning | 0.62 | 179 |
| Lunch | 0 | 478 |
| Afternoon (2 to 5 pm) | 0.39 | 285 |
| Dinner | 0.29 | 317 |
| Late night | 0.87 | 61 |

The afternoon combines idle capacity with enough volume to measure, so it is the target daypart. Of the 115 profiled stores, 113 have at least 30 weekly afternoon checks and enter the pilot.

### 5.2 Break-even (notebook 02)

For an offer, the break-even lift is the extra share of checks it needs so that incremental contribution covers its cost.

- **Discount:** `u* = d*tau / (m - d*tau)`, with `d` the discount, `tau` the share of checks that redeem it and `m` the contribution margin.
- **Free item:** `u* = c / (m*T - c)`, with `T` the average ticket and `c = tau * e * k`, where `e` is the share of eligible checks (those meeting the minimum purchase), `k = (1 - kappa)*(1 - m)*p + kappa*p` is the cost per redemption, `p` the item price and `kappa` the share who would have bought it anyway.

| Offer | Break-even lift | Worst-case pilot cost (no extra traffic) |
| --- | --- | --- |
| Free Beef Crispy Taco, $8 minimum (B1) | +0.9% at a $2 item; about +1.3% at today's $2.96 list price | $5.0K to about $7.5K |
| 20% off (A2) | +3.2% | about $18K |
| 10% off (A1) | +1.6% | $9.0K |

The cost is for 37 stores over 6 weeks. Margins of 55%, 65% and 75% are tested. If the discount applied to **all** sales (100% redemption) the lift needed would be +18.18% for 10% off and +44.44% for 20% off; this is shown in the dashboard and does not contradict the figures above, which assume 10% redemption.

### 5.3 Pilot design (notebook 02)

- **Arms:** control (no offer), offer A (20% off) and offer B (free taco with an $8 minimum), in the afternoon only.
- **Assignment:** stratified random assignment of 113 stores with re-randomization (300 tries) and a balance check. Result: 38 control, 38 A, 37 B, worst absolute standardized mean difference 0.099 (below 0.1 means very similar groups). Store archetypes (notebook 05) are balanced across arms (chi-square p about 0.7).
- **Timeline:** 4 weeks of baseline (before the offers exist), then 6 weeks of offer. Each store is compared with its own baseline.
- **Power:** Monte Carlo simulation on real store-level series. With 37 stores per arm and 6 weeks, the **minimum detectable effect** (80% power) is about 4% to 6%. An offer that pays for itself with a smaller lift can still come out inconclusive; this is the "blind zone" reported for each offer.

### 5.4 Readout and decision rule (notebook 03)

- **Estimator:** difference-in-differences on the store metric `ln(post / pre)`, with a bootstrap 95% confidence interval (2.5 and 97.5 percentiles) and randomization inference for the p-value.
- **Metric:** weekly contribution per store in the afternoon slot, with other dayparts monitored for cannibalization.
- **Decision:** `SCALE` if the whole 95% interval is above the hurdle (0), `STOP` if the whole interval is below, otherwise `INCONCLUSIVE` (extend the test).
- **Demo mode:** `DEMO = True` generates a fake pilot to practice reading results. Its numbers are never reported. For the real readout, set `DEMO = False` and provide the real dates and the assignment table.
- **After the pilot:** uplift targeting (Ascarza, 2018, *Journal of Marketing Research*) can focus the offer on the stores and hours that respond most.

### 5.5 Sales bridge (notebook 04)

Splits the change between two periods (Sep 1 to 28, 2025 and Aug 31 to Sep 27, 2026) into traffic, basket, mix, list price, new or retired items and discounts. The bars add up exactly to the change in `fact_check.net_sales`.

| Result | Value |
| --- | --- |
| Checks | 605,393 to 635,223 (+4.9%) |
| Net ticket | $13.07 to $13.96 (+6.9%) |
| Net sales | $7.91M to $8.87M (+12.1%, about +$960K) |
| Per check: list price / basket / mix / new vs retired items / discounts | +$0.81 / +$1.27 / -$0.52 / -$0.50 / -$0.17 |

List price explains about 91% of the net ticket gain. Basket, mix and new or retired items together add +$0.25 per check. The bridge describes where the change comes from; without control stores it cannot credit anything to a promotion.

### 5.6 Store archetypes (notebook 05)

PCA (to 85% of variance, after winsorizing at 2% and 98% and standardizing) followed by K-means, with k chosen by silhouette and stability measured by the adjusted Rand index. Result for 115 stores: k = 2 (silhouette 0.20, stability 0.98), two broad types and not sharp clusters.

- Type 1, 71 stores: about 1,530 weekly checks, $13.94 average ticket, more dinner and late night, 9.0% of checks with a promotion.
- Type 2, 44 stores: about 1,290 weekly checks, $12.95 average ticket, more lunch and morning, 7.5% of checks with a promotion.
- The afternoon weighs 21% to 22% of checks in both types.

## 6. Assumptions to replace with client data

Marked `ASSUMPTION` in notebook 02.

| Assumption | Value used |
| --- | --- |
| Contribution margin (no cost data was provided) | 65%, tested at 55% and 75% |
| Redemption (`tau`) | 10%, tested at 5% and 20% |
| Free item price | $2 (today's list price of the Beef Crispy Taco is $2.96) |
| Minimum purchase for the free taco | $8 (73% of afternoon checks qualify; 48% at $12) |
| Share who would have bought the item anyway (`kappa`) | 30% |

## 7. What the data can and cannot prove

| Limit | What it blocks | What we do instead |
| --- | --- | --- |
| No cost or margin data | Profit per promotion | Break-even with an assumed margin |
| No promotion calendar or program definitions | Crediting sales lift to a promotion | Infer programs from discount rate and codes |
| No customer ID | New versus returning customers | Measure at check, store and hour level |
| No control stores in past price or POS events | Price elasticity and promotion effect | Randomized pilot with control stores |
| Item discounts only in the legacy POS | Item-level promotion return after 2026 | Check-level discounts and coded discount lines |

- **Price elasticity.** The notebooks `ElasticityApril2025.py`, `ElasticityJuly.py` and `Elasticity_Events.py` report elasticity for the two chain-wide list-price increases (April 21, 2025 and July 6, 2026). They are not identified as causal effects because every store changed at once.
- **Staggered coupon launch.** An event study on the staged launch of coupons was tested and discarded: every store received the coupon in the same window and at the same time as the new POS, so there are no clean comparison stores.
- **Past promotions.** The coded free-taco coupon (`001018`) ran in 115 stores from 2025-12-06 to 2026-07-19 ($91.4K, 33.6K checks), chain-wide and without control, so it could not be measured. The 2-for-1 code (`640432130`) runs in 113 stores since 2026-07-19 on about 0.2% of checks.
- **Associations.** The PCA and Random Forest on the store-day panel (63,862 store-days) show that day of week, the store itself and the channel mix explain daily sales. They describe associations, not causes.

## 8. How to run

1. **Pipeline:** `databricks bundle validate --target dev`, then `databricks bundle deploy --target dev` and `databricks bundle run taco_bueno_descuentos_medallion`. A run recalculates every layer in dependency order.
2. **Notebooks:** import `analysis/promo_analysis/` into the workspace (Import, File, or Git folders), keeping `model_lib.py` in the same folder. Run `01` to `05` in order. Notebook 02 stores the assignment in `tacobueno.discounting_gold.promo_pilot_assignment`; notebook 05 reads it.
3. **Before the pilot:** replace the `ASSUMPTION` values in notebook 02 with client data and rerun it.
4. **After the pilot:** run notebook 03 with `DEMO = False`, the real dates and the assignment table.

## 9. Tables created by the model

| Table | Written by |
| --- | --- |
| `tacobueno.discounting_gold.promo_opportunity_slots` | Notebook 01 when `WRITE_TABLE = True` |
| `tacobueno.discounting_gold.promo_pilot_assignment` | Notebook 02 |