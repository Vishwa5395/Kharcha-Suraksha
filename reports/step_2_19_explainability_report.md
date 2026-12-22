# Step 2.19 — Model Explainability & Feature Importance Report

**Selected Model:** `hist_gb_balanced`  
**Decision Threshold:** `0.9300`  
**Method:** Permutation importance (PR-AUC scoring, 5 repeats) on 26,538 stratified validation transactions (all 1,538 fraud + 25,000 legitimate).  

> **Important caveat:** Feature importance measures *predictive contribution* within this model — **not causality**. High correlation among amount/deviation/prev5 features means importance can split across correlated signals.

## Top 15 Most Influential Signals

| Rank | Feature | Business Meaning | Mean PR-AUC Drop | Std |
|---:|---|---|---:|---:|
| 1 | `amt` | Transaction Amount ($) | 0.08408 | 0.00133 |
| 2 | `merchant_amount_deviation` | Amount Minus Merchant Avg ($) | 0.00871 | 0.00023 |
| 3 | `category__04` | Category: grocery_pos | 0.00595 | 0.00041 |
| 4 | `customer_prev5_amt_max` | Customer Prev-5 Max Amount ($) | 0.00515 | 0.00054 |
| 5 | `customer_prev5_amt_mean` | Customer Prev-5 Mean Amount ($) | 0.00512 | 0.00085 |
| 6 | `merchant_prior_std_amount` | Merchant Historical Spend Std ($) | 0.00361 | 0.00031 |
| 7 | `transaction_hour_cos` | Hour of Day (cos cyclical) | 0.00344 | 0.00028 |
| 8 | `customer_hours_since_last_activity` | Hours Since Customer's Last Tx | 0.00150 | 0.00014 |
| 9 | `merchant_amount_ratio` | Amount / Merchant Avg Ratio | 0.00135 | 0.00024 |
| 10 | `category__12` | Category: shopping_pos | 0.00132 | 0.00041 |
| 11 | `transaction_hour` | Hour of Day (0-23) | 0.00132 | 0.00035 |
| 12 | `customer_prev5_amt_std` | Customer Prev-5 Std Amount ($) | 0.00096 | 0.00010 |
| 13 | `category__11` | Category: shopping_net | 0.00085 | 0.00019 |
| 14 | `category__01` | Category: food_dining | 0.00074 | 0.00011 |
| 15 | `category__00` | Category: entertainment | 0.00072 | 0.00019 |

## Local Explanation Case Studies

Each case highlights the top 5 high-importance signals with the largest scaled deviation from the typical training median (proxy for analyst triage — exact TreeSHAP values can be added if `shap` is installed later).

### True Positive (Highest-risk Fraud)
- **Probability:** `1.0000` | **Predicted:** `1` | **Actual:** `1`
  - Transaction Amount ($) (`amt`): scaled = `+13.18` (importance weight `0.0841`)
  - Amount Minus Merchant Avg ($) (`merchant_amount_deviation`): scaled = `+14.54` (importance weight `0.0087`)
  - Customer Prev-5 Mean Amount ($) (`customer_prev5_amt_mean`): scaled = `+10.43` (importance weight `0.0051`)
  - Customer Prev-5 Max Amount ($) (`customer_prev5_amt_max`): scaled = `+6.57` (importance weight `0.0052`)
  - Amount / Merchant Avg Ratio (`merchant_amount_ratio`): scaled = `+9.24` (importance weight `0.0013`)

### False Positive (Flagged Legit)
- **Probability:** `0.9991` | **Predicted:** `1` | **Actual:** `0`
  - Transaction Amount ($) (`amt`): scaled = `+11.55` (importance weight `0.0841`)
  - Amount Minus Merchant Avg ($) (`merchant_amount_deviation`): scaled = `+13.00` (importance weight `0.0087`)
  - Customer Prev-5 Max Amount ($) (`customer_prev5_amt_max`): scaled = `+8.38` (importance weight `0.0052`)
  - Customer Prev-5 Mean Amount ($) (`customer_prev5_amt_mean`): scaled = `+5.15` (importance weight `0.0051`)
  - Amount / Merchant Avg Ratio (`merchant_amount_ratio`): scaled = `+10.44` (importance weight `0.0013`)

### False Negative (Missed Fraud)
- **Probability:** `0.0008` | **Predicted:** `0` | **Actual:** `1`
  - Transaction Amount ($) (`amt`): scaled = `-0.53` (importance weight `0.0841`)
  - Amount Minus Merchant Avg ($) (`merchant_amount_deviation`): scaled = `-0.50` (importance weight `0.0087`)
  - Customer Prev-5 Mean Amount ($) (`customer_prev5_amt_mean`): scaled = `-0.72` (importance weight `0.0051`)
  - Merchant Historical Spend Std ($) (`merchant_prior_std_amount`): scaled = `+0.84` (importance weight `0.0036`)
  - Customer Prev-5 Max Amount ($) (`customer_prev5_amt_max`): scaled = `-0.34` (importance weight `0.0052`)

### True Negative (Typical Legit)
- **Probability:** `0.0000` | **Predicted:** `0` | **Actual:** `0`
  - Transaction Amount ($) (`amt`): scaled = `+4.23` (importance weight `0.0841`)
  - Amount Minus Merchant Avg ($) (`merchant_amount_deviation`): scaled = `+4.71` (importance weight `0.0087`)
  - Merchant Historical Spend Std ($) (`merchant_prior_std_amount`): scaled = `+1.61` (importance weight `0.0036`)
  - Amount / Merchant Avg Ratio (`merchant_amount_ratio`): scaled = `+3.96` (importance weight `0.0013`)
  - Customer Prev-5 Mean Amount ($) (`customer_prev5_amt_mean`): scaled = `+0.56` (importance weight `0.0051`)
