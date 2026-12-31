# 💳 Online Payments Fraud Detection & Business Rule Analysis

![Python](https://shields.io)
![Pandas](https://shields.io)
![Scikit-Learn](https://shields.io)
![Matplotlib](https://shields.io)

## 📌 Project Overview
This project analyzes **6.36 million online payment transactions** (`PS_20174392719_1491204439457_log.csv` / PaySim dataset) to uncover fraudulent transaction patterns, audit the effectiveness of the existing flagging system, evaluate rule-based detection strategies, and engineer features for machine learning classification.

---

## 📊 Key Metrics & Findings

* **Dataset Scale:** `6,362,620` transactions across `11` features (`0` missing values, `0` duplicate rows).
* **Severe Class Imbalance:** Only `8,213` transactions (`0.13%`) are fraudulent, while `6,354,407` (`99.87%`) are legitimate.
* **Existing System Failure:** The legacy `isFlaggedFraud` rule caught only **16 out of 8,213** actual fraud cases—a **99.81% miss rate**.
* **High-Risk Channels:** **100% of fraud** occurs exclusively in `TRANSFER` (`4,097` cases, `0.77%` fraud rate) and `CASH_OUT` (`4,116` cases, `0.18%` fraud rate) transactions. `PAYMENT`, `CASH_IN`, and `DEBIT` had `0` fraud cases.
* **Financial Impact:**
  * **Total Fraud Loss:** `$12,056,415,427.84` (~$12.06B)
  * **Average Fraud Amount:** `$1,467,967.30` (vs. `$178,197.04` for normal transactions overall, and `4.67x` higher than normal `TRANSFER`/`CASH_OUT` transactions).
  * **Maximum Single Fraud:** `$10,000,000.00`
* **Behavioral Anomalies:**
  * **Account Draining:** In **98.05%** of fraud cases, the sender's account balance drops to `$0.00` after the transaction (`newbalanceOrig == 0`).
  * **Receiver Balance Anomaly:** In **49.75%** of fraud cases, the receiver's balance does not increase at all (`balance_change_dest == 0`), compared to only `1.62%` in legitimate transfers/cash-outs.
  * **Accounting Discrepancy:** **99.16%** of fraudulent transactions have zero sender balance accounting error (`oldbalanceOrg - newbalanceOrig - amount == 0`), whereas `94.73%` of legitimate `TRANSFER`/`CASH_OUT` records show non-zero balance discrepancies.

---

## ⚖️ Business Rule Evaluation (Recall vs. Precision)

To improve upon the legacy system, four rule-based filters were tested on the `2,770,409` `TRANSFER` and `CASH_OUT` transactions:

| Business Rule | Fraud Caught | Recall (%) | False Alarms | Precision (%) | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule 1:** `TRANSFER` or `CASH_OUT` only | 8,213 | 100.0% | 2,762,196 | 0.30% | 0.60 |
| **Rule 2:** Sender Balance = `0` (`newbalanceOrig == 0`) | 8,053 | 98.1% | 2,488,603 | 0.30% | 0.60 |
| **Rule 3:** Receiver Balance Change `<= 0` | 4,113 | 50.1% | 44,630 | **8.44%** | **14.39** |
| **Rule 4:** Sender Balance = `0` & Amount `> $10,000` | 7,775 | 94.7% | 2,443,704 | 0.30% | 0.60 |

* **Best Rule-Based Trade-off:** **Rule 3** (`TRANSFER`/`CASH_OUT` + `balance_change_dest <= 0`) achieved the highest F1 score (`14.39`), cutting manual review volume from `2.77M` down to `48,743` alerts while still capturing `50.1%` of all fraud.

---

## 🛠️ Feature Engineering & ML Preparation

To overcome the high false-positive rate of static business rules, domain-specific features were engineered and prepared using a stratified 80/20 train-test split (`2,216,327` training rows / `554,082` testing rows):

* `errorBalanceOrig`: Discrepancy in sender balance (`oldbalanceOrg - newbalanceOrig - amount`)
* `errorBalanceDest`: Discrepancy in receiver balance (`oldbalanceDest + amount - newbalanceDest`)
* `balance_change_orig` & `balance_change_dest`: Net balance delta for sender and receiver
* `amount_ratio_orig`: Transaction amount relative to initial sender balance (`amount / (oldbalanceOrg + 1)`)
* `is_transfer` & `is_cash_out`: Binary encoded high-risk transaction flags

---

## 📈 Visualizations Included
The notebook generates high-resolution (`300 DPI`) analytical charts and a 4-panel executive summary dashboard:
1. `chart1_system_fail.png` — Legacy System Audit (Caught vs. Missed Fraud)
2. `chart2_fraud_by_type.png` — Fraud Distribution by Transaction Type
3. `chart3_receiver_balance.png` — Receiver Balance Increase Comparison (Fraud vs. Normal)
4. `chart4_rules_comparison.png` — Business Rules Recall vs. Precision Trade-off
5. `chart5_financial_impact.png` — Financial Impact & Average Transaction Size
6. `chart6_balance_error.png` — Sender Balance Accounting Error Analysis
7. **Executive Business Dashboard** — Combined 2x2 grid summarizing key findings

---

## 💻 Tech Stack
* **Environment:** Google Colab
* **Data Manipulation:** `Pandas`, `NumPy`
* **Visualization:** `Matplotlib` (`pyplot`, `gridspec`)
* **Machine Learning Prep:** `Scikit-Learn` (`train_test_split`, `RandomForestClassifier`)

---

## 🚀 How to Run
1. Download the PaySim dataset (`PS_20174392719_1491204439457_log.csv`) from [Kaggle](https://kaggle.com).
2. Upload the `.csv` or `.zip` file to your Google Drive.
3. Open the `.ipynb` notebook in Google Colab, mount your Drive, and run all cells sequentially.

---

## 💡 Recommendations for Next Steps
* **Deploy ML Classification:** Train and evaluate the `RandomForestClassifier` (or `XGBoost`/`LightGBM`) on the engineered features to achieve high recall without the high false-positive volume of static rules.
* **Real-Time Tiered Alerting:** Automatically hold or trigger 2FA on `TRANSFER`/`CASH_OUT` transactions where `balance_change_dest <= 0` and `newbalanceOrig == 0`.

