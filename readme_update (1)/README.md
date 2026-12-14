# 🏦 Who Will Say Yes? Bank Term Deposit Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit_learn](https://img.shields.io/badge/scikit_learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Validation](https://img.shields.io/badge/validation-out--of--time-1f3b73)

Predicting which bank customers will subscribe to a term deposit **before the call is made**, and testing it the way it would actually be used: **trained on the past, judged on the future**.

Built on 41,188 phone-marketing calls from a Portuguese bank (May 2008 to Nov 2010).

> 🚀 **With the same number of calls, the model's top 10% converts at 60% vs 31% in random order, halving the cost per new customer (€17 vs €32).**

![Cumulative gain on future calls](images/gains.png)

## ✨ Highlights

* 🕰️ **Honest, out-of-time evaluation:** trained on 2008–09, tested once on 8,238 *newer* calls the model never saw
* 🔍 **Caught a hidden trap:** the same model scores **0.81 ROC-AUC on a random split but 0.69 on future data**. The random split was quietly leaking time.
* 🧪 **Six models properly tuned** with `RandomizedSearchCV`; the three tied leaders are combined in a **soft-voting ensemble**
* 🔒 **Leak-free pipelines:** every learned step (encoding, scaling, weighting) is fitted on training data only. `duration` is removed because it is only known after the call.
* 💰 **Decisions in euros, not just metrics:** calibrated probabilities, a break-even threshold, profit and cost-per-customer analysis
* 📡 **Production-ready:** saved pipeline + calibrator + threshold, drift monitoring (PSI) and a retraining plan

## 🕵️ The Twist: Why the Score Went *Down* (and Why That's Good)

The first version reported **0.81 ROC-AUC**. That number was too good to be true.

![Calls and success rate over time](images/drift.png)

The campaign changed completely over time:

| Year | Calls | Success rate |
|:-|-:|-:|
| 2008 | 27,690 | 4.8% |
| 2009 | 11,440 | 19.5% |
| 2010 | 2,058 | **52%** |

A random split mixes 2010 calls into training and 2008 calls into the test. The model then partly learns **which period a call came from** (through month and economic indicators), something it can never know when predicting the *next* campaign.

![Random vs time-based split](images/honest_score.png)

**0.69 is the number a bank could actually rely on.** Knowing the difference is the point of this project.

## 📊 Model Comparison

Six models tuned on a **time-based validation block** (Nov 2008 to May 2009), with 95% bootstrap confidence intervals:

![Validation ROC-AUC of six tuned models](images/model_comparison.png)

| Model | Validation ROC-AUC | 95% CI | Validation PR-AUC |
|:-|-:|:-:|-:|
| **Ensemble (XGBoost + GB + RF)** 🏆 | **0.625** | 0.608 – 0.643 | **0.194** |
| XGBoost | 0.621 | 0.604 – 0.640 | 0.193 |
| Gradient Boosting | 0.614 | 0.595 – 0.633 | 0.186 |
| Random Forest | 0.610 | 0.591 – 0.628 | 0.180 |
| Decision Tree | 0.586 | 0.574 – 0.598 | 0.158 |
| Logistic Regression | 0.572 | 0.554 – 0.590 | 0.160 |
| SVM (RBF) | 0.520 | 0.499 – 0.538 | 0.134 |

The top three overlap within their confidence intervals, so picking one would be picking noise. Averaging them was the safer choice.

### Final test (newest 20% of calls, used once)

| ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|-:|-:|-:|-:|-:|-:|
| **0.686** (0.674 – 0.698) | **0.482** (no-skill 0.302) | 0.321 | 0.969 | 0.482 | 0.193 |

Recall is deliberately high. With €10 per call and €100 per new deposit, missing a buyer costs **10× more** than a wasted call, so the cut-off sits at the **10% break-even probability**, not at an arbitrary 0.5.

## 💰 Business Value

![Success rate and cost per subscription](images/cost_per_subscription.png)

| Customers called | Success rate (model) | Success rate (random) | Share of all buyers reached | Cost per new deposit |
|-:|-:|-:|-:|-:|
| Top 10% | **59.9%** | 30.9% | 19.8% | **€16.7** vs €32.4 |
| Top 20% | **54.9%** | 30.4% | 36.3% | **€18.2** vs €32.9 |
| Top 30% | **49.7%** | 30.1% | 49.3% | **€20.1** vs €33.2 |

* **Limited call-centre capacity:** work the ranked list top-down and get about **2× the conversions** per call
* **Low-conversion periods:** on the 13% validation period, the threshold rule cut **29% of calls** and raised profit by **19%**
* *Cost figures are stated assumptions; swap in the bank's real numbers and the threshold updates automatically (cost ÷ value)*

## 🔍 What Drives a "Yes"?

![Drivers with confidence intervals](images/drivers.png)

* **Contacted before:** 57–66% subscribe vs 9% for first-time contacts, the strongest signal
* **Previous campaign success:** 65.1% subscribe again (n = 1,373)
* **Mobile beats landline:** 14.7% vs 5.2%
* **Diminishing returns:** 13% after 1 call, falling to 3% after 11+ calls, so cap repeat calls at about 3

Do these patterns hold every year? Only one does:

![Segments by year](images/segments_by_year.png)

Students and retired customers look great in the pooled data, but that is mostly a **2009 effect**. **Previous contact is the only signal that stays strong in every year.** All of these are associations from observational data, so the honest next step is an A/B test.

![Permutation importance](images/importance.png)

## 🛠️ Workflow

1. **Explore:** missing-value patterns (`unknown` turns out to be informative), IQR outliers, subscription rates with **Wilson confidence intervals**, and a full time-trend analysis
2. **Prepare (inside a pipeline):** `never_contacted` flag from `pdays = 999`, one-hot encoding with `unknown` kept as a category, scaling only for linear models and SVM
3. **Split by time:** Fit (64%) → Validation (16%) → Test (20%), always older → newer
4. **Tune:** `RandomizedSearchCV` over six models, with class weighting as a hyperparameter
5. **Check design choices:** `unknown` as a category beat mode imputation (0.621 vs 0.563); SMOTENC and SMOTE did **not** beat tuned class weights
6. **Calibrate and decide:** Platt calibration, cost-based threshold, precision-recall trade-off
7. **Evaluate once:** bootstrap CIs, ROC and PR curves, calibration curve, profit analysis
8. **Ship:** saved `joblib` package + PSI drift check + monitoring plan

## 🚀 Quick Start

```bash
git clone https://github.com/kakashsunny/portuguese-bank-marketing-prediction.git
cd portuguese-bank-marketing-prediction
pip install -r requirements.txt
jupyter notebook
```

Download the [dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1000-ProtugeseBank.zip), place `bank-additional-full.csv` in the project folder, then open `PRCP_1000_Portuguese_Bank_Marketing_KAKASH_v2.ipynb` and run all cells (about 5 minutes).

**Use the saved model on new customers:**

```python
import joblib
pkg = joblib.load('bank_marketing_model_v2.joblib')   # needs add_contact_features from the notebook
prob = pkg['calibrator'].predict(pkg['pipeline'].predict_proba(new_customers)[:, 1])
call_list = new_customers[prob >= pkg['threshold']]
```

## ⚠️ Limitations

* Within a single period, customer attributes separate buyers only moderately (without call `duration`, which is unusable before the call)
* The training data has no 2010-like conditions, and calibrated probabilities under-estimated the test period (25% predicted vs 30% actual), so monthly recalibration is part of the plan
* Cost and value figures are assumptions
* Campaign periods are reconstructed from the file's date order
* Subgroup findings are associations, not proven causes

## 🔭 Next Steps

* Rolling monthly retrain-and-test evaluation
* Richer customer history (products held, balances)
* A/B tests for contact channel and timing
* Uplift modelling: target the customers a call actually *persuades*, not those who would buy anyway

## 📚 Reference

Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22-31.

## 👤 Author

**K. Akash**, B.Tech in Computer Science and Engineering
[GitHub](https://github.com/kakashsunny)

⭐ **Found this useful? Give it a star.** Suggestions are welcome through issues.
