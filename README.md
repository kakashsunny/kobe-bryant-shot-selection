# 🏀 Kobe Bryant Shot Selection: What Makes a Shot Worth Taking?

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit_learn](https://img.shields.io/badge/scikit_learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Models](https://img.shields.io/badge/models_compared-11-552583)

Predicting whether each of **Kobe Bryant's 30,697 shots** (1996 to 2016) went in, then using the model to answer a coach's question: **which shots are actually worth taking?**

> 🎯 **The model rates shots on a points scale. On shots it never saw, its best 20% averaged 1.57 points per shot and its worst 20% averaged 0.58, and its predicted and actual points per shot agree at r = 0.99.**

![Kobe shot map coloured by field-goal percentage](images/shot_map.png)

## ✨ Highlights

* 🧪 **11 model families compared** with 5-fold CV; the strongest were tuned with `RandomizedSearchCV`, and the champion was picked on **training data before the test set was opened**
* 📏 **Every number comes with a sample size and a confidence interval:** Wilson intervals for rates, bootstrap intervals for model metrics, Bonferroni correction for multiple tests
* 🕵️ **Myths tested, not assumed:** no "hot hand", no playoff effect, and the late-game drop is mostly shot selection
* 🔒 **Leakage checked two ways:** CV grouped by game (same score as random split) and a forward-in-time test over the last seasons
* 🏀 **From prediction to strategy:** expected points per shot, so a coach gets numbers they can act on, not a yes/no label
* ✅ **Honest about the ceiling:** about 66–68% accuracy, because defender distance and shot clock are not in the data

## 📊 What the Data Says

### 1. Distance and shot type decide almost everything

![Expected points per shot by zone](images/points_by_zone.png)

| Zone | Shots | Field-goal % | Points per shot |
|:-|-:|-:|-:|
| Restricted area | 5,932 | 61.8% | **1.24** |
| Left corner 3 | 240 | 37.1% | 1.11 |
| Right corner 3 | 333 | 33.9% | 1.02 |
| Above-the-break 3 | 4,720 | 32.9% | 0.99 |
| Paint (non-restricted) | 3,880 | 45.4% | 0.91 |
| **Mid-range** | **10,532** | 40.6% | **0.81** |

Mid-range was **41% of all attempts** and the lowest-value shot on the floor. Corner-3 values are less certain because the samples are small (n < 350).

### 2. *How* the shot is taken matters more than anything else

![Field-goal percentage by action type](images/action_type.png)

`action_type` has the strongest link to the outcome (Cramér's V = 0.38). The plain **Jump Shot makes up 62% of attempts but only goes in 32.7%**. Driving layups (74%), pull-ups (72%) and running jumpers (75%) are far better.

### 3. Context barely matters

After Bonferroni correction, **playoffs, opponent, month and weekday all have negligible effect sizes.** Playoffs: 44.5% vs 44.6% in the regular season. Home is 45.6% vs 43.6% away, which is small.

### 4. Two popular stories do not hold up

| Claim | What the data shows |
|:-|:-|
| 🔥 "He gets hot after a make" | 43.7% after a make vs 45.1% after a miss. After makes he shot from **further out** (14.5 vs 12.6 ft); within the same zone there is **no difference**. |
| ⏱️ "Clutch time is tough" | Last 5 seconds: 26.4% (n = 938) vs 45.3%. Part is longer shots, but it is **lower within the same zone too** (mid-range 31% vs 41%), so the shots are rushed or contested. |

### 5. The data drifts over a 20-year career

![FG percentage across seasons](images/career_arc.png)

FG% sat around 43–47% for most of the career, then fell to **35.6% in 2015-16**. That is why a forward-in-time test is part of this project.

## 🤖 Modelling

![Accuracy and F1 of the models](images/model_comparison.png)

Everything sensible lands at **about 66–68% accuracy and ROC-AUC ≈ 0.70**, against **55.4%** for always predicting "miss". The model families are statistically tied (repeated-CV standard deviation ≈ 0.5 points), so the choice came down to the metrics the brief asks for, accuracy and F1, plus calibration.

| Model (test set, 5,140 shots) | Threshold | Accuracy | F1 | ROC-AUC |
|:-|-:|-:|-:|-:|
| Always "miss" baseline | 0.50 | 0.554 | 0.000 | 0.500 |
| Gaussian Naive Bayes | 0.50 | 0.642 | 0.412 | 0.668 |
| Logistic Regression (tuned) | 0.44 | 0.672 | 0.563 | 0.691 |
| XGBoost (tuned) | 0.50 | **0.679** | 0.559 | 0.702 |
| **Random Forest (tuned)** 🏆 | **0.41** | 0.659 | 0.591 | 0.700 |
| Soft-Voting Ensemble (tuned) | 0.39 | 0.648 | **0.601** | 0.701 |

### Champion: tuned Random Forest at threshold 0.41

| Metric | Test result | 95% bootstrap CI |
|:-|-:|:-:|
| Accuracy | **0.659** | 0.646 – 0.672 |
| F1 (made shots) | **0.591** | 0.573 – 0.608 |
| ROC-AUC | **0.700** | 0.686 – 0.714 |
| PR-AUC | 0.691 | |
| Precision / Recall | 0.635 / 0.553 | |
| Brier score | 0.211 | |
| Calibration | predicted **0.448** vs actual **0.446** | |

**Why this one:** best balance of accuracy and F1, well-calibrated probabilities, no scaling needed, cheap to run. If raw accuracy matters most, tuned XGBoost at 0.50 is the alternative (accuracy 0.68, F1 0.56). The threshold is a business choice, not a fixed rule.

### Robustness checks

* **Same-game leakage:** CV grouped by game gives ROC-AUC **0.710 vs 0.708** for the random split, so no leakage
* **Forward in time:** training on early seasons and predicting 2012-16 keeps the ranking quality (ROC-AUC 0.713) but **over-predicts makes** (0.460 predicted vs 0.408 actual) because the late-career decline is not in the training data
* **Unlabelled shots are a random sample:** a chi-square check on 5,000 unlabelled shots found no significant difference, so a random split matches the prediction task

## 🏀 From Prediction to Strategy

![Predicted vs actual points per shot](images/expected_points_deciles.png)

Multiplying the predicted make probability by the shot's value (2 or 3) gives **expected points per shot**. Grouping unseen test shots into ten bands, predicted and actual points track each other closely (**r = 0.99**).

| # | Recommendation | Evidence |
|:-|:-|:-|
| 1 | Move mid-range volume towards the rim and corner threes | 1.24 vs 0.81 points per shot |
| 2 | Turn stand-still jumpers into movement shots | Jump Shot 32.7% vs driving layup 74% |
| 3 | Get the shot up before the last seconds | 26.4% vs 45.3%, also lower within the same zone |
| 4 | A make should not trigger a harder shot | No hot hand; difficulty rose after makes |
| 5 | Skip opponent- or weekday-specific plans | Negligible effect sizes |
| 6 | Use probability, not yes/no | About 1 in 3 calls is wrong whatever the model |
| 7 | Recalibrate every season | The forward test shows drift |

*These are associations in observational data (defenders decide which shots are available), so the next step is a controlled before/after comparison.*

## 🛠️ Workflow

1. **Data checks:** missing values (only the target), duplicates, constant and duplicated columns, MCAR test on the unlabelled shots
2. **EDA:** court maps, distance and zone analysis, expected points, game context, career trends, outliers (kept, since back-court heaves are genuine)
3. **Features:** shot angle, seconds left in period, last-5-seconds and last-minute flags, home/away, overtime, season number, 3-point flag
4. **Pipelines:** `ColumnTransformer` + `Pipeline`, so encoding and scaling are learned on training data only
5. **Compare:** 11 model families under 5-fold CV, tuned with `RandomizedSearchCV` on log-loss
6. **Choose the threshold** on out-of-fold training predictions, then **fix the champion**
7. **Evaluate once** on the held-out test set with bootstrap CIs, PR curve and calibration
8. **Stress-test:** grouped CV, repeated 5×3 CV, forward-in-time test
9. **Score** the 5,000 unlabelled shots into `shot_predictions.csv`

## 🚀 Quick Start

```bash
git clone https://github.com/kakashsunny/nba-shot-selection-kobe-bryant.git
cd nba-shot-selection-kobe-bryant
pip install -r requirements.txt
jupyter notebook
```

Download the [dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1008-NBAShotSelection.zip), place `data.csv` in a `Data/` folder, then open `PRCP-1008-NBA-Shot-Selection_v2.ipynb` and run all cells (about 10 minutes). The output is `shot_predictions.csv`, with a make probability and predicted flag for each of the 5,000 unlabelled shots.

## 📂 Data

* Kobe Bryant shot records: 30,697 shots from 1996 to 2016, 25 columns
* 25,697 labelled shots (used for training and testing) and 5,000 unlabelled shots (scored by the model)
* Source: project dataset provided with the PRCP-1008 brief (link in Quick Start)

## ⚠️ Limitations

* About a **68% accuracy ceiling**: defender distance, shot clock, passer and fatigue are not in the dataset
* All findings are **associations**, not proven causes
* Corner-3 results rest on small samples
* The model drifts with the career, so it needs seasonal recalibration

## 🔭 Next Steps

* Add tracking data (defender distance, shot clock, assisted or not)
* Rolling form and minutes played as features
* Season-by-season retrain with a calibration monitor
* Extend to other players and compare shot profiles

## 👤 Author

**K. Akash**, B.Tech in Computer Science and Engineering
[GitHub](https://github.com/kakashsunny)

⭐ **Found this useful? Give it a star.** Suggestions are welcome through issues.
