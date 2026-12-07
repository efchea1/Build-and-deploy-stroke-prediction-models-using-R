# Build and deploy a stroke prediction model using R

Five machine learning models that predict stroke risk from demographic, clinical and lifestyle data, built and evaluated in R (tidymodels) and deployed as an interactive R Shiny app.

**5,110 patients · 5 models compared · best ROC AUC 0.85 (logistic regression) · 2 evaluation problems found and documented**

## The problem

According to the World Health Organization (WHO), stroke is the 2nd leading cause of death globally, responsible for approximately 11% of total deaths. Catching high-risk patients early matters, and routinely collected data (age, glucose, blood pressure, smoking) could help flag them.

The catch is that stroke is rare. In this dataset only about 5% of patients had a stroke, so a model that predicts "no stroke" for everyone is already about 95% accurate while catching nobody. The real question is whether a model can **rank** stroke patients above everyone else, and whether it actually **flags** them at the threshold you use.

## What I built

- **A modeling pipeline** ([`Build-deploy-stroke-prediction-model-R.Rmd`](Build-deploy-stroke-prediction-model-R.Rmd)) that cleans the data (median-imputes missing BMI, encodes categorical variables), splits it 75/25 into training and test sets (`set.seed(123)`), and trains five classifiers with one shared tidymodels recipe:
  logistic regression (`glm`), random forest (`ranger`), support vector machine (`kernlab`), decision tree (`rpart`) and XGBoost (`xgboost`).
- **An imbalance-aware evaluation** on the held-out test set (1,278 patients, 67 with stroke): ROC AUC, PR AUC, and sensitivity and specificity at the default 0.5 threshold, all with stroke = "Yes" as the event of interest.
- **An R Shiny app** ([`app.R`](app.R)) where users enter patient characteristics and see each model's predicted stroke probability with low / moderate / high risk badges, view each model's metrics and confusion matrix, and download the results.

Predictors: age, gender, average glucose level, BMI, hypertension, heart disease, marital status, work type, residence type and smoking status.

## Screenshots

![Shiny app showing each model's predicted stroke probability with risk badges](docs/shiny-app.png)

![Originally reported vs corrected ROC AUC: logistic regression 0.15 to 0.85, XGBoost 0.16 to 0.84, random forest 0.17 to 0.82, decision tree 0.50 unchanged](docs/roc-auc-before-after-fix.png)

![Stroke patients flagged at the 0.5 threshold, out of 67: logistic regression 1, XGBoost 2, random forest 0, SVM 6, decision tree 0](docs/strokes-caught-at-default-threshold.png)

## What broke + the fix

### 1. My evaluation was scoring the wrong class

**What broke:** The first version of this project reported ROC AUC values of 0.15-0.34, with recall near 1.00 for most models. On paper, the models ranked stroke risk worse than chance while catching almost every stroke, which made no sense together.

The cause: the outcome's factor levels are `No`, `Yes`, and yardstick treats the **first** level (`No`) as the event by default. So every metric was measuring "No stroke". ROC AUC came out as 1 - AUC, and precision and recall described the patients who did *not* have a stroke.

**The fix:** The evaluation code now sets `event_level = "second"` so that stroke = "Yes" is the event, and I reran the same pipeline with the same seed. The corrected ROC AUCs are 0.82-0.85 for the three best models (chart above), and the findings changed completely: random forest and XGBoost went from near-perfect recall to catching 0-2 of 67 strokes.

**Lesson:** When a metric looks impossible, check which class the software treats as positive before interpreting it.

### 2. Good ranking still caught almost no strokes

**What broke:** Even after the fix, at the default 0.5 probability threshold the three best-ranking models flagged at most 2 of the 67 stroke patients. With only about 5% positive cases, predicted probabilities rarely exceed 0.5, so the models default to "No stroke". Accuracy (about 95%) hid this completely.

**The fix (recommended next steps):** Choose the threshold deliberately instead of using 0.5. For example, pick the threshold that reaches a target sensitivity (such as 80%) on validation data and report the resulting specificity and false positives. Also handle the imbalance with class weights, down-sampling or SMOTE, tuned with cross-validation and a stratified split (`initial_split(..., strata = stroke)`).

### 3. The SVM's probabilities contradicted its own predictions

**What broke:** The SVM's yes/no predictions catch more strokes than any other model (6 of 67). But its predicted probabilities ranked patients *worse* than chance: ROC AUC 0.34, and PR AUC 0.04, below the 5.2% stroke rate. In the app it also gave much lower risks than the other models for the same patient. An earlier rerun had reported 0.65 for the same model, which is close to 1 - 0.34.

I checked the probabilities against the model's own predictions on the test set:

| | `.pred_Yes` > 0.5 | `.pred_Yes` ≤ 0.5 |
|---|---|---|
| Predicted "Yes" | 0 | 49 |
| Predicted "No" | 0 | 1,229 |

Not one patient got a stroke probability above 0.5, yet the model predicted "Yes" for 49 of them. Scoring the SVM with its `.pred_No` column instead gives a ROC AUC of **0.66**. The probability columns are swapped relative to the class labels. The SVM (`kernlab`) gets its probabilities from a separate calibration step fitted with random internal cross-validation, so they are not guaranteed to line up with its class predictions.

**The fix:** I report the SVM's probability-based metrics as unreliable rather than as a result, and left it out of the ROC AUC comparison chart. Its sensitivity, specificity and counts come from its class predictions, which are consistent. Next step: add an automatic check that predicted probabilities agree with predicted classes for every model, and rank SVM patients with its decision values or recalibrate them on a separate validation set.

**Lesson:** Cross-check a model's probabilities against its own predictions and against the other models. One summary number can hide that they disagree.

## Results (test set, stroke = event)

| Model | ROC AUC | PR AUC | Sensitivity @ 0.5 | Specificity @ 0.5 | Accuracy | Strokes flagged (of 67) | False positives |
|---|---|---|---|---|---|---|---|
| Logistic Regression | **0.85** | **0.23** | 1.5% | 99.9% | 94.8% | 1 | 1 |
| XGBoost | 0.84 | 0.21 | 3.0% | 99.8% | 94.7% | 2 | 3 |
| Random Forest | 0.82 | 0.20 | 0.0% | 100% | 94.8% | 0 | 0 |
| Support Vector Machine | 0.34† | 0.04† | 9.0% | 96.4% | 91.9% | 6 | 43 |
| Decision Tree | 0.50 | n/a* | 0.0% | 100% | 94.8% | 0 | 0 |

\*The decision tree made no splits and gives every patient the same probability, so it has no ranking ability (ROC AUC 0.50). Its computed PR AUC (0.53) is an artifact of all predictions being tied, so it is not reported.\
†The SVM's probability columns are swapped (see What broke #3); scored correctly, its ROC AUC is about 0.66. Its sensitivity, specificity and counts come from its class predictions.

A "predict No for everyone" baseline reaches 94.8% accuracy on this test set, the same as most of the models.

## Findings

1. **Logistic regression, XGBoost and random forest rank stroke risk well (ROC AUC 0.82-0.85).** The simplest model, logistic regression, performed as well as the more complex ones.
2. **At the default 0.5 threshold, no model is useful for catching strokes.** The three best-ranking models flagged at most 2 of the 67 stroke patients.
3. **Accuracy is misleading on imbalanced data.** High accuracy here mostly reflects the 95% of patients who did not have a stroke.
4. **Key predictors:** in the logistic regression, age (p < 0.001), average glucose level (p = 0.003) and hypertension (p = 0.004) were significant; BMI was not. Age was also the most important variable in the random forest (permutation importance).

## Recommendations

- **Choose the decision threshold deliberately**, based on a target sensitivity on validation data.
- **Address class imbalance** with class weights, down-sampling or SMOTE, using cross-validation and a stratified split.
- **Report imbalance-aware metrics** (ROC AUC, PR AUC, sensitivity, specificity, calibration) instead of accuracy.
- **Validate externally before any clinical use.** This project is a learning exercise on a public dataset and is not a clinical decision tool.

## Running it

1. Open `Build-deploy-stroke-prediction-model-R.Rmd` in RStudio and knit it. It trains the models and saves the files the app needs (`*_model.rds`, `evaluation_metrics.csv*`, `*confusion_matrices.rds*`).
2. Run `app.R` from the same folder (`shiny::runApp()`).

Data: [`Data/healthcare-dataset-stroke-data.csv`](Data/healthcare-dataset-stroke-data.csv) (5,110 patients, 12 columns).

## Tools

R, tidymodels (recipes, parsnip, workflows, yardstick), glm, ranger, kernlab, rpart, xgboost, R Shiny.

## Author

**Emmanuel Fle Chea, MPH**\
Founder & Sole Developer, Lexify Health | Clinical Data Scientist\
[github.com/efchea1](https://github.com/efchea1) · [lexify.health](https://lexify.health) · [LinkedIn](https://www.linkedin.com/in/emmanuel-fle-chea/)

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE.txt).

© 2025 Emmanuel Fle Chea.
