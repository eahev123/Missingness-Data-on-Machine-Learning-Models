# How Missingness Affects Machine Learning: A Study of Imputation and MCAR Missingness in Appliance Energy Predictions

## Project Overview

This project investigates how missing data affects machine learning models used to predict household appliance energy consumption. Specifically, it examines how different imputation techniques perform when increasing amounts of Missing Completely at Random (MCAR) data are introduced into a dataset.

Four imputation techniques are compared across five missingness levels using three machine learning regression models. The study also examines how chronological and randomized train/test splits influence predictive performance.

The primary goal is to understand whether accurately reconstructing missing values translates into better machine learning predictions.

## Research Objectives

This study addresses four main research questions:

1. How does increasing MCAR missingness affect the reconstruction accuracy of different imputation methods?
2. How do different imputation methods influence the predictive performance of Linear Regression, Random Forest, and Gradient Boosting?
3. Does the imputation method that produces the most accurate reconstruction also produce the best downstream predictive performance?
4. How does chronological versus randomized train/test partitioning influence predictive performance?

## Dataset

The project uses the **Appliances Energy Prediction Dataset** from the UCI Machine Learning Repository.

- **Dataset:** Appliances Energy Prediction
- **Source:** [UCI Machine Learning Repository](https://doi.org/10.24432/C5VC8G)
- **Observations:** 19,735
- **Collection Period:** Approximately 4.5 months
- **Sampling Frequency:** Every 10 minutes
- **Predictor Variables:** 29 original features
- **Target Variable:** Appliances (household appliance energy consumption in watt-hours)

The dataset contains indoor temperature and humidity measurements, outdoor weather conditions, lighting consumption, and additional random variables.

Five temporal features were extracted from the original timestamp:

- Hour of the day
- Day of the month
- Day of the week
- Month
- Weekend indicator

## Methodology

The experiments follow a structured machine learning workflow.

### 1. Data Preprocessing

The original dataset was examined through exploratory data analysis, including summary statistics, feature distributions, histograms, and correlation analysis.

The timestamp was converted into a datetime variable, and five additional temporal predictors were created.

Feature standardization was performed for KNN and Iterative Imputation. Scaling parameters were fitted using training data only to prevent information leakage.

### 2. Missing Data Simulation

Missing values were artificially introduced using the Missing Completely at Random (MCAR) mechanism.

Five missingness levels were evaluated:

| Missingness Level | Description |
|---|---|
| 0% | Complete-data baseline |
| 10% | Low missingness |
| 20% | Moderate missingness |
| 40% | High missingness |
| 60% | Very high missingness |

Nested missingness masks were generated so that higher missingness levels included values already masked at lower levels.

Separate masks were generated for training and testing datasets. The same masks were reused across imputation methods to ensure consistent comparisons.

### 3. Imputation Techniques

Four imputation methods were evaluated:

- **Mean Imputation:** Replaces missing values with the mean of the corresponding feature.
- **Median Imputation:** Replaces missing values with the median of the corresponding feature.
- **K-Nearest Neighbors (KNN):** Estimates missing values using information from the five nearest observations based on feature similarity.
- **Iterative Imputation:** Estimates missing values through repeated modeling of relationships among predictor variables, using a maximum of ten iterations.

### 4. Machine Learning Models

Three regression algorithms were used to predict household appliance energy consumption.

| Model | Description |
|---|---|
| Linear Regression | Baseline regression model used to estimate linear relationships between predictors and energy consumption. |
| Random Forest | Ensemble of decision trees used to capture nonlinear relationships. |
| Gradient Boosting | Sequential ensemble of decision trees in which each tree attempts to correct errors from previous trees. |

The following configurations were used:

- Linear Regression: Default configuration.
- Random Forest: 100 estimators.
- Gradient Boosting: 100 estimators, learning rate of 0.1, and maximum tree depth of 3.

### 5. Train/Test Evaluation

Two different train/test partitioning strategies were examined.

**Chronological Split (80/20)**

The primary evaluation method. Earlier observations were used for training, while later observations were reserved for testing. This approach evaluates how well models generalize to future observations.

**Randomized Split (80/20)**

A secondary diagnostic evaluation in which observations were randomly distributed between training and testing datasets. This allows observations from different time periods to appear in both sets.

### 6. Performance Metrics

Both imputation reconstruction accuracy and downstream predictive performance were evaluated using three metrics.

| Metric | Purpose | Preferred Result |
|---|---|---|
| MAE | Measures average absolute prediction error. | Lower |
| RMSE | Measures prediction error while penalizing larger errors. | Lower |
| R² | Measures the proportion of target variance explained by the model. | Higher |

For reconstruction evaluation, metrics were calculated only at artificially masked predictor locations.

For predictive evaluation, model predictions were compared against actual appliance energy consumption values in the testing dataset.

## Results and Findings

### Imputation Reconstruction

Iterative Imputation achieved the lowest test reconstruction MAE at every nonzero missingness level.

| Missingness | Iterative Imputation Test MAE |
|---|---:|
| 10% | 2.496 |
| 20% | 3.402 |
| 40% | 3.373 |
| 60% | 4.029 |

KNN generally produced the second-best reconstruction results, while Mean and Median Imputation produced higher reconstruction errors.

These results indicate that Iterative Imputation was the most effective method for reconstructing artificially masked predictor values in this experiment.

### Appliance Energy Prediction

The chronological evaluation produced substantially different results across the three machine learning models.

| Model | Average MAE |
|---|---:|
| Linear Regression | 57.51 Wh |
| Random Forest | 152.60 Wh |
| Gradient Boosting | 132.24 Wh |

Linear Regression achieved the strongest average predictive performance under chronological evaluation.

Importantly, the imputation method with the best reconstruction accuracy did not consistently produce the best downstream predictions.

The effectiveness of each imputation method depended on the prediction model, missingness level, and evaluation strategy.

### Chronological vs. Randomized Evaluation

Randomized evaluation produced considerably better results for the tree-based models.

| Model | Chronological MAE | Randomized MAE |
|---|---:|---:|
| Linear Regression | 57.51 Wh | 54.56 Wh |
| Random Forest | 152.60 Wh | 45.86 Wh |
| Gradient Boosting | 132.24 Wh | 50.00 Wh |

The difference highlights the importance of preserving temporal ordering when evaluating machine learning models intended to predict future observations.

The chronological split exposed the models to a later testing period with a different temporal distribution from the training data. The randomized split allowed observations from different time periods to appear in both datasets, producing more favorable results.

## Key Conclusions

The study produced several important findings:

1. **Iterative Imputation provided the best reconstruction accuracy.** It consistently achieved the lowest test MAE across all nonzero missingness levels.

2. **Better reconstruction does not guarantee better predictions.** The imputation method that most accurately recovered missing values did not necessarily produce the best appliance energy predictions.

3. **Model selection matters.** Linear Regression performed more consistently under chronological evaluation than Random Forest and Gradient Boosting.

4. **Evaluation strategy significantly influences results.** Randomized evaluation produced much better results for the tree-based models, while chronological evaluation provided a more demanding assessment of future-period generalization.

5. **Imputation and prediction should be evaluated separately.** Selecting an imputation technique based solely on reconstruction accuracy may not identify the best approach for a downstream prediction task.

## Limitations

Several limitations should be considered when interpreting the results:

- Missing values were artificially introduced using MCAR rather than naturally occurring missing-data patterns.
- The experiments used a single household energy dataset.
- The models used fixed hyperparameters rather than a separate hyperparameter optimization process.
- Iterative Imputation produced convergence warnings in some experiments because the maximum of ten iterations was reached before the stopping criterion was satisfied.
- The chronological evaluation revealed challenges associated with temporal distribution differences between training and testing observations.

## References

The research draws on previous work involving missing-data mechanisms, imputation techniques, energy prediction, and time-series evaluation.

Key references include:

- Rubin, D. B. (1976). *Inference and Missing Data.*
- Candanedo, L. M., Feldheim, V., and Deramaix, D. (2017). *Data Driven Prediction Models of Energy Use of Appliances in a Low-Energy House.*
- Troyanskaya et al. (2001). *Missing Value Estimation Methods for DNA Microarrays.*
- van Buuren and Groothuis-Oudshoorn (2011). *mice: Multivariate Imputation by Chained Equations in R.*
- Bergmeir, Hyndman, and Koo (2018). *A Note on the Validity of Cross-Validation for Evaluating Autoregressive Time Series Prediction.*

## Author

**Ethan Heverly**  
Bagley College of Engineering  
Mississippi State University  
Starkville, Mississippi, USA

## Acknowledgment

This project was completed as part of the CSE 7000 coursework at Mississippi State University.
