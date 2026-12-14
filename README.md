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
