# Project explanations

All scores below come from running `python -m mlops_lab.train_all` on this project.

**Terms used in every project**

- **Feature:** an input column. **Target:** the value we want to predict.
- **Training data / test data:** the model learns from 80% of the rows and is judged on the other 20%, which it has never seen.
- **Cross-validation (cv):** split the training data into 5 parts, train on 4, check on the fifth, and repeat. We choose the model with this score. The test data is kept for one final, honest check.
- **Pipeline:** preprocessing and model joined into one object, so new data is always prepared the same way as the training data.

- **EDA (exploratory data analysis):** looking at the data before training, to find patterns and problems.
- **Baseline:** a model that ignores the features. It predicts the average, or the most common class. A useful model must beat it.

## What to look for in EDA

| Question | Where in the app | Why it matters |
|---|---|---|
| How many rows, and what is in each column? | Overview | Too few rows give unreliable models |
| Are values missing or duplicated? | Overview, Data quality | Gaps must be filled, copies removed |
| Is the shape even, or are there extreme values? | One column | Extreme values pull the mean and can mislead a model |
| Which feature follows the target? | Two columns, Correlation | Shows what the model can learn from |
| Do two features say the same thing? | Correlation | One of them may be enough |
| Are the classes balanced? | One column (target), Data quality | With uneven classes, accuracy is misleading |
| Does a feature give the answer away? | Data quality | Data leakage: great test scores, useless in practice |

## 1. Regression: house prices

**Problem.** Predict a number: the median house price of a California district.

**Dataset.** 20,640 districts and 8 features, such as income, rooms and location. The target is in units of $100,000.

**Algorithms.**
- *Linear Regression* adds up the features, each multiplied by a weight. It is simple and easy to explain.
- *Random Forest* averages 80 decision trees. It can learn curves and combinations, such as "near the coast and high income".

**Metrics**

| Model | cv RMSE | MAE | RMSE | R2 |
|---|---|---|---|---|
| Linear Regression | 0.7205 | 0.5336 | 0.7455 | 0.5759 |
| **Random Forest** | **0.5112** | **0.3298** | **0.5076** | **0.8034** |

**How to read them**
- **MAE** (mean absolute error) 0.3298 means the prediction is wrong by about $32,980 on average.
- **RMSE** (root mean squared error) punishes large mistakes more. It is higher than MAE, so some districts have large errors.
- **R2** 0.80 means the model explains about 80% of the variation in prices.

**Limits.** The data is from 1990. Prices above $500,000 were recorded as $500,001, so the model cannot predict expensive districts well.

## 2. Classification: breast cancer

> For education only, not for medical use.

**Problem.** Predict a category: benign (harmless) or malignant (cancer).

**Dataset.** 569 tumours (357 benign, 212 malignant). We use the 10 "mean" measurements out of 30 to keep the web form short. In this project malignant = 1. In scikit-learn's original it is 0.

**Algorithms.**
- *Logistic Regression* gives a weight to each measurement and turns the total into a probability.
- *Random Forest* combines the votes of 100 decision trees.

**Metrics**

| Model | cv F1 | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.9113 | 0.9298 | 0.8864 | 0.9286 | 0.9070 |
| **Random Forest** | **0.9162** | **0.9386** | **0.9070** | **0.9286** | **0.9176** |

**Confusion matrix of the Random Forest** (114 test cases)

| | Predicted benign | Predicted malignant |
|---|---|---|
| **Actually benign** | 68 | 4 (false alarms) |
| **Actually malignant** | 3 (missed cancers) | 39 |

**How to read them**
- **Accuracy:** 107 of 114 cases are correct.
- **Precision:** of 43 cases called malignant, 39 were malignant.
- **Recall:** of 42 malignant cases, 39 were found. The 3 missed cancers are the most serious mistakes, so recall matters most here.
- **F1:** one score that balances precision and recall.

**Limits.** The two models are very close. With only 114 test cases, a difference of one case changes accuracy by almost 1%, so we cannot claim that one is clearly better.

## 3. Clustering: customer segments

**Problem.** Find groups of similar customers. There is no target, so nobody tells the model the correct answer. This is **unsupervised learning**.

**Dataset.** 500 synthetic customers with annual income (thousands) and spending score (1 to 100).

**Algorithm.** *K-Means* places k centres, assigns each customer to the nearest one, moves the centres to the middle of their customers, and repeats. The features are scaled first, because K-Means uses distance.

**Choosing k**

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 610.58 | 0.3743 |
| 3 | 382.83 | 0.4773 |
| 4 | 193.91 | 0.5807 |
| **5** | **74.31** | **0.6807** |
| 6 | 66.32 | 0.6242 |
| 7 | 58.79 | 0.5325 |

- **Elbow method:** inertia is the total squared distance to the centres. It always falls as k grows. We look for the bend, which is at k = 5.
- **Silhouette score:** from -1 to 1. Higher means customers are close to their own group and far from the others. The best value is also at k = 5.

**The clusters**

| Cluster | Description | Customers | Mean income | Mean spending | Possible action |
|---|---|---|---|---|---|
| 0 | Low income, low spending | 90 | 28.1 | 21.2 | Low-cost essentials |
| 1 | Medium income, medium spending | 142 | 60.0 | 49.6 | Regular promotions |
| 2 | High income, low spending | 90 | 96.2 | 20.7 | Find out why they do not buy |
| 3 | High income, high spending | 88 | 97.0 | 83.0 | Loyalty rewards |
| 4 | Low income, high spending | 90 | 27.9 | 80.6 | Discounts and bundles |

**Limits.** We created the data with five groups, so finding five is expected. Real customers are rarely separated this clearly. Cluster numbers are only labels: cluster 4 is not "better" than cluster 0.

## 4. General projects: your own data

The same three project types, for any table. Results on the included samples with the standard settings:

| Sample | Task | Rows | Selected model | Result | Baseline |
|---|---|---|---|---|---|
| Car fuel economy | Regression (mpg) | 398 | Gradient Boosting | RMSE 2.20, R2 0.91 | RMSE 7.35, R2 0.00 |
| Penguins | Classification (species) | 344 | Logistic Regression | F1 1.00 | F1 0.20 |
| Wine chemistry | Clustering | 178 | K-Means, k = 3 | Silhouette 0.28 | |

**How to read them**
- The car model is wrong by about 1.7 mpg on average (MAE 1.66).
- The penguin score is perfect on only 69 test birds. The cross-validation score, 0.992, is a fairer estimate. This dataset is unusually easy.
- The wine silhouette is low: the groups exist but overlap. Compare it with 0.68 for the synthetic customers.

For classification, precision, recall and F1 are "macro" averages: calculate the score for each class, then take the mean, so rare classes count equally.
