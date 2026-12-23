# Student lab sheet: from model to deployment

Three sessions of 2 hours. Work alone or in pairs.

## Learning outcomes

After this lab you can:

1. Explore a dataset before training, and explain what you found.
2. Train, compare and save regression, classification and clustering models.
3. Track experiments with MLflow.
4. Serve a model through an API and use it from a web app.
5. Package an application with Docker.
6. Apply the same workflow to your own dataset.
7. Test and deploy an application from GitHub.

## Before session 1

- Install Python 3.11, Git and Docker Desktop. On Windows, start Docker Desktop once and restart if it asks.
- Create accounts on GitHub and Streamlit Community Cloud.
- Get your own copy of the project as your lecturer explains.

---

## Session 1: data, training and tracking

**Task 1.1. Set up (25 min).** Follow README section 1.

> **Checkpoint 1:** `python --version` shows `Python 3.11` and your terminal line starts with `(.venv)`.

**Task 1.2. Explore the data (30 min).** Run `streamlit run Home.py`, open **House prices** and use the tab **1. Explore data (EDA)**. Answer these questions:

1. Which column has missing values? (Overview)
2. In **One column**, look at MedHouseVal. Why is the last bar so tall?
3. In **Two columns**, plot Longitude (x) against Latitude (y), coloured by MedHouseVal. Where are the expensive districts?
4. Which feature has the strongest correlation with MedHouseVal?

Stop the app with `Ctrl+C`. EDA also works in code. Run `python`, then type:

```python
from mlops_lab.data import load_housing, load_cancer, load_customers

load_housing().isna().sum()
load_cancer()["malignant"].value_counts()
load_customers().describe()
```

Leave Python with `exit()`.

> **Checkpoint 2:** `AveBedrms` has 207 missing values. The cancer data has 357 benign (0) and 212 malignant (1) cases. There are 500 customers.

**Task 1.3. Train (25 min).** Open `mlops_lab/train_regression.py` and find where the data is split, where the model is chosen and where it is saved. Then run:

```bash
python -m mlops_lab.train_all
```

> **Checkpoint 3:** the regression output shows `"selected_model": "Random Forest"` with `"r2"` about 0.80. The clustering output shows `"best_k": 5`. The last digits may differ slightly on your computer.

**Task 1.4. Compare runs in MLflow (20 min).** Run the command below and open http://localhost:5000. Open the experiment `mlops-lab-clustering`.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

> **Checkpoint 4:** you see 9 clustering runs, from `k=2` to `k=10`. The highest silhouette is at `k=5`.

**Discuss (20 min):** which mistake is worse in the cancer project, a false alarm or a missed cancer? Which metric shows it?

---

## Session 2: API, web app and Docker

**Task 2.1. Start the API (25 min).** Run `uvicorn api.main:app --reload` and open http://localhost:8000/docs. Open **POST /predict/clustering**, choose **Try it out**, and send income 100 and spending score 85.

> **Checkpoint 5:** the answer is `{"cluster": 3, "segment": "High income, high spending"}`.

**Task 2.2. Break it on purpose (15 min).** Send `"annual_income": -5`.

> **Checkpoint 6:** status 422, with the field `annual_income` and the message `Input should be greater than or equal to 10`.

**Task 2.3. Start the web app (30 min).** Keep the API running. In a second terminal, start the web app without `API_URL`, then again with it (README section 3). Open **House prices**, tab **3. Predict**, and press **Predict**.

> **Checkpoint 7:** the sidebar text changes from "saved models" to "API at http://localhost:8000". With the starting values, the house price page shows about $247,000 both times.

**Task 2.4. Use Docker (40 min).** Stop both programs with `Ctrl+C`. Read `docker/Dockerfile.api`, then run:

```bash
docker compose up --build
```

> **Checkpoint 8:** in another terminal, `docker compose ps` shows `api` and `app`, both `(healthy)`. The web app opens at http://localhost:8501.

**Discuss (10 min):** why is `API_URL` equal to `http://api:8000` in Docker, and not `http://localhost:8000`?

---

## Session 3: own data, testing and deployment

**Task 3.1. Use your own dataset (35 min).** Choose a CSV or Excel file with at least 100 rows. Do not use personal data. If you have none, use an included sample. In the app, open a page under **Use your own data** and:

1. **Explore:** write down three findings from the EDA step, including one data problem.
2. **Train** with the standard settings. Does the model beat the baseline?
3. **Improve:** change one thing at a time (features, trees, depth or k), train again, and compare the runs in **Experiment history**.
4. **Predict:** move the sliders. Which feature changes the prediction most?

> **Checkpoint 9:** the experiment history shows at least 3 runs, and you can explain which one you prefer. With the car sample and standard settings, the selected model is Gradient Boosting with r2 about 0.91.

**Task 3.2. Test (10 min).** Run `ruff check .` and `pytest`.

> **Checkpoint 10:** `All checks passed!` and `53 passed`. Warnings are fine.

**Task 3.3. See a test fail (10 min).** In `mlops_lab/config.py`, change the smallest `annual_income` from `10` to `-10`. Run `pytest tests/test_api.py`, read the failure, then undo the change.

> **Checkpoint 11:** one test fails: `test_invalid_input_names_the_field[changes0-annual_income]`, because the API now accepts -5 and answers 200 instead of 422. After you undo the change, all tests pass.

**Task 3.4. Push to GitHub (25 min).** Follow README section 7, step A.

> **Checkpoint 12:** the **Actions** tab shows a green tick for the jobs `test` and `docker`.

**Task 3.5. Deploy (25 min).** Follow README section 7, step B.

> **Checkpoint 13:** your app opens at a public address ending in `.streamlit.app`, and a classmate can use it.

**Exercises (homework).**

---

## Exercises

### Regression

1. **Easy.** On the house price page, keep all starting values and set the median income to 2, 3.9 and 8. Record the three prices and describe the effect of income.
2. **Medium.** Add `GradientBoostingRegressor` as a third candidate in `build_candidates()`. Train again. Which model is selected, and why?
3. **Challenging.** Prices of $500,000 or more are recorded as 5.0 or 5.00001. Train without those districts. Compare MAE and R2 with the original. Explain why one improves and the other gets worse.

### Classification

1. **Easy.** Use the confusion matrix on the page to calculate accuracy, precision and recall by hand. Compare with the table.
2. **Medium.** The model says "malignant" when the probability is at least 0.5. Calculate precision and recall on the test data for the limits 0.5, 0.3, 0.2 and 0.1. Which would you choose, and why?
3. **Challenging.** Make the limit a setting in `config.py` and use it in `predict.py`. Write a test that proves it works.

### Clustering

1. **Easy.** Predict the segment for these customers (income, spending): (30, 85), (60, 50), (100, 15), (45, 65). Which one is hardest to place, and why?
2. **Medium.** Show why scaling matters. Multiply income by 1,000, run K-Means with k = 5 without `StandardScaler`, and look at the average income and spending of each cluster.
3. **Challenging.** Cluster the scaled data with `AgglomerativeClustering`. Compare its silhouette with K-Means. Why is it harder to use in our API?

### Own dataset

1. **Easy.** Train your model again with only the two most important features. How much worse is it?
2. **Medium.** Train your dataset with `mlops_lab/train_custom.py` and compare the models in MLflow.
3. **Challenging.** Serve your own model through `/predict/custom/...`. Send one normal request and one with a value outside the training range. Explain the warning.

## What to submit

1. The link to your GitHub repository, with a green tick in Actions.
2. The link to your Streamlit app.
3. A report of up to 3 pages: screenshots of checkpoints 4, 8, 9 and 13, your three EDA findings, your exercise answers, and one thing you would improve.
