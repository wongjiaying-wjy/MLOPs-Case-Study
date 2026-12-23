# MLOps Lab: machine learning web apps

A teaching project that takes regression, classification and clustering models from data to deployment. Use the three ready-made projects, or **upload your own dataset**. **MLOps** means the practices that turn a model into a reliable service people can use.

## Two ways to use the app

**1. Use your own data** (general projects). Upload a CSV or Excel file, then follow three steps:

| Step | What you can do |
|---|---|
| 1. Explore data (EDA) | Filter rows, see distributions, compare columns, view correlations, get a list of data problems |
| 2. Train | Pick the target, features, models and settings. Compare with a baseline. See errors and feature importance. Every run is kept in a history |
| 3. Predict | Move sliders and see the prediction change, draw "what if" charts, or predict a whole file |

Sample datasets are included, so you can try it without a file. See [Using your own data](#4-use-your-own-data).

**2. Ready-made projects**, trained in advance and served through the API:

| Project | Type | Question it answers | Selected model | Test result |
|---|---|---|---|---|
| House prices | Regression | How much is a house in this district? | Random Forest | R2 0.80, MAE $32,980 |
| Breast cancer | Classification | Is this tumour benign or malignant? | Random Forest | Recall 0.93, F1 0.92 |
| Customer segments | Clustering | Which customers are similar? | K-Means, k = 5 | Silhouette 0.68 |

> The breast cancer project is for education only, not for medical use.

**Documents:** [Project explanations](docs/PROJECTS.md) · [Code guide](docs/CODE_GUIDE.md) · [Student lab sheet](docs/LAB_SHEET.md)

## Architecture

```mermaid
flowchart LR
  D[(Data)] --> T[Train and evaluate]
  T --> M[(Saved models)]
  T --> L[MLflow history]
  M --> A[FastAPI service]
  A -->|API_URL is set| W[Streamlit web app]
  M -->|API_URL is not set| W
  U[User] --> W
  G[Push to GitHub] --> C[GitHub Actions: lint, test, build]
  G --> S[Streamlit Community Cloud]
```

An **API** lets one program ask another for something over the web. Here, the web app asks the API for predictions. If there is no API, the web app loads the saved models itself.

## Folder structure

```text
mlops-lab/
├── Home.py                      menu and home page of the web app
├── views/
│   ├── 1_House_Prices.py        ready-made regression project
│   ├── 2_Breast_Cancer.py       ready-made classification project
│   ├── 3_Customer_Segments.py   ready-made clustering project
│   ├── 4_Regression_Studio.py       regression with your own data
│   ├── 5_Classification_Studio.py   classification with your own data
│   └── 6_Clustering_Studio.py       clustering with your own data
├── api/
│   └── main.py                  API addresses (/health, /predict/...)
├── mlops_lab/                   code shared by training, API and web app
│   ├── config.py                paths, random seed, input ranges
│   ├── data.py                  loads or generates the datasets
│   ├── train_regression.py      trains the house price model
│   ├── train_classification.py  trains the breast cancer model
│   ├── train_clustering.py      trains the customer segment model
│   ├── train_all.py             runs all three training scripts
│   ├── tracking.py              saves models and logs to MLflow
│   ├── schemas.py               input validation rules
│   ├── predict.py               loads models and predicts
│   ├── client.py                chooses the API or the local models
│   ├── profiling.py             reads any table and finds data problems
│   ├── general.py               trains and predicts on any table
│   ├── train_custom.py          trains on your own file from the terminal
│   ├── charts.py                all charts, in one style
│   ├── eda_ui.py                interactive data explorer
│   ├── studio_ui.py             the "own data" pages
│   └── ui.py                    shared parts of the ready-made pages
├── data/                        datasets (CSV), with extra ones in samples/
├── models/                      trained models and their metrics
├── tests/                       automated tests
├── docker/                      one Dockerfile for the API, one for the web app
├── docs/                        explanations and student lab sheet
├── .github/workflows/ci.yml     checks that run on every push
├── .streamlit/config.toml       web app theme
├── docker-compose.yml           starts both containers together
├── requirements.txt             packages to run the apps
├── requirements-dev.txt         extra packages to train and test
└── pyproject.toml               settings for pytest and ruff
```

## 1. Set up

You need [Python 3.11](https://www.python.org/downloads/) and [Git](https://git-scm.com/). [Docker Desktop](https://www.docker.com/products/docker-desktop/) is needed only for section 5.

A **virtual environment** is a private folder of packages, so this project cannot break your other projects.

**Windows (PowerShell)**

```powershell
cd mlops-lab
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again.

**macOS / Linux**

```bash
cd mlops-lab
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

The remaining commands are the same on every system unless shown otherwise.

## 2. Train the models

Trained models are already included, so you can skip this step the first time.

```bash
python -m mlops_lab.train_all
```

This prints the metrics and updates `models/`. To train only one model, use for example `python -m mlops_lab.train_regression`.

**MLflow** keeps a history of every training run. To compare runs, start it and open http://localhost:5000:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 3. Run locally

**Web app only** (uses the saved models), then open http://localhost:8501:

```bash
streamlit run Home.py
```

**API and web app together** need two terminals, both with the virtual environment active.

Terminal 1. Open http://localhost:8000/docs to try the API in the browser:

```bash
uvicorn api.main:app --reload
```

Terminal 2 on Windows (PowerShell):

```powershell
$env:API_URL = "http://localhost:8000"
streamlit run Home.py
```

Terminal 2 on macOS / Linux:

```bash
API_URL=http://localhost:8000 streamlit run Home.py
```

The sidebar shows where the predictions come from.

### API addresses

| Method | Address | Purpose |
|---|---|---|
| GET | `/health` | Is the service ready? |
| POST | `/predict/regression` | House price in USD |
| POST | `/predict/classification` | Benign or malignant, with probability |
| POST | `/predict/clustering` | Customer segment |
| GET | `/custom/{task}` | Which inputs does my own model expect? |
| POST | `/predict/custom/{task}` | Prediction from my own model |

Example request on Windows (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict/clustering -ContentType "application/json" -Body '{"annual_income": 100, "spending_score": 85}'
```

Example request on macOS / Linux:

```bash
curl -X POST http://localhost:8000/predict/clustering -H "Content-Type: application/json" -d '{"annual_income": 100, "spending_score": 85}'
```

Answer: `{"cluster":3,"segment":"High income, high spending"}`

## 4. Use your own data

**What the file needs**
- CSV or `.xlsx`, up to 50 MB, with column names in the first row and one example per row
- At least 30 rows. For classification, at least 10 rows for each class
- Regression: a numeric column to predict. Classification: a column with 2 to 20 classes. Clustering: at least 2 numeric columns

**What happens automatically**
- Missing numbers are filled with the median. Categories are converted to 0/1 columns. Numbers are scaled.
- Dates, row IDs and text with many different values are ignored. The EDA step tells you which columns and why.
- Tables above 20,000 rows are sampled, so that training stays fast.

Uploaded data is kept in memory while the page is open and is not saved to disk. Do not upload personal or confidential data to a public app.

**In the web app:** open one of the pages under "Use your own data" and choose **Upload my own file**.

**In the terminal** (also records the runs in MLflow and saves the model for the API):

```bash
python -m mlops_lab.train_custom regression data/samples/car_fuel_economy.csv --target mpg
python -m mlops_lab.train_custom classification data/samples/penguins.csv --target species
python -m mlops_lab.train_custom clustering data/samples/wine.csv
```

**Serve your own model with the API**
1. Train in the terminal, or press **Download the trained model** in the app and put the file in `models/`.
2. Restart the API. With Docker, run `docker compose up --build` again.
3. Open http://localhost:8000/custom/regression to see the inputs it expects.
4. Send them to `/predict/custom/regression`. The answer also contains warnings, for example when a value is outside the training range.

Only use `.joblib` files that you trust. Opening one can run code hidden inside it.

## 5. Run with Docker

**Docker** packs an app with everything it needs into an **image**. A running image is a **container**. It behaves the same on every computer.

Start Docker Desktop, then:

```bash
docker compose up --build
```

Open http://localhost:8501 (web app) and http://localhost:8000/docs (API). Stop with `Ctrl+C`, then run `docker compose down`.

## 6. Test

```bash
ruff check .
pytest
```

`ruff` checks code style. `pytest` checks training, the API, invalid inputs, messy files and every web page.

## 7. Deploy

### Step A: put the code on GitHub

Create an empty repository on GitHub, then:

```bash
git init -b main
git add .
git commit -m "MLOps lab project"
git remote add origin https://github.com/YOUR-USERNAME/mlops-lab.git
git push -u origin main
```

Open the **Actions** tab to watch the checks. **CI/CD** (continuous integration and delivery) means that every push is tested automatically and the app is then updated.

### Step B: deploy the web app to Streamlit Community Cloud

GitHub Pages cannot run Python, so the app runs on Streamlit's own service.

1. Sign in at https://share.streamlit.io with your GitHub account.
2. Choose **Create app** and select your repository and the `main` branch.
3. Set **Main file path** to `Home.py`.
4. In **Advanced settings**, choose **Python 3.11**.
5. Choose **Deploy**.

The app works at once with the saved models. Every later push to `main` updates it. Note that Streamlit does not wait for the GitHub Actions checks, so look at them before you push to `main`.

### Step C (optional): deploy the API to Render

1. Sign in at https://render.com and create a **Web Service** from your repository.
2. Choose **Docker** as the language.
3. Set the Dockerfile path to `./docker/Dockerfile.api` and the Docker build context to `.`
4. Set the health check path to `/health` and deploy.
5. In Streamlit Community Cloud, open the app's **Settings > Secrets** and add your API address:

   ```toml
   API_URL = "https://YOUR-SERVICE.onrender.com"
   ```

Free Render services sleep when idle, so the first prediction can take about a minute. The API has no login, so anyone with the address can use it. That is fine for a lab, but not for real data.

Screens on these websites can change. If a name differs, look for the closest match.

## Data sources

- **California Housing:** 1990 US census, from Pace and Barry (1997), *Sparse Spatial Autoregressions*. The copy in `data/` was made from the file in [ageron/handson-ml2](https://github.com/ageron/handson-ml2), with the columns converted to the scikit-learn names. In that file 207 bedroom counts are blank, which gives students a real missing-value problem. The scikit-learn version has no blanks, so results differ slightly.
- **Breast cancer:** Breast Cancer Wisconsin (Diagnostic), included in scikit-learn. We use 10 of the 30 measurements.
- **Car fuel economy** (Auto MPG) and **penguins** (Palmer Penguins): copies from [mwaskom/seaborn-data](https://github.com/mwaskom/seaborn-data).
- **Wine chemistry:** the wine recognition data from scikit-learn, without the class column.
- **Customers:** synthetic, generated by `mlops_lab/data.py` with a fixed seed.
