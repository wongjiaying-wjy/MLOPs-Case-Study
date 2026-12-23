# Code guide

What each file does, why it is needed and which MLOps stage it belongs to.

## Shared code: `mlops_lab/`

| File | What it does | Why it is needed | Stage |
|---|---|---|---|
| `config.py` | Stores paths, the random seed and the range of each input | One change updates training, API and web app | All |
| `data.py` | Loads housing and cancer data, generates customers | Training and web pages use exactly the same data | Data |
| `train_regression.py` | Compares two models and saves the better one | Makes training repeatable, unlike a notebook | Train, evaluate |
| `train_classification.py` | Same steps, with classification metrics | As above | Train, evaluate |
| `train_clustering.py` | Tries k = 2 to 10 and describes the clusters | Chooses k from evidence, not a guess | Train, evaluate |
| `train_all.py` | Runs the three training scripts | One command for everything | Train |
| `tracking.py` | Saves the model and metrics, logs runs to MLflow | You can always see which settings gave which score | Save, track |
| `schemas.py` | Defines what a valid input is | Bad data is stopped before it reaches a model | Serve |
| `predict.py` | Loads a model once and predicts | API and web app always give the same answer | Serve |
| `client.py` | Calls the API, or the local model if there is no API | The web app runs with or without the API | Serve, use |
| `ui.py` | Form, model comparison and what-if chart of the ready-made pages | Avoids repeating code on three pages | Use |
| `charts.py` | Draws every chart | All charts look the same and are easy to change | EDA, use |
| `eda_ui.py` | Five interactive views of a table | You must understand data before training on it | EDA |
| `__init__.py` | Marks the folder as a package, turns off MLflow usage reporting | Lets other files write `from mlops_lab import ...` | All |

### General projects (your own data)

| File | What it does | Why it is needed | Stage |
|---|---|---|---|
| `profiling.py` | Reads CSV or Excel, decides what each column is, lists data problems | Real files are messy | Data, EDA |
| `general.py` | Prepares any table, compares models, clusters, predicts | One engine for every dataset | Train, evaluate, serve |
| `studio_ui.py` | The steps Explore, Train and Predict | One set of functions serves three pages | Use |
| `train_custom.py` | The same training from the terminal, with MLflow | Repeatable runs, and a model file for the API | Train, track, save |

## API and web app

| File | What it does | Why it is needed | Stage |
|---|---|---|---|
| `api/main.py` | Connects web addresses to `predict.py` | Any program, in any language, can use the models | Serve |
| `Home.py` | Menu and home page | Starting point of the web app | Use |
| `views/*.py` | One page per project. `Home.py` lists them in the menu | People can use the models without code | Use |

## Quality, packaging and automation

| File | What it does | Why it is needed | Stage |
|---|---|---|---|
| `tests/conftest.py` | Prepares valid inputs and a temporary MLflow history | Tests do not change your real files | Test |
| `tests/test_training.py` | Trains on test data and checks minimum scores | A weak model cannot pass unnoticed | Test |
| `tests/test_api.py` | Sends correct and incorrect requests | Proves that errors are handled clearly | Test |
| `tests/test_general.py` | Uses messy files: gaps, dates, IDs, wrong formats | Students will upload files like these | Test |
| `tests/test_app.py` | Opens every page and EDA view, trains and predicts | Finds broken pages without a browser | Test |
| `docker/Dockerfile.api`, `Dockerfile.app` | Recipes for the two images | The app runs the same on every computer | Package |
| `docker-compose.yml` | Starts both containers and connects them | One command instead of several | Package |
| `.github/workflows/ci.yml` | Lints, tests, builds and starts the containers | Every push is checked automatically | Automate |
| `requirements.txt`, `requirements-dev.txt` | Lists of packages with fixed versions | Everyone gets the same behaviour | Package |
| `pyproject.toml` | Settings for pytest and ruff | Same checks on every computer | Test |

## What happens when you press Predict

1. The page collects the numbers from the form (`ui.py`).
2. `client.py` checks whether `API_URL` is set.
3. If it is set, the numbers go to `api/main.py`. If not, the next steps run inside the web app.
4. `schemas.py` checks every value. A wrong value stops here with a clear message.
5. `predict.py` puts the columns in the right order. The pipeline prepares the data and predicts.
6. The page shows the result and draws the chart.

## How the general projects work

The code cannot know your columns in advance, so `general.py` writes a description of them: name, type, range or list of choices. This description (`info`) is saved with the model. The web app uses it to draw the sliders, and the API uses it to check requests.

## Design choices to discuss in class

- **Every model is compared with a baseline.** The baseline ignores the features and always gives the same answer. A model that cannot beat it has learned nothing useful.
- **The model is chosen with cross-validation, not the test score.** If we chose with the test data, the final score would be too optimistic.
- **Preprocessing is inside the pipeline.** If the API prepared data differently from training, predictions would be wrong without any error message. This is called *training-serving skew*.
- **Models are stored in Git.** This is simple and works here because they total about 6 MB. Large projects use a model registry or cloud storage.
