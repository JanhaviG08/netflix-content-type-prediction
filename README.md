# Netflix Content Type Prediction Model

> **Independent academic project** created for the *Auspify Technologies Machine Learning Internship*.
> It is **not** an official Netflix product and is not affiliated with or endorsed by Netflix.

A complete, beginner-friendly machine learning project that predicts whether a Netflix title is a **Movie** or a **TV Show** from its metadata, compares several algorithms, and presents everything in an interactive **Streamlit** dashboard.

---

## Table of contents

1. [Project introduction](#1-project-introduction)
2. [Project objectives](#2-project-objectives)
3. [Features](#3-features)
4. [Dataset description](#4-dataset-description)
5. [Dataset column explanations](#5-dataset-column-explanations)
6. [Target variable and input features](#6-target-variable-and-input-features)
7. [Feature selection and data-leakage considerations](#7-feature-selection-and-data-leakage-considerations)
8. [Machine learning algorithms](#8-machine-learning-algorithms)
9. [Preprocessing methodology](#9-preprocessing-methodology)
10. [Model evaluation metrics](#10-model-evaluation-metrics)
11. [Model comparison methodology](#11-model-comparison-methodology)
12. [Project folder structure](#12-project-folder-structure)
13. [System requirements](#13-system-requirements)
14. [Recommended Python version](#14-recommended-python-version)
15. [Python installation (Windows)](#15-python-installation-windows)
16. [VS Code setup](#16-vs-code-setup)
17. [Download or clone the project](#17-download-or-clone-the-project)
18. [Place Dataset.csv in the correct folder](#18-place-datasetcsv-in-the-correct-folder)
19. [Create a virtual environment (Windows)](#19-create-a-virtual-environment-windows)
20. [Activate it in PowerShell](#20-activate-it-in-powershell)
21. [PowerShell execution-policy errors](#21-powershell-execution-policy-errors)
22. [Install dependencies](#22-install-dependencies)
23. [Preprocess the dataset](#23-preprocess-the-dataset)
24. [Train the models](#24-train-the-models)
25. [Run the automated tests](#25-run-the-automated-tests)
26. [Launch the Streamlit application](#26-launch-the-streamlit-application)
27. [Make a sample prediction](#27-make-a-sample-prediction)
28. [Troubleshooting](#28-troubleshooting)
29. [Deactivate the virtual environment](#29-deactivate-the-virtual-environment)
30. [GitHub upload instructions (for later)](#30-github-upload-instructions-for-later)
31. [Limitations and future improvements](#31-limitations-and-future-improvements)
32. [Results snapshot](#32-results-snapshot)
33. [Explaining the project in an interview](#33-explaining-the-project-in-an-interview)

---

## 1. Project introduction

Netflix lists thousands of titles. Each has descriptive metadata: director, country, release year, maturity rating, genres, the date it was added, and a duration. This project asks a simple question:

> *Given only this metadata, can a machine learning model tell whether a title is a Movie or a TV Show?*

The answer turns out to be more interesting than "yes". Some columns (duration such as `90 min` vs `2 Seasons`, and the genre labels such as `TV Dramas`) **practically contain the answer**. A big part of this project is detecting that, being honest about it, and measuring how good the model is **with and without** those shortcuts.

## 2. Project objectives

- Build a **binary classifier** (Movie vs TV Show) on the Netflix dataset.
- Demonstrate the full ML workflow: loading, cleaning, feature engineering, encoding, training, comparing models, evaluating, saving, predicting, visualising.
- Prevent **data leakage** (train-only fitting of every transformation, no target in the features).
- Compare experiments **with and without duration** (and, as an extra, without genre).
- Provide an interactive dashboard and an automated test-suite.

## 3. Features

- Reproducible preprocessing with a written report (`reports/preprocessing_report.md`).
- Five models compared: Dummy baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.
- Three experiments (A, B, C) that show how much leaked information inflates scores.
- Stratified train/test split, 5-fold cross-validation, fixed `random_state`.
- Metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, confusion matrices, classification reports.
- Explainability: native feature importance and permutation importance.
- Streamlit dashboard (dark theme) with five pages.
- Model saved with `joblib`; safe handling of unseen categories and invalid input.
- 51 automated `pytest` tests.

## 4. Dataset description

`data/Dataset.csv` is the Netflix titles dataset provided for the internship: **8,790 rows × 10 columns**. The file is **never modified** by the code; cleaned data is written to `data/processed/`.

Things discovered while inspecting it (all reproducible by running `python preprocessing.py`):

- Target classes: **6,126 Movies** and **2,664 TV Shows** (about 70 % / 30 %, i.e. imbalanced).
- Missing information is written as the text **`Not Given`** (about 2,588 directors and 287 countries) instead of empty cells. The code converts these placeholders to real missing values.
- 4 rows are exact duplicates of another row except for `show_id`; they are removed (and counted in the report).

## 5. Dataset column explanations

| Column | Meaning | Example |
|---|---|---|
| `show_id` | Unique row identifier | `s1` |
| `type` | **Target**: `Movie` or `TV Show` | `Movie` |
| `title` | Name of the title | `Dick Johnson Is Dead` |
| `director` | Director(s); `Not Given` when unknown | `Kirsten Johnson` |
| `country` | Country of production | `United States` |
| `date_added` | Date it was added to Netflix (M/D/YYYY) | `9/25/2021` |
| `release_year` | Year it was originally released | `2020` |
| `rating` | Maturity rating | `PG-13`, `TV-MA` |
| `duration` | Length: minutes for movies, seasons for shows | `90 min`, `2 Seasons` |
| `listed_in` | Comma separated genres / categories | `Dramas, International Movies` |

## 6. Target variable and input features

**Target:** `type` → encoded as `Movie = 0`, `TV Show = 1` (TV Show is the *positive* class for precision/recall/F1).

**Engineered input features** (created in `preprocessing.engineer_features`):

| Feature | Built from | Type |
|---|---|---|
| `director_primary` | first listed director | categorical |
| `director_count`, `has_director` | number of directors / is a director known | numeric |
| `country_primary`, `country_count` | first country / number of countries | categorical / numeric |
| `rating` | maturity rating | categorical |
| `release_year` | release year | numeric |
| `year_added`, `month_added`, `added_lag_years` | parsed `date_added` (and years between release and being added) | numeric |
| `listed_in` | genres | multi-label text (multi-hot) |
| `duration_minutes`, `duration_seasons` | parsed `duration` | numeric |

## 7. Feature selection and data-leakage considerations

**Never used as inputs**

| Column | Why |
|---|---|
| `type` | It is the target. |
| `show_id` | Just an identifier. |
| `title` | Almost every title is unique (high cardinality) → the model could only memorise it. |
| raw `director` | 4,500+ unique values; reduced to *primary director* (rare names grouped into an "infrequent" bucket), plus counts. |

**Leakage investigation** (numbers produced by the code, see `reports/leakage_report.json`):

1. **Duration** – `"… min"` ⇒ Movie and `"… Season(s)"` ⇒ TV Show is right for **100 %** of rows. It is a direct proxy for the target.
2. **Genre (`listed_in`)** – every one of the 42 genre labels appears in **only one** class (e.g. `TV Dramas`, `Anime Series` ⇒ TV Show; `Dramas`, `Comedies`, `International Movies` ⇒ Movie). A simple genre lookup is also right for **100 %** of rows. *This was not mentioned in the task description, so we added an extra experiment (C).*
3. **Missing director** – a director is missing for only 2.8 % of Movies but 90.6 % of TV Shows. This is a *data-collection artefact* that models can exploit.

**Experiments**

| ID | Name | Uses duration | Uses genre |
|---|---|---|---|
| **A** | Metadata without duration | No | Yes |
| **B** | Metadata with duration | **Yes** | Yes |
| **C** *(extra)* | Strict metadata | No | **No** |

- A vs B shows what duration adds (it makes an already easy task trivial).
- C is the most honest estimate of what "plain" metadata can do.

> Take-away for interviews: very high accuracy does not automatically mean a good model – first ask *"is the answer hidden in the inputs?"*

## 8. Machine learning algorithms

| Model | One-line idea | Settings |
|---|---|---|
| **Dummy (baseline)** | Always predicts the most common class. The score to beat. | `most_frequent` |
| **Logistic Regression** | A weighted sum of features turned into a probability. Simple and fast. | `max_iter=1000` |
| **Decision Tree** | A flow-chart of yes/no questions. Easy to read. | `max_depth=8`, `min_samples_leaf=5` |
| **Random Forest** | Many randomised trees voting together. Robust. | 200 trees, `min_samples_leaf=2` |
| **Gradient Boosting** | Trees added one by one, each fixing the previous errors. | 100 trees |

No heavy hyper-parameter tuning is done on purpose (it keeps training short and the project easy to explain).

## 9. Preprocessing methodology

1. **Load** the CSV as text so we decide what is "missing".
2. **Normalise text**: trim/collapse spaces; `Not Given`, `Unknown`, `N/A`, empty strings … → real missing values (`NaN`). Nothing is invented.
3. **Validate the target**: keep only `Movie` / `TV Show` (invalid rows would be removed *and reported*; none exist in this file).
4. **Duplicates**: rows identical in every column except `show_id` are removed (4 rows). Rows that only share *features* are **kept** (many different movies legitimately have identical metadata).
5. **Feature engineering**: dates → year/month/lag; duration → numbers; directors/countries → primary value + count; genres → list.
6. **Split first, learn later**: a stratified 80/20 split (`random_state=42`) is made once.
7. **scikit-learn `ColumnTransformer` inside a `Pipeline`** (fitted on training data only):
   - categorical → `SimpleImputer("Unknown")` → `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)`
   - numeric → `SimpleImputer(median, add_indicator=True)` → `StandardScaler`
   - genres → `CountVectorizer(binary=True)` with a comma tokenizer (a *multi-hot* encoding; unseen genres are ignored)
8. Because everything is one `Pipeline`, cross-validation re-fits the preprocessing inside each fold – **no leakage**.

## 10. Model evaluation metrics

Explained simply (positive class = **TV Show**):

| Metric | Plain-English meaning |
|---|---|
| **Accuracy** | Out of all titles, how many were classified correctly? (Misleading with 70/30 classes.) |
| **Precision** | When the model says "TV Show", how often is it right? |
| **Recall** | Of all real TV Shows, how many did the model find? |
| **F1-score** | One number balancing precision and recall. |
| **F1 (macro)** | F1 of Movies and F1 of TV Shows averaged equally – fair for imbalanced data. |
| **ROC-AUC** | Chance that a random TV Show gets a higher "TV Show" probability than a random Movie. 0.5 = guessing, 1.0 = perfect. |
| **Confusion matrix** | 2×2 table of correct and wrong predictions per class. |
| **Classification report** | Precision/recall/F1/support for each class. |

## 11. Model comparison methodology

- All models use the **same** stratified split and the same preprocessing code.
- Each model is **cross-validated (5-fold) on the training data**; then fitted on the full training set and scored once on the untouched **test set**.
- The **best model** is the one with the highest **cross-validated macro F1** (training data only). Ties → lower fold-to-fold variation, then the simpler model. The test set is *not* used for choosing, so it stays an honest final exam. The Dummy baseline is never selected.
- Every number shown comes from actually running the code (nothing is hard-coded).

## 12. Project folder structure

```text
netflix-content-type-prediction/
├── app.py                 # Streamlit dashboard entry point
├── config.py              # paths, seeds, feature groups, experiments
├── preprocessing.py       # loading, cleaning, feature engineering, ColumnTransformer
├── train.py               # model registry, cross-validation, training, saving
├── predict.py             # validation + prediction for new inputs (also a CLI)
├── evaluation.py          # metrics, importance, leakage analysis, plots
├── model_io.py            # save / load model files (joblib)
├── data/
│   ├── Dataset.csv        # ORIGINAL dataset (never modified)
│   └── processed/         # netflix_clean.csv (generated)
├── models/                # best_model_A/B/C.joblib, best_model.joblib (generated)
├── reports/               # results_*.json, comparison CSVs, figures/ (generated)
├── ui/                    # Streamlit pages: home, explorer, training, playground, insights
├── tests/                 # pytest tests
├── .streamlit/config.toml # dark theme
├── requirements.txt
├── pytest.ini
├── .gitignore
├── .env.example
└── README.md
```

## 13. System requirements

- Windows 11 (macOS and Linux also work), ~1 GB free disk space, 4 GB RAM or more.
- Internet connection once, to install the packages.
- Python 3.10 or newer (see next section).
- No GPU, API key or account is needed.

## 14. Recommended Python version

**Python 3.11 or 3.12** (the project was developed and verified with Python 3.12). Python 3.10+ should work. Check yours with:

```powershell
python --version
```

## 15. Python installation (Windows)

1. Download Python from <https://www.python.org/downloads/windows/>.
2. Run the installer and **tick "Add python.exe to PATH"** on the first screen, then click *Install Now*.
3. Open a **new** PowerShell window and check:

```powershell
python --version
pip --version
```

> If `python` opens the Microsoft Store, try `py --version` and use `py` instead of `python` in all commands below, or turn off the "App execution aliases" for Python in *Windows Settings → Apps → Advanced app settings*.

## 16. VS Code setup

1. Install VS Code from <https://code.visualstudio.com/>.
2. Open VS Code → *Extensions* (Ctrl+Shift+X) → install **Python** (by Microsoft).
3. *File → Open Folder…* and choose the `netflix-content-type-prediction` folder.
4. Open a terminal: *Terminal → New Terminal* (it should say **PowerShell**).
5. After creating the virtual environment (step 19) press **Ctrl+Shift+P** → *Python: Select Interpreter* → choose the one inside `.venv`.

## 17. Download or clone the project

**Option A – ZIP:** extract `netflix-content-type-prediction.zip` (right-click → *Extract All…*) to a simple path such as `C:\Projects\netflix-content-type-prediction`. Avoid paths with unusual characters.

**Option B – Git clone (after it is on GitHub):**

```powershell
git clone <your-repository-url>
cd netflix-content-type-prediction
```

Then in PowerShell move into the folder:

```powershell
cd C:\Projects\netflix-content-type-prediction
```

## 18. Place Dataset.csv in the correct folder

The file must be at **`data\Dataset.csv`** (it is already included in the ZIP). Check with:

```powershell
dir data
```

*(macOS/Linux: `ls data`)*. If you use another copy, place it in `data\` and keep the name `Dataset.csv`.

## 19. Create a virtual environment (Windows)

A virtual environment keeps this project's packages separate from the rest of your computer.

```powershell
python -m venv .venv
```

macOS/Linux: `python3 -m venv .venv`

## 20. Activate it in PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

You should now see `(.venv)` at the start of the prompt.
macOS/Linux: `source .venv/bin/activate`
Windows Command Prompt (cmd): `.venv\Scripts\activate.bat`

## 21. PowerShell execution-policy errors

If you see *"running scripts is disabled on this system"*, allow scripts **for the current user only**:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Answer `Y`, then run the activate command again. If you prefer not to change anything permanently, allow it just for the current window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 22. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Packages: numpy, pandas, scikit-learn, joblib, matplotlib, streamlit, pytest.

## 23. Preprocess the dataset

```powershell
python preprocessing.py
```

Creates `data\processed\netflix_clean.csv`, `reports\preprocessing_report.md/.json` and `reports\leakage_report.json`, and prints a summary including the leakage findings. (`train.py` also works without this step; it prepares the data itself.)

## 24. Train the models

```powershell
python train.py
```

Takes roughly 1 minute on a normal laptop. It trains all 5 models for experiments A, B and C, prints the comparison table, and saves:

- `models\best_model_A.joblib`, `best_model_B.joblib`, `best_model_C.joblib` and `best_model.joblib` (= best of experiment A)
- `reports\results_*.json`, `model_comparison.csv`, `evaluation_summary.md`, importance CSVs
- `reports\figures\*.png` (accuracy, precision/recall/F1, ROC, confusion matrices)

Useful options:

```powershell
python train.py --quick                      # smaller ensembles + 3-fold CV (about 15 s)
python train.py --experiments C              # only the strict experiment
python train.py --experiments A B --cv-folds 3
```

## 25. Run the automated tests

```powershell
python -m pytest -q
```

The suite covers dataset loading, target validation, missing values, feature selection, the preprocessing pipeline, encoding, the train/test split, training, evaluation metrics, saving/loading, prediction output, unseen categories, invalid input and a headless smoke test of every Streamlit page. (The Streamlit smoke tests are skipped automatically if you have not run `python train.py` yet.)

## 26. Launch the Streamlit application

```powershell
streamlit run app.py
```

If the `streamlit` command is not found, use: `python -m streamlit run app.py`. A browser tab opens at <http://localhost:8501>. Press **Ctrl+C** in the terminal to stop the app.

Pages:

| Page | What you can do |
|---|---|
| **Home Dashboard** | dataset size, class counts and distribution, missing-value summary, model overview |
| **Data Explorer** | preview, search, filters, target distribution, missing values, statistics |
| **Model Training & Comparison** | choose models, train, compare metrics/charts/confusion matrices; results are kept while you navigate |
| **Prediction Playground** | enter metadata, get Movie/TV Show + probabilities; ready-made examples |
| **Model Insights** | confusion matrix, classification report, feature importance, duration-impact analysis, limitations |

## 27. Make a sample prediction

**In the app:** open *Prediction Playground* → click an example button (e.g. *"TV-like: UK crime series, 3 seasons"*) → press **Predict**. Choose **Model C** to see the harder, more honest task. Probabilities are *estimates*, not guarantees.

**From the command line:**

```powershell
python predict.py --experiment A --country India --year 2019 --rating TV-14 --genre "Dramas, International Movies"
python predict.py --experiment B --country Japan --year 2020 --genre "Anime Series" --duration "2 Seasons"
python predict.py --experiment C --country "United Kingdom" --year 2018 --rating TV-MA
```

**From Python:**

```python
from predict import load_experiment_model, predict_one
artifact = load_experiment_model("C")
print(predict_one({"country": "India", "release_year": 2019, "rating": "TV-14"}, artifact))
```

## 28. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Re-install Python with *Add to PATH* ticked, or use `py`. Open a **new** terminal. |
| *Running scripts is disabled* | See [section 21](#21-powershell-execution-policy-errors). |
| `ModuleNotFoundError: No module named 'sklearn'` (or `streamlit`, `pandas`…) | The virtual environment is not active. Run the activate command, then `pip install -r requirements.txt`. |
| `FileNotFoundError: Dataset not found` | Put `Dataset.csv` in the `data` folder (exact name). Run commands from the project's root folder. |
| `ModelLoadError … Train the models first` / app says no saved results | Run `python train.py`. |
| Model file cannot be loaded after upgrading scikit-learn | Re-run `python train.py` to re-create the model files. |
| `streamlit` not recognised | `python -m streamlit run app.py` |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| `ModuleNotFoundError: No module named 'config'` | You are not in the project root folder. `cd` into it first. |
| `UnicodeDecodeError` when opening the CSV | Make sure `Dataset.csv` is the original UTF-8 file (do not re-save it from Excel). |
| Tests are *skipped* | The 2 app smoke tests need `python train.py` to be run first. |
| Slow training | Use `python train.py --quick`. |

## 29. Deactivate the virtual environment

```powershell
deactivate
```

## 30. GitHub upload instructions (for later)

> Not done yet on purpose. Do this after all four internship projects are verified.

1. Create an empty repository on <https://github.com> (no README, no .gitignore).
2. In the project folder:

```powershell
git init
git add .
git status
git commit -m "Netflix Content Type Prediction - internship project"
git branch -M main
git remote add origin https://github.com/<your-username>/<repository-name>.git
git push -u origin main
```

3. `.gitignore` already excludes `.venv`, caches, secrets (`.env`), and the *generated* files (`models/*.joblib`, `reports/*`, processed data), so anyone cloning the repository regenerates them with `python train.py`. `data/Dataset.csv` **is** committed. Check you are allowed to publish the dataset before making the repository public.
4. There are no API keys or secrets in this project. Never commit a real `.env` file.

## 31. Limitations and future improvements

**Limitations**

- Genre labels and duration leak the target; Models A and B are therefore *very* accurate for a trivial reason. Model C is the realistic benchmark.
- Missing director is itself a strong signal in this dataset (artefact of how the data was collected).
- Single snapshot of the catalogue; other regions/time periods could differ.
- Only the first director/country is used as a category; the rest contribute through counts.
- Probabilities are not calibrated; the test set is 1,758 rows, so tiny differences between models are not meaningful.
- No hyper-parameter tuning by design.

**Future improvements**

- Add text features from a description column (the dataset has none).
- Probability calibration and confidence intervals.
- Hyper-parameter search (`GridSearchCV`/`RandomizedSearchCV`).
- SHAP explanations; batch CSV prediction page.
- Docker image / Streamlit Community Cloud deployment, CI with GitHub Actions.

## 32. Results snapshot

These numbers were produced by running `python train.py` (full run; Python 3.12, scikit-learn 1.10.0, pandas 3.1.2, `random_state=42`, 80/20 stratified split: 7,028 train / 1,758 test rows). **Your run regenerates them** in `reports/evaluation_summary.md`; small differences are possible with other library versions. The best model of each experiment (by cross-validated macro-F1, training data only) is marked with ★.

| Experiment | Model | Accuracy | Precision | Recall | F1 | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|---|---|
| A: no duration | Dummy (baseline) | 0.6968 | 0.0000 | 0.0000 | 0.0000 | 0.4107 | 0.5000 |
| A: no duration | Logistic Regression ★ | 0.9983 | 1.0000 | 0.9944 | 0.9972 | 0.9980 | 1.0000 |
| A: no duration | Decision Tree | 0.9972 | 1.0000 | 0.9906 | 0.9953 | 0.9966 | 0.9962 |
| A: no duration | Random Forest | 0.9954 | 1.0000 | 0.9850 | 0.9924 | 0.9946 | 1.0000 |
| A: no duration | Gradient Boosting | 0.9972 | 1.0000 | 0.9906 | 0.9953 | 0.9966 | 0.9999 |
| B: with duration | Dummy (baseline) | 0.6968 | 0.0000 | 0.0000 | 0.0000 | 0.4107 | 0.5000 |
| B: with duration | Logistic Regression ★ | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| B: with duration | Decision Tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| B: with duration | Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| B: with duration | Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| C: strict (no duration, no genre) | Dummy (baseline) | 0.6968 | 0.0000 | 0.0000 | 0.0000 | 0.4107 | 0.5000 |
| C: strict (no duration, no genre) | Logistic Regression | 0.9488 | 0.9284 | 0.9006 | 0.9143 | 0.9389 | 0.9695 |
| C: strict (no duration, no genre) | Decision Tree | 0.9471 | 0.9215 | 0.9024 | 0.9118 | 0.9370 | 0.9555 |
| C: strict (no duration, no genre) | Random Forest ★ | 0.9482 | 0.9300 | 0.8968 | 0.9131 | 0.9381 | 0.9690 |
| C: strict (no duration, no genre) | Gradient Boosting | 0.9499 | 0.9287 | 0.9043 | 0.9163 | 0.9403 | 0.9706 |

How to read it:

- The Dummy baseline reaches ~0.70 accuracy but **0 recall** for TV Shows – this is why accuracy alone is not enough.
- **A and B** are near-perfect because genre labels (and, in B, duration) give the answer away.
- **C** (no genre, no duration) is the realistic result; it is driven mostly by whether a director is listed.

## 33. Explaining the project in an interview

A 60-second story you can tell:

1. *"I built a classifier for Netflix Movie vs TV Show using metadata."*
2. *"I cleaned the placeholders, removed 4 duplicates, engineered date/duration/director features, and used a ColumnTransformer inside a Pipeline so everything is fitted on training data only."*
3. *"I noticed duration, and also the genre labels, are near-perfect proxies for the target, so I ran three experiments: without duration, with duration, and a strict one without either."*
4. *"I compared five models using cross-validation on the training set, chose the best by macro-F1, and only then looked at the test set."*
5. *"The strict model still reaches about 0.95 accuracy, mostly because TV Shows rarely list a director – a dataset artefact, which I documented as a limitation."*

Likely questions: *Why macro-F1? Why not use `title`? What is data leakage? Why fit the scaler on train only? What does `handle_unknown="ignore"` / infrequent bucket do? Why is Dummy useful?* – the answers are all in sections 7–11.
