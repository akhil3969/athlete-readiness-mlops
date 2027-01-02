# Athlete Readiness MLOps

This project predicts how ready a football player will be tomorrow, on a scale of 1 to 10, using today's sleep, soreness, stress, mood and training load.

A coach could use it to plan an easier session before a player gets too tired.

## Data

The data comes from 50 football players, recorded in 2020 and 2021.

SoccerMon (Midoglu et al., 2024), CC BY 4.0.
Project idea based on an EPITA team project.

In this data, higher scores appear to mean better, even for soreness, fatigue and stress.

## Results

The models learn from 11,997 days before 1 September 2021. They are tested on 2,493 later days. Lower is better.

| Model | MAE | RMSE |
|---|---|---|
| Gradient boosting (saved model) | 0.772 | 1.104 |
| Baseline: tomorrow = today | 0.792 | 1.289 |
| Random forest | 0.794 | 1.130 |

MAE is the average mistake in points. RMSE punishes big mistakes more.

What this means:

- Gradient boosting has the lowest error, but its MAE is only 0.02 better than the baseline. Its RMSE is clearly lower, so it makes fewer big mistakes.
- The random forest has a lower RMSE than the baseline, but not a lower MAE.
- The model settings were chosen on June to August 2021, inside the training data. The final model was chosen by its test score, so that score may be a little too good.

## Setup

You need Python 3.12. Docker is only needed to save predictions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare the data and train the model:

```bash
python scripts/check_data.py
python scripts/build_features.py
python scripts/split_data.py
python scripts/save_model.py
```

The cleaned data is already in this repository. `scripts/clean_data.py` is only needed to build it again from the SoccerMon files.

## Run

Optional: start a database. Copy the example settings and change the password in `.env` first.

```bash
cp .env.example .env
docker run -d --name readiness-db --env-file .env -p 127.0.0.1:5432:5432 postgres:16
```

Start the API (documentation page: http://localhost:8000/docs):

```bash
uvicorn api.main:app
```

Start the dashboard in a second terminal:

```bash
source .venv/bin/activate
streamlit run dashboard/Predict.py
```

Without a database the API still predicts, and answers `"saved": false`.

## Files

- `scripts/`: prepare the data, then train and compare the models
- `api/`: prediction API, database and reasons for low scores
- `dashboard/`: prediction page and player trend page
- `models/model_info.json`: inputs and scores of the saved model

## Status

Done: data checks, features, three compared models, prediction API, PostgreSQL, two dashboard pages, and reasons for low predictions (below 5).

Not done yet: automatic tests, running everything together with Docker, and monitoring. The API has no login, so it is only for local use.
