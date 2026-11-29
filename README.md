# Lab 5: Workflow orchestration with Apache Airflow

For this lab I chose the Airflow lab from the course repo
([Labs/Airflow_Labs/Lab_1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Airflow_Labs/Lab_1)).
The original is one DAG with four tasks in a row that clusters credit-card customers with K-Means. I rebuilt it as
a small MLOps pipeline on Airflow 3.4.0 that groups online-shop visits into segments. A training DAG checks the
data, trains several models in parallel and waits for a person to approve the best one. A scoring DAG then runs by
itself whenever a new model is approved, and a Streamlit dashboard shows the results.

![The training DAG after a run](docs/screenshots/training-graph.png)

## What I changed

### The DAGs (the lab's core concept)

| | Original lab | My version |
|---|---|---|
| DAGs | One DAG, 4 tasks in a row, manual runs only | Two DAGs linked by an Airflow Asset: training runs weekly or on demand, and scoring runs by itself after a new model is approved |
| Passing data | Whole DataFrames pickled into XCom | Each run saves its files to `artifacts/runs/<run_id>/`, and XCom only carries small results |
| Data checks | None | 10 checks. Bad data goes down a separate branch that stops the run |
| Training | One task loops over k = 1 to 49 | One task per model (K-Means and Gaussian Mixture, k = 4 to 8), created during the run from the trigger-form settings (dynamic task mapping) and trained in parallel |
| Choosing the model | Saves the last model from the loop | Keeps the best one only if it beats the current model and a person approves it in the Airflow UI |
| Settings | Hard-coded | A trigger form (Params) |
| Failures | No retries or time limits | Retries, a time limit per task, and one run at a time |

The Airflow features this uses: branching (`@task.branch`) with trigger rules, task groups, dynamic task mapping,
Params, the human-in-the-loop `ApprovalOperator`, and Assets.

I also fixed bugs in the original. It saved the k = 49 model instead of the one the elbow method picked, it
predicted on unscaled test data, and its README pointed to an Airflow 2 setup that can't run the DAG. The original
files are kept unchanged in `original_lab/`.

### Dataset, model and dashboard

- **Dataset:** [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
  from UCI, with 12,330 visits to an online store. Feb–Oct visits are used for training, and Nov–Dec visits play
  the new data that the scoring DAG handles. Whether a visit ended in a purchase is only used to describe the
  segments, not for training.
- **Model:** a scikit-learn Pipeline (log transform, scaling, then K-Means or Gaussian Mixture). The winner is
  chosen by silhouette score. With the default settings it's K-Means with 5 segments, and one segment holds the
  visitors who are about to buy (about 65% of them do).
- **Dashboard:** a Streamlit app with three tabs. The first compares the segments in training and in Nov–Dec, the
  second puts a visit you describe into a segment, and the third shows the model search and every run's outcome.

### Other changes

- A Docker setup based on the official Airflow 3.4.0 compose file. It uses LocalExecutor (no Redis or Celery
  worker, so it needs less memory) and a pinned image built from `Dockerfile`.
- The DAG files import pandas and scikit-learn only inside the tasks, so Airflow parses them much faster.
- Models are saved with Python's `pickle`. Airflow loads `dill`, which changes how `joblib` saves models, and the
  dashboard couldn't load them.
- 23 pytest tests, including checks that both DAGs load and are wired correctly.

## How it works

```mermaid
flowchart LR
    subgraph T[Training DAG]
        V[validate_data] --> C{check_data}
        C -- bad data --> Q[quarantine_batch]
        C -- ok --> P[prepare_training_data] --> PC[plan_candidates] --> M["train_candidate x10<br/>(in parallel)"] --> B[select_best] --> G{check_gate}
        G -- better model --> A[approve_model] --> PR[promote_model] --> W[write_run_summary]
        G -- not better --> K[keep_champion] --> W
    end
    subgraph SC[Scoring DAG]
        PV[pick_model_version] --> S[score_sessions]
        L[load_new_sessions] --> S
        S --> SU[summarize_segments]
    end
    PR -- updates the Asset --> PV
    SU --> D[Dashboard]
```

```
dags/                 the two DAGs, plus shopper_segments/ with the code the tasks call
dashboard/            the Streamlit app
data/                 the dataset (data/README.md has its details)
tests/                pytest tests
original_lab/         the original lab, unchanged
docker-compose.yaml   Postgres, Airflow and the dashboard
```

## What you need

| Tool | Version I used |
|---|---|
| Docker Desktop | Docker 29.8.2, Docker Compose v5.6.0 (Compose v2.14 or newer is enough) |
| Git | any recent version |

- Install Docker Desktop (https://docs.docker.com/get-started/get-docker/) and start it. Give it at least 4 GB of
  memory under **Settings → Resources** (I used 5 GB on an 8 GB MacBook Pro M2), and keep about 10 GB of disk free.
- Install Git (https://git-scm.com/downloads).
- On Windows, run the commands in Git Bash or WSL.

You don't need Python on your machine. Everything runs in containers: Airflow 3.4.0 (Python 3.13), Postgres 16
and the dashboard. The Python packages are pinned in `requirements.txt` and `dashboard/requirements.txt`. Ports
8080 (Airflow) and 8501 (dashboard) need to be free.

## Setup

```bash
git clone https://github.com/KD7789/mlops-lab5-kpd.git
cd mlops-lab5-kpd
bash setup.sh
docker compose up -d --build
```

`setup.sh` creates a `.env` file and the output folders. The first `docker compose up` downloads and builds the
images, so it takes a few minutes. Then check:

```bash
docker compose ps -a --format 'table {{.Service}}\t{{.Status}}'
```

All services should be `healthy`, except `airflow-init`, which shows `Exited (0)` because it only sets things up.
If one still says `health: starting`, wait a minute and check again.

## Run it

### Step 1: Run the tests

```bash
docker compose run --rm airflow-cli python -m pytest -q tests
```

You should see `23 passed`.

### Step 2: Start a training run

Open http://localhost:8080 and sign in with `airflow` / `airflow`. Under **Dags**, switch on **Shopper segments:
training** with its toggle (**Shopper segments: scoring** is already on). A run starts right away, because the DAG
runs weekly and Airflow catches up on the most recent week, so you don't need to click Trigger.

Open the training DAG and choose the Graph view. The 10 candidate models train in parallel inside `model_search`.
After a minute or two, the run stops at `approve_model` and waits for you.

### Step 3: Approve the model

Click `approve_model` (inside the `promotion` group), open the **Required Actions** tab, look over the scores and
the segment table, and click **Approve**.

![The approval form](docs/screenshots/approval-form.png)

The model becomes champion v1 and the run turns green.

### Step 4: Watch scoring start by itself

Within a minute, **Shopper segments: scoring** has a run that you didn't start. Approving the model updated an
Airflow Asset, and the scoring DAG runs whenever that Asset changes. The **Assets** page shows the link.

![The champion Asset](docs/screenshots/assets.png)

### Step 5: Open the dashboard

Go to http://localhost:8501. The **Segments** tab shows the 5 segments and the 4,688 Nov–Dec visits that were
scored. In **Score a session**, set **Page value** to 30 and click **Find the segment**: the visit lands in Segment 4, the
"about to buy" segment.

![The dashboard](docs/screenshots/dashboard-segments.png)

### Step 6 (optional): Try the other paths

- **Rerun:** click **Trigger** on the training DAG and keep the defaults in the form. The new model is the same as
  the champion, so it's kept without asking you, and scoring doesn't run.
- **Bad data:** make a small file and run with it:

  ```bash
  head -501 data/online_shoppers_intention.csv > data/bad_sessions.csv
  docker compose exec airflow-scheduler airflow dags trigger shopper_segments_training --conf '{"source_file": "bad_sessions.csv"}'
  ```

  The data check fails, so the run stops at `quarantine_batch` and turns red on purpose. Delete the file afterwards
  with `rm data/bad_sessions.csv`.
- **Saying no:** click **Trigger** and set **Smallest k** to 2. A 3-segment model scores higher, so it asks for
  approval. Click **Reject**, and the current champion stays.

The dashboard's last tab lists every run and how it ended.

## What a successful run looks like

- The tests end with `23 passed`.
- The training run picks K-Means with 5 segments, and it becomes champion v1 after you approve it.
- The scoring DAG then runs by itself, and the dashboard shows the segments.

Two things look odd but are normal: `airflow-init` stops after setting things up (`Exited (0)`), and pink tasks in
the Graph were skipped because they're on the branch that wasn't taken.

## Settings

The trigger form lets you change the smallest and largest k (4 to 8 by default), the algorithms (both by default),
the minimum silhouette score (0.25), and the data file.

## Stopping and starting over

`docker compose down` stops everything, and `docker compose up -d` starts it again where you left off. To start
from scratch:

```bash
docker compose down -v
rm -rf artifacts logs
bash setup.sh
docker compose up -d
```

## Troubleshooting

- **Containers keep restarting:** give Docker more memory (at least 4 GB).
- **Port 8080 or 8501 is in use:** stop whatever is using it, or change the port in `docker-compose.yaml`.
- **A DAG doesn't appear:** wait 30 seconds. To see errors, run
  `docker compose exec airflow-scheduler airflow dags list-import-errors`.
- **Scoring didn't run:** it only runs after a model is approved.

## Data source and license

Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5F88Q (CC BY 4.0)
