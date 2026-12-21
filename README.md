# Steam Game Revenue Forecast API

**Assignment 2: Deploying a Machine Learning Model**
Enterprise Data Science & Machine Learning in Production, McGill MMA
Jake Eagles

This project deploys my Assignment 1 regression model as a web service. You send it 13 facts a publisher knows in launch week (genre, price, critic score, wishlists, trailer views and so on), and it returns a forecast of the game's **lifetime revenue**, with a typical range around it.

- **Model:** tuned Ridge regression on log revenue (alpha = 10), unchanged from A1
- **Test performance (from A1):** RMSE 0.678 on log revenue, R² 0.835, 68% of games predicted within a factor of 2
- **Deployment:** FastAPI, run locally or in the cloud on Microsoft Azure App Service (bonus)
- **Live URL:** https://steam-revenue-api-jake-bzc6btbugjb6c3b3.westus3-01.azurewebsites.net/docs (health check: `/health`; an API key is needed for `/predict`)

---

## Project structure

```
steam-revenue-api/
├── app/
│   ├── features.py         # the 13 input features + prepare() from A1
│   ├── schemas.py          # input validation rules and response format
│   ├── model_service.py    # loads the model once, makes predictions, range warnings
│   └── main.py             # FastAPI app: endpoints, API key, error handling
├── models/
│   ├── steam_revenue_ridge_model.pkl   # saved model (raw inputs -> log revenue)
│   └── model_metadata.json            # metrics, alpha, training ranges, versions
├── data/steam_game_hits.csv            # A1 dataset (used by train.py)
├── notebooks/deployment_walkthrough.ipynb   # step-by-step walkthrough with outputs
├── tests/test_api.py       # 38 automated tests
├── train.py                # rebuilds the A1 model and saves it
├── client_example.py       # example client with timeout + retries
├── sample_request.json     # example input (used by the deploy script and curl examples)
├── requirements.txt
├── deploy_azure.sh         # alternative one-command deployment to Azure App Service
└── .github/workflows/      # GitHub Actions workflow Azure added for continuous deployment
```

---

## Running it locally

You need **Python 3.11 or newer** (I used 3.13). From the project folder:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

**Mac / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/docs** in a browser. That page lists every endpoint. Click **POST /predict → Try it out → Execute** to run the model on the built-in example, or edit the JSON to try your own game.

The saved model is already in `models/`, so you don't need to retrain. If you want to rebuild it from the data, run `python train.py` (it takes a few seconds and reproduces the A1 numbers).

---

## Endpoints

| Endpoint | Method | What it does |
|---|---|---|
| `/` | GET | Welcome message and list of endpoints |
| `/health` | GET | Service status and whether the model is loaded |
| `/model-info` | GET | Model version, test metrics, expected features, genres, training ranges |
| `/predict` | POST | Forecast for one game |
| `/predict/batch` | POST | Forecast for 1 to 100 games (`{"games": [ ... ]}`) |
| `/docs` | GET | Interactive documentation where you can try the API |

### Input (13 fields, all required)

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| `genre` | text | Action, Adventure, Horror, Platformer, Puzzle, RPG, Racing, Shooter, Simulation, Sports, Strategy, Survival (any capitalization) | Main genre |
| `is_indie` | true/false | | Indie developer |
| `has_multiplayer` | true/false | | Has multiplayer |
| `early_access` | true/false | | Launched in Early Access |
| `controller_support` | true/false | | Supports controllers |
| `release_year` | integer | 2003 to 2030 | Release year |
| `team_size` | integer | 1 to 5,000 | Number of developers |
| `price_usd` | number | 0 to 200 | Launch price (0 = free-to-play) |
| `languages_supported` | integer | 1 to 50 | Number of languages |
| `file_size_gb` | number | above 0, up to 1,000 | Install size in GB |
| `metacritic_score` | integer | 0 to 100 | Critic score at launch |
| `wishlists_k` | number | 0 to 100,000 | Wishlists before launch, in thousands |
| `trailer_views_k` | number | 0 to 10,000,000 | Trailer views, in thousands |

`steam_positive_pct` and `dlc_count` are **not** accepted. They're only known after players buy the game, so using them would be the data leakage I avoided in A1.

### Output

| Field | Meaning |
|---|---|
| `predicted_revenue_usd_millions` | Point forecast of lifetime revenue, in millions |
| `predicted_revenue_usd` | Same forecast in dollars |
| `typical_range` | Forecast divided and multiplied by e^0.678 ≈ 1.97 (0.678 is the test RMSE on log revenue). About 2 in 3 games land in this range |
| `log_revenue` | Raw model output, log(revenue in millions) |
| `warnings` | Inputs that are valid but outside the training data, where the forecast is an extrapolation |
| `model_version` | Version of the deployed model |

---

## Sample input and output

The easiest way is the example client (with the server running):

```bash
python client_example.py
```

**Input:** a small indie survival game in early access

```json
{
  "genre": "Survival",
  "is_indie": true,
  "has_multiplayer": true,
  "early_access": true,
  "controller_support": false,
  "release_year": 2024,
  "team_size": 8,
  "price_usd": 19.99,
  "languages_supported": 6,
  "file_size_gb": 6.5,
  "metacritic_score": 78,
  "wishlists_k": 35.0,
  "trailer_views_k": 120.0
}
```

**Output:**

```json
{
  "predicted_revenue_usd_millions": 11.0191,
  "predicted_revenue_usd": 11019082.89,
  "typical_range": {
    "low_usd_millions": 5.5942,
    "high_usd_millions": 21.7047
  },
  "log_revenue": 2.3996,
  "warnings": [],
  "model_version": "1.0.0"
}
```

So about **$11M** lifetime, with a typical range of roughly $5.6M to $21.7M.

**A AAA shooter** (curl on Mac/Linux, or Git Bash on Windows):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"genre":"Shooter","is_indie":false,"has_multiplayer":true,"early_access":false,"controller_support":true,"release_year":2023,"team_size":250,"price_usd":59.99,"languages_supported":14,"file_size_gb":90,"metacritic_score":88,"wishlists_k":400,"trailer_views_k":3000}'
```
```json
{"predicted_revenue_usd_millions":475.4229,"predicted_revenue_usd":475422909.91,"typical_range":{"low_usd_millions":241.3637,"high_usd_millions":936.4581},"log_revenue":6.1642,"warnings":[],"model_version":"1.0.0"}
```

**From Python:**

```python
import requests
game = {"genre": "Survival", "is_indie": True, "has_multiplayer": True, "early_access": True,
        "controller_support": False, "release_year": 2024, "team_size": 8, "price_usd": 19.99,
        "languages_supported": 6, "file_size_gb": 6.5, "metacritic_score": 78,
        "wishlists_k": 35.0, "trailer_views_k": 120.0}
r = requests.post("http://127.0.0.1:8000/predict", json=game, timeout=30)
print(r.json()["predicted_revenue_usd_millions"])   # 11.0191
```

**Invalid input** (wrong genre, negative price, text instead of a number, missing field):

```json
{
  "error": "invalid_input",
  "message": "4 problem(s) with the request. Fix the fields listed in details.",
  "details": [
    {"field": "genre", "problem": "unknown genre 'MOBA'. Allowed: Action, Adventure, Horror, Platformer, Puzzle, RPG, Racing, Shooter, Simulation, Sports, Strategy, Survival", "input": "MOBA"},
    {"field": "team_size", "problem": "Field required", "input": null},
    {"field": "price_usd", "problem": "Input should be greater than or equal to 0", "input": -5},
    {"field": "metacritic_score", "problem": "Input should be a valid integer, unable to parse string as an integer", "input": "great"}
  ]
}
```

---

## Deployment approach

I picked **FastAPI** because it validates every request automatically (through Pydantic) and generates the `/docs` page, so anyone can try the model in a browser without writing code. The same code runs locally and in the cloud on Azure.

How a request flows:

1. **Startup:** the model and its metadata are loaded once when the server starts, not on every request. The pipeline is the full A1 model: `prepare()` (engineered features and log transforms) → imputation, scaling and one-hot encoding → Ridge.
2. **Validation:** the request is checked against the rules in `app/schemas.py` before it reaches the model.
3. **Prediction:** the model predicts log revenue, which is converted back to dollars with a typical range.
4. **Warnings:** each input is compared to the range seen in training, and anything outside it gets a warning, since a linear model extrapolates without complaining.
5. **Response:** returned as JSON, with the processing time in an `X-Process-Time-ms` header.

**Why the model file loads anywhere:** in A1, `prepare()` had to be defined in whatever script loaded the pickle. I moved it into `app/features.py`, so the pickle just imports it. The library versions are pinned to the ones used for training, so the pickle loads cleanly.

### Error handling and robustness

- **Every error has the same format** (`error`, `message`, `details`), and each problem names the field and what's wrong. All problems are reported at once, not one at a time.
- **Input checks:** missing fields, wrong types, out-of-range values, unknown genres, unknown fields (catches typos), NaN/infinity, malformed JSON, and post-launch fields (with an explanation).
- **Model can't load?** If the pickle is missing or was saved with an incompatible scikit-learn version, the service retrains itself from `data/` at startup instead of crashing. If that also fails, `/predict` returns a clear `503 model_unavailable` and `/health` shows `degraded`.
- **Unexpected errors** return a generic 500 message, and the details go to the server log, so internal information isn't shown to users.
- **Slow networks:** `client_example.py` uses a 90-second timeout and retries automatically (1s, 2s, 4s, 8s waits) on connection errors and 502/503/504, which covers a slow network or the cloud app restarting.

### Testing

```bash
pytest -v
```

38 tests in `tests/test_api.py`:

- **Normal use:** health, model info, single and batch predictions
- **Accuracy:** the API returns exactly what the saved model gives offline, and the deployed model still scores RMSE 0.678 on the A1 test set
- **Edge cases:** free-to-play, zero wishlists and views, lowercase genres, 1/0 for booleans, numbers sent as text, extreme values (predicts with warnings)
- **Invalid inputs:** out-of-range values for 8 fields, wrong types, unknown genre, missing field, extra field, post-launch field, empty body, malformed JSON, batch limits, which game in a batch is wrong
- **Security and robustness:** API key required when set, a simulated model failure returns 503, and the average response time stays under 200 ms (it's about 10 ms locally)

The notebook `notebooks/deployment_walkthrough.ipynb` walks through each stage with outputs: rebuilding the model, checking it against real test games, sample requests, error handling, edge cases, the test run and a 200-request latency check.

---

## Cloud deployment (Microsoft Azure, bonus)

The same API runs as a backend web service on **Azure App Service** (Linux, Python 3.13), deployed from this GitHub repo with **continuous deployment**: Azure added a GitHub Actions workflow (in `.github/workflows/`), so every push to `main` builds the app and redeploys it automatically. No Docker is needed. Azure installs `requirements.txt` and runs the startup command below.

**What the deployment includes:**

- **Public HTTPS URL** (`https://<app>.azurewebsites.net`) with **HTTPS Only** turned on, so plain HTTP is redirected
- **API key:** stored as an App Service **application setting** (`API_KEY`), which is encrypted at rest and never in the code. `/predict` and `/predict/batch` need it in an `X-API-Key` header, while `/health` and `/docs` stay open
- **Health check:** App Service pings `/health` and takes an instance out of rotation if it stops responding
- **Always On** (B1 plan): the app doesn't sleep, so there's no cold start for evaluators
- **Scalability:** 2 uvicorn worker processes per instance, and the B1 plan can scale out to 3 instances (App Service plan → **Scale out**). Azure's built-in load balancer spreads requests across them. The model is tiny (5 KB) and each prediction takes milliseconds, so one instance has plenty of room
- **CI/CD:** push to GitHub → GitHub Actions builds → Azure redeploys, with the run history visible in the repo's **Actions** tab
- **Cost:** runs on Azure for Students credits (no credit card)

### Setup steps

1. **Put the project on GitHub:** create a repo and upload everything in this folder (not the zip itself).
2. **Create the web app:** in the Azure Portal go to **App Services → Create → Web App**:
   - **Basics:** resource group `steam-revenue-rg`, a unique name, Publish **Code**, Runtime stack **Python 3.13**, OS **Linux**, Region **West US 3** (Azure for Students only allows a few regions, which you can check with `az policy assignment list`), pricing plan **Basic B1**
   - **Deployment:** turn on **Continuous deployment**, sign in to GitHub and pick the repo and the `main` branch
   - **Review + create → Create**
3. **Wait for the first build:** in the GitHub repo, the **Actions** tab shows the build and deploy run. It takes about 5 minutes, and it's done when it shows a green check.
4. **Configure the app** (in the web app's left menu):
   - **Settings → Environment variables:** add `API_KEY` = a long random string, and `SCM_DO_BUILD_DURING_DEPLOYMENT` = `true`, then **Apply**
   - **Settings → Configuration:**
     - **Stack settings** tab: Startup command `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2`, then **Apply**
     - **General settings** tab: **Always on** On and **HTTPS Only** On, then **Apply**
     - **Health check** tab: enable it with path `/health`, then **Apply**
5. **Test it:** open `https://<app>.azurewebsites.net/health` (it should say `"status": "ok"`), then `/docs` → **Authorize** → paste the key → try `/predict`. Or from a terminal:
   ```bash
   python client_example.py --url https://<app>.azurewebsites.net --key <API_KEY>
   ```

If the site shows an error page after setup, check **Monitoring → Log stream** in the portal. The most common cause is a missing startup command.

**Alternative (command line):** `deploy_azure.sh` does the same setup in one command from Azure Cloud Shell (without the GitHub auto-deploy): `bash deploy_azure.sh`.

**Calling the live API without the key** returns:
```json
{"error": "unauthorized", "message": "Missing or invalid API key. Send it in the X-API-Key header."}
```

---

## Limitations

- The model is trained on the **synthetic** Kaggle dataset from A1, so the forecasts describe that data, not the real Steam market.
- The typical range assumes errors are similar across games. A1 showed they're fairly even across genres, but treat it as a rough guide.
- Wishlists and critic score drive most of the forecast, so a typo in either changes the answer a lot. The range checks catch impossible values, but not plausible wrong ones.
- Next steps would be logging predictions to compare against actual revenue later (drift monitoring), using MLflow for model versioning, and a simple front end for non-technical users.

---

## Statement on AI use

As permitted for this assignment, I used Claude (Anthropic) as a coding and writing assistant to help write and debug the API code and tests, and to draft parts of this README and the notebook. The design decisions were mine: deploying the A1 launch-week model, choosing FastAPI and Azure, which inputs to accept or reject (including blocking post-launch features), and how predictions and errors are reported. I reviewed and edited all of the work, ran the service and tests myself, and I take responsibility for the final submission.
