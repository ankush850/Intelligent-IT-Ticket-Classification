# Intelligent IT Ticket Classification

A small Python project that classifies IT support tickets into four categories and maps each one to the team that handles it. Built with scikit-learn (TF-IDF + Logistic Regression), with a CLI script, a FastAPI backend, and a Streamlit UI on top.

## Categories and team routing

| Category | Assigned Team | Examples |
| --- | --- | --- |
| `network` | Network Ops Team | VPN, WiFi, DNS, firewall, slow internet |
| `hardware` | Hardware Support | laptop power, screen, keyboard, printer jam |
| `software` | Software Engineering | Excel/Chrome crashes, updates, installs |
| `access` | Access Management | password reset, locked account, permissions |

## Project files

```text
data/
  tickets_raw.csv        # 124 sample tickets (description, category)
  tickets_cleaned.csv    # output from data_cleaning.py
model/
  ticket_model.pkl       # trained LogisticRegression model
  vectorizer.pkl         # fitted TfidfVectorizer
src/
  data_cleaning.py       # lowercases and strips non-alphanumeric chars
  train_model.py         # trains model and saves .pkl files
  predict.py             # loads model and predicts a single category
  auto_assign.py         # wraps predict.py and maps category -> team
app.py                   # interactive terminal loop
api.py                   # FastAPI server
streamlit_app.py         # Streamlit web dashboard
requirements.txt
```

## Setup

Python 3.11+ works fine (the saved `.pkl` files were pickled with scikit-learn 1.7.2, so older versions will print a version warning).

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Running it

If you want to regenerate the cleaned dataset and retrain the model from scratch:

```bash
python src/data_cleaning.py
python src/train_model.py
```

Note on imports: `src/auto_assign.py` currently does `from predict import predict_category` instead of `from src.predict import predict_category`, so add `src` to `PYTHONPATH` when running the CLI, API, or Streamlit app from the repo root.

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

On bash:

```bash
export PYTHONPATH=src
```

Then run whichever interface you want:

CLI:
```bash
python app.py
```

FastAPI server (docs available at `http://localhost:8000/docs`):
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Streamlit dashboard:
```bash
streamlit run streamlit_app.py
```

## API endpoints

- `GET /` — basic API info and endpoint list
- `GET /health` — checks that `model/ticket_model.pkl` and `model/vectorizer.pkl` exist on disk
- `GET /categories` — category descriptions and assigned teams
- `GET /stats` — hardcoded model/dataset summary
- `POST /classify` — classify a single ticket
- `POST /classify/batch` — classify up to 100 tickets in one request

Quick test:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"description": "VPN connection not working"}'
```

Response format:

```json
{
  "description": "VPN connection not working",
  "category": "network",
  "team": "Network Ops Team",
  "confidence": 0.92
}
```

Batch example:

```bash
curl -X POST http://localhost:8000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{"tickets": ["VPN not working", "Laptop broken", "Password reset"]}'
```

## Dataset and model details

- `data/tickets_raw.csv` has 124 rows (32 access, 31 network, 31 software, 30 hardware), with 59 unique ticket descriptions and 65 duplicate rows.
- Average description length is around 24 characters.
- `src/train_model.py` uses `TfidfVectorizer(max_features=3000)` (resulting vocabulary size: 142) and `LogisticRegression(max_iter=200)` with an 80/20 split (`random_state=42`).
- Reported scores on that split are 1.00 train accuracy and 0.84 test accuracy.

## Known issues / things to keep in mind

- The `confidence` values returned by `api.py` and shown in `streamlit_app.py` come from a static lookup dict (`network: 0.92`, `hardware: 0.89`, `software: 0.85`, `access: 0.88`), not `model.predict_proba`.
- Because `tickets_raw.csv` has duplicate rows and `train_model.py` runs `fit_transform` before `train_test_split`, the 84% test accuracy is optimistic. A larger, deduplicated dataset would give a better picture.
- `src/auto_assign.py` uses a local import (`from predict import predict_category`), which needs `PYTHONPATH=src` when imported from `app.py`, `api.py`, or `streamlit_app.py`.
- The pickled model in `model/` was saved under scikit-learn 1.7.2; unpickling on a different version shows an `InconsistentVersionWarning`. Retraining locally clears it.
- `src/predict.py` passes raw input straight into the vectorizer instead of calling `clean_text` from `src/data_cleaning.py` (TF-IDF already lowercases and strips most punctuation, so behavior is close, just not identical).

## Contact

Ankushsinghrawat154@gmail.com
