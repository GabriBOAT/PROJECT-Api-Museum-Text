# Museum Text – Language Identification API

A **REST API built with Flask** that identifies the language (**Italian `IT`**, **English `EN`**, **German `DE`**) of a given text, using a machine-learning pipeline (`TfidfVectorizer` + `LogisticRegression`).

The service is **self-contained**: if the serialized model is not found locally, it automatically downloads the training dataset, trains the pipeline and saves it as a `.pkl` file — so it does not depend on an external pre-built model.

## Features

- **Auto-build / auto-load model**: builds the model from the dataset on first run, then reuses the cached `.pkl`.
- **Character n-gram TF-IDF** (`analyzer="char_wb"`, `ngram_range=(1, 3)`, `max_features=5000`) — ideal for language detection.
- **Confidence score** returned via `predict_proba`, with a configurable **minimum confidence threshold**.
- **Robust input validation**: Content-Type, presence and type of the `text` field, minimum/maximum text length.
- **Audit logging** to a rotating file (`api_audit.log`, max 5 MB, 3 backups) plus console output.
- **Health-check** endpoint.

## Project structure

```
PROJECT-Api-Museum-Text/
├── app.py                            # Flask application (model + endpoints)
├── language_detection_pipeline.pkl   # Serialized pipeline (auto-generated if missing)
├── api_audit.log                     # Rotating audit log (auto-generated)
└── README.md
```

## Requirements

- Python 3.8+
- `flask`, `scikit-learn`, `pandas`, `requests`

```bash
pip install flask scikit-learn pandas requests
```

## Running the API

```bash
python app.py
```

The server starts on `http://0.0.0.0:5000` (debug mode).
On the first run, if `language_detection_pipeline.pkl` is missing, the model is trained automatically from the remote dataset.

> **Production note:** set `debug=False` and serve the app behind a proper WSGI server (e.g. gunicorn/waitress) instead of running this script directly.

## Endpoints

### `POST /identify-language`
Identifies the language of a text.

**Request** (`application/json`):
```json
{ "text": "Questo è un esempio di testo." }
```

**Successful response** `200 OK`:
```json
{
  "language_code": "IT",
  "confidence": 0.98,
  "is_reliable": true
}
```

**Example with curl:**
```bash
curl -X POST http://localhost:5000/identify-language \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"This is an example sentence.\"}"
```

#### Status codes
| Code | Meaning |
|------|---------|
| `200` | Prediction successful. |
| `400` | Invalid input (missing/invalid JSON, missing/empty `text`, text too short or too long). |
| `422` | Language could not be identified with enough certainty (confidence below the threshold). |
| `500` | Internal server error during prediction. |

### `GET /health`
Returns the service status and whether the model is loaded.

**Response** `200 OK`:
```json
{ "status": "healthy", "model_loaded": true }
```

## Configuration

Key constants in `app.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `MAX_TEXT_LENGTH` | `10000` | Maximum accepted text length (characters). |
| `MIN_CHAR_COUNT` | `2` | Minimum characters required for a reliable classification. |
| `MIN_CONFIDENCE_THRESHOLD` | `0.60` | Minimum confidence to accept a prediction (otherwise `422`). |

## Note on low confidence for "obvious" words
Single words may receive **low confidence**: this is a structural limit of any statistical model trained on full sentences, not a bug. For example, `"quello"` produces many character n-grams (`qu`, `ue`, `el`, …) that also appear in German/English texts, spreading the probability across languages. The `MIN_CHAR_COUNT` and `MIN_CONFIDENCE_THRESHOLD` constants are the proper safeguard against this behavior.

## License

Released for educational purposes.

