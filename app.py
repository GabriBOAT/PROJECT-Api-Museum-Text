import os
import pickle
import logging
from logging.handlers import RotatingFileHandler

import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from flask import Flask, request, jsonify


# 1. CONFIGURATION
"""
    Defines the application constants:
    - DATASET_URL    : remote URL of the training dataset
    - MODEL_PATH     : local path of the serialized model .pkl file
    - LOG_PATH       : path of the rotating log file
    - MAX_TEXT_LENGTH: safety limit on the input text size
"""

DATASET_URL = (
    "https://raw.githubusercontent.com/Profession-AI/progetti-ml/"
    "refs/heads/main/Modello%20per%20l'identificazione%20della%20lingua"
    "%20dei%20testi%20di%20un%20museo/museo_descrizioni.csv"
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "language_detection_pipeline.pkl"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

LOG_PATH = os.path.join(MODEL_DIR, "api_audit.log")

# Maximum size of a single accepted text (in characters) - safety
MAX_TEXT_LENGTH = 10000

# Minimum confidence threshold to accept a prediction.
# (value chosen to have a good baseline confidence).
MIN_CONFIDENCE_THRESHOLD = 0.60

# Minimum number of characters required for a reliable classification.
# A single character (e.g. "a", "e") is ambiguous between the supported languages
# and does not provide enough context to the n-gram TF-IDF model.
# With at least 2 characters (e.g. "it", "de") the model already has something to work with.
MIN_CHAR_COUNT = 2

#================================================================================

# 2. LOGGING CONFIGURATION
"""
    Configures a logger with a RotatingFileHandler to prevent the log file
        from growing indefinitely: when it reaches 5 MB it is rotated (max 3 backups).
    Also adds a console handler for debugging during development.
"""


logger = logging.getLogger("museum_api")
logger.setLevel(logging.INFO)

file_handler = RotatingFileHandler(
    LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
)
file_handler.setFormatter(
    logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
)
logger.addHandler(file_handler)

console_handler = logging.StreamHandler()
console_handler.setFormatter(
    logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
)
logger.addHandler(console_handler)

#================================================================================

# 3. MODEL BUILDING, SAVING AND LOADING
"""
    Downloads the dataset from the remote URL, trains a scikit-learn pipeline
    (TfidfVectorizer + LogisticRegression) and saves it as a .pkl file.

    Called ONLY if the .pkl file does not yet exist locally.
    This approach makes us independent of an external .pkl file
    (which might no longer be available, as in our case!).
"""

def build_and_save_model() -> Pipeline:

    logger.info("The model does not exist locally. Starting model build...")

    # --- 3a. Dataset download ---
    logger.info("Downloading the dataset from: %s", DATASET_URL)
    try:
        response = requests.get(DATASET_URL, timeout=120)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error("Error while downloading the dataset: %s", e)
        raise RuntimeError(
            f"Unable to download the dataset from the remote server: {e}"
        ) from e

    # --- 3b. Dataset parsing with pandas ---
    import io
    df = pd.read_csv(io.StringIO(response.text))
    logger.info("Dataset loaded: %d rows, columns: %s", len(df), list(df.columns))

    if "Testo" not in df.columns or "Codice Lingua" not in df.columns:
        raise RuntimeError(
            f"The dataset does not contain the expected columns. "
            f"Columns found: {list(df.columns)}"
        )

    # --- 3c. Data preparation ---
    X = df["Testo"]
    y = df["Codice Lingua"]

    # --- 3d. Pipeline construction ---
    # TfidfVectorizer with analyzer="char_wb" and ngram_range=(1,3):
    #   uses character n-grams, essential to distinguish the languages.
    # LogisticRegression: linear multi-class classifier (lbfgs, max_iter=1000).
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(1, 3),
            max_features=5000,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
        )),
    ])

    # --- 3e. Training ---
    logger.info("Model training in progress...")
    pipeline.fit(X, y)
    logger.info("Model trained successfully.")

    # --- 3f. Local saving ---
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Model saved to: %s", MODEL_PATH)

    return pipeline


def load_model() -> Pipeline:
    """Load the model from the local .pkl file; if it does not exist, build it from the dataset."""
    if not os.path.exists(MODEL_PATH):
        return build_and_save_model()

    logger.info("Loading the model from: %s", MODEL_PATH)
    try:
        with open(MODEL_PATH, "rb") as f:
            pipeline = pickle.load(f)
        logger.info("Model loaded successfully.")
        return pipeline
    except Exception as e:
        logger.error("Error while loading the model: %s", e)
        raise RuntimeError(
            f"Unable to load the model: {e}"
        ) from e


pipeline = load_model()

#================================================================================

# 4. FLASK APP CREATION
"""
    Instantiates the Flask application that exposes the REST endpoints.
"""


app = Flask(__name__)

#================================================================================

# 5. ENDPOINT: POST /identify-language
"""
    Receives a JSON with the "text" field, runs the language prediction
    using the ML model and returns the language code with the confidence.

    Input  (JSON): { "text": "Questo è un esempio di testo." }
    Output (JSON): { "language_code": "IT", "confidence": 0.98 }

    HTTP codes:
        200 - Prediction successful
        400 - Invalid input (missing JSON, empty text, etc.)
        500 - Internal server error
"""


@app.route("/identify-language", methods=["POST"])
def identify_language():

    # --- Content-Type validation ---
    if not request.is_json:
        logger.warning("Request received with a non-JSON Content-Type.")
        return jsonify({
            "error": "Content-Type must be 'application/json'."
        }), 400

    # --- JSON body parsing ---
    data = request.get_json(silent=True)
    if data is None:
        logger.warning("Invalid or empty JSON body.")
        return jsonify({
            "error": "The request body must contain valid JSON."
        }), 400

    # --- "text" field validation ---
    text = data.get("text")

    if text is None:
        logger.warning("Missing 'text' field in the request.")
        return jsonify({
            "error": "The 'text' field is required."
        }), 400

    if not isinstance(text, str):
        logger.warning("'text' field is not a string: %s", type(text).__name__)
        return jsonify({
            "error": "The 'text' field must be a string."
        }), 400

    text = text.strip()

    if len(text) == 0:
        logger.warning("Empty text received.")
        return jsonify({
            "error": "The provided text is empty. Please enter a valid text."
        }), 400

    # --- Minimum character count check ---
    if len(text) < MIN_CHAR_COUNT:
        logger.warning(
            "Text too short for classification: %d characters (minimum %d).",
            len(text), MIN_CHAR_COUNT,
        )
        return jsonify({
            "error": (
                f"The text is too short to be classified "
                f"(it contains {len(text)} character(s), minimum required: {MIN_CHAR_COUNT})."
            )
        }), 400

    if len(text) > MAX_TEXT_LENGTH:
        logger.warning("Text too long received: %d characters.", len(text))
        return jsonify({
            "error": f"The text exceeds the maximum limit of {MAX_TEXT_LENGTH} characters."
        }), 400

    # --- Prediction ---
    try:
        # The model expects a list of strings
        predicted_language = pipeline.predict([text])
        language_code = str(predicted_language[0]).upper()

        # Compute the confidence using predict_proba
        confidence = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba([text])
            # The confidence is the maximum probability across all classes
            confidence = round(float(probabilities.max()), 4)

        # --- Minimum confidence threshold check ---
        if confidence is not None and confidence < MIN_CONFIDENCE_THRESHOLD:
            logger.warning(
                "LOW CONFIDENCE REQUEST - Text: '%.100s...' | "
                "Suggested language: %s, Confidence: %s (threshold: %s)",
                text,
                language_code,
                confidence,
                MIN_CONFIDENCE_THRESHOLD,
            )
            return jsonify({
                "error": "Unable to identify the language with sufficient certainty.",
                "details": (
                    f"The maximum confidence ({confidence}) is lower "
                    f"than the minimum required threshold ({MIN_CONFIDENCE_THRESHOLD}). "
                    f"The text may be in an unsupported language (the model supports: IT, EN, DE), "
                    f"too short, or without linguistic meaning."
                ),
                "suggested_language_code": language_code,
                "confidence": confidence,
                "is_reliable": False,
            }), 422

        # Build the response
        response_data = {
            "language_code": language_code,
            "is_reliable": True,
        }
        if confidence is not None:
            response_data["confidence"] = confidence
        else:
            response_data["confidence"] = None
            response_data["note"] = "The model does not support confidence computation."
            response_data["is_reliable"] = False

        # --- Request and response logging (audit) ---
        logger.info(
            "REQUEST - Text: '%.100s...' | RESPONSE - Language: %s, Confidence: %s",
            text,
            language_code,
            confidence,
        )

        return jsonify(response_data), 200

    except Exception as e:
        logger.error("Error during prediction: %s", e, exc_info=True)
        return jsonify({
            "error": "Internal error during language recognition.",
            "details": str(e),
        }), 500


#================================================================================

# 6. HEALTH CHECK ENDPOINT
"""
    GET /health endpoint to verify that the service is running
    and the model is correctly loaded in memory.
"""


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": pipeline is not None,
    }), 200

#================================================================================

# 7. APPLICATION STARTUP
"""
    Starts the Flask server in debug mode on host 0.0.0.0 port 5000.
    In production set debug=False and do not expose this script directly.
"""


if __name__ == "__main__":
    logger.info("Starting the Museum Language Detection API server...")
    app.run(debug=True)

#================================================================================

# 8. NB: WHY DO "OBVIOUSLY" ITALIAN WORDS GET LOW CONFIDENCE?

#    Because of a structural limit of any statistical model trained on full sentences:
#    single words do not have enough context for a reliable classification.
#    It is not a code bug.
#
#    So words like "quello" and the article "la" (clearly Italian)
#    get a lower confidence.
#    The reason lies in how the TF-IDF model works on character n-grams:
#
#    - "la" → produces few n-grams (`l`, `a`, `la`), all very strong
#      for Italian.
#      The probability distribution is concentrated on IT → high confidence.
#
#    - "quello" → produces many more n-grams (`qu`, `ue`, `el`, `ll`, `lo`, `que`,
#      `uel`, `ell`, `llo`, etc.). Some of these e.g. `qu`, `ue`
#      also appear in German and English texts of the dataset.
#      The resulting distribution is more "spread out" across the three languages → lower confidence.
#
#    The MIN_CHAR_COUNT and MIN_CONFIDENCE_THRESHOLD constants are the correct defense
#    against this behavior.
