from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import os
import numpy as np

app = Flask(__name__)

# Path to the joblib model file (same directory)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.joblib")

# Fallback feature list (your original list)
FALLBACK_FEATURE_COLUMNS = [
    'GENDER','WBC','NE#','LY#','MO#','EO#','BA#',
    'RBC','HGB','HCT','MCV','MCH','MCHC','RDW',
    'PLT','MPV','PCT','PDW','SD','TSD','SDTSD',
    'FERRITIN','FOLATE','B12'
]

ANEMIA_LABELS = {
    0: {"label": "Not Anemic", "urdu": "غیر کم خونی"},
    1: {"label": "HGB Anemia", "urdu": "HGB انیمیا"},
    2: {"label": "Iron Deficiency Anemia", "urdu": "آئرن کی کمی"},
    3: {"label": "Folate Deficiency Anemia", "urdu": "فولیٹ کی کمی"},
    4: {"label": "B12 Deficiency Anemia", "urdu": "B12 کی کمی"}
}

# Load model
model = None
model_error = None
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    model_error = str(e)


@app.route("/")
def home():
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded", "details": model_error}), 500

    # Determine which feature names the model expects
    expected = None
    # sklearn estimators/pipelines often expose feature_names_in_
    if hasattr(model, "feature_names_in_"):
        # convert to python str list (numpy.str_ may appear)
        expected = [str(x) for x in model.feature_names_in_]
    else:
        # fallback: use the known feature list and also include 'TargetClass' just in case model was fit with it
        expected = FALLBACK_FEATURE_COLUMNS + ["TargetClass"]

    # get JSON payload
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON payload received or invalid JSON"}), 400

    # Build a single-row dict with all expected columns, filling missing ones with a safe default (0.0)
    input_row = {}
    errors = []
    for col in expected:
        if col in data:
            # attempt numeric conversion, but allow numeric-like strings
            try:
                # If value is null, fall back to 0.0
                raw = data[col]
                # Some clients may send empty strings
                if raw is None or (isinstance(raw, str) and raw.strip() == ""):
                    val = 0.0
                else:
                    # float conversion for numeric and numeric-strings
                    val = float(raw)
                input_row[col] = val
            except Exception as ex:
                errors.append(f"Could not convert feature '{col}' value '{data.get(col)}' to float: {ex}")
                input_row[col] = 0.0
        else:
            # Missing feature: insert a default numeric value (0.0)
            input_row[col] = 0.0

    if errors:
        # don't fail everything for conversion warnings — but include the messages
        # (if you prefer to treat them as fatal, return 400 here)
        # For transparency return a warning inside details (still proceed)
        warnings = errors
    else:
        warnings = None

    # Create DataFrame with exact column ordering that model expects
    try:
        df = pd.DataFrame([input_row], columns=expected)
    except Exception as e:
        return jsonify({"error": "Failed to construct input DataFrame", "details": str(e)}), 500

    # Make prediction
    try:
        pred = model.predict(df)
        prediction = int(pred[0])
        label_info = ANEMIA_LABELS.get(prediction, {"label": None, "urdu": None})

        confidence = None
        if hasattr(model, "predict_proba"):
            try:
                prob = model.predict_proba(df)[0]
                # ensure index safe
                if prediction < len(prob):
                    confidence = float(prob[prediction])
            except Exception:
                # some models expose predict_proba but may fail for certain inputs
                confidence = None

        resp = {
            "class_index": prediction,
            "label": label_info.get("label"),
            "label_urdu": label_info.get("urdu"),
            "confidence": confidence
        }
        if warnings:
            resp["warnings"] = warnings

        return jsonify(resp)

    except Exception as e:
        # Return the original exception message to help debugging (you can remove or hide in production)
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500


if __name__ == "__main__":
    # debug True for local development only
    app.run(debug=True, host="0.0.0.0", port=5000)
