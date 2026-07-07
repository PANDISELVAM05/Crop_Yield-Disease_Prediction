import os
import io
import traceback
import uuid
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, session

# ----------------------------------------------------------------------
# APP CONFIG
# ----------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"csv"}
MAX_UPLOAD_MB = 15

app = Flask(__name__)
app.secret_key = os.environ.get("AGRIYIELD_SECRET_KEY", "dev-secret-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

DATASET_STORE = {}

# ----------------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "Crop_Name", "Crop_Age_Days", "Growth_Stage", "Variety", "Season",
    "Area", "Temperature", "Humidity", "Rainfall_mm", "windspeedKmph",
    "Sunlight_Hours", "Soil_Type", "Soil_pH", "N", "P", "K",
    "Soil_Moisture", "Irrigation_Type", "Fertilizer_Usage",
    "Pesticide_Usage", "Disease_Name", "Disease_Severity",
    "Production", "Yield_per_Acre_kg",
]

CATEGORICAL_COLUMNS = [
    "Crop_Name", "Growth_Stage", "Variety", "Season", "Soil_Type",
    "Irrigation_Type", "Disease_Name", "Disease_Severity",
]

NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c not in CATEGORICAL_COLUMNS]

RISK_MAPPING = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}

yield_model = None
income_model = None
disease_model = None
label_encoders = None
MODELS_LOADED = False
MODEL_LOAD_ERROR = None


def load_models():
    """Load the three trained models and the shared label encoders."""
    global yield_model, income_model, disease_model, label_encoders
    global MODELS_LOADED, MODEL_LOAD_ERROR
    try:
        yield_model = joblib.load(os.path.join(MODEL_DIR, "yield_model.pkl"))
        income_model = joblib.load(os.path.join(MODEL_DIR, "income_model.pkl"))
        disease_model = joblib.load(os.path.join(MODEL_DIR, "disease_model.pkl"))
        label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
        MODELS_LOADED = True
        MODEL_LOAD_ERROR = None
        print("[AgriYield] Models loaded successfully.")
    except Exception as exc:  # noqa: BLE001
        MODELS_LOADED = False
        MODEL_LOAD_ERROR = str(exc)
        print(f"[AgriYield] WARNING: could not load models -> {exc}")


load_models()


# ----------------------------------------------------------------------
# ENCODING / PREDICTION HELPERS
# ----------------------------------------------------------------------

class UnknownCategoryError(Exception):
    """Raised when a categorical value isn't recognised by a label encoder."""


def safe_label_encode(column, value):
    encoder = label_encoders[column]
    value_str = str(value).strip()
    known = list(encoder.classes_)
    if value_str not in known:
        raise UnknownCategoryError(
            f"'{value_str}' is not a recognised value for {column}. "
            f"Known values: {', '.join(known)}"
        )
    return int(encoder.transform([value_str])[0])


def encode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for col in CATEGORICAL_COLUMNS:
        encoded[col] = encoded[col].apply(lambda v: safe_label_encode(col, v))
    for col in NUMERIC_COLUMNS:
        encoded[col] = pd.to_numeric(encoded[col], errors="coerce")
    return encoded[REQUIRED_COLUMNS]


def decode_disease_status(pred_encoded: int) -> str:
    if "Disease_Status" in label_encoders:
        try:
            return label_encoders["Disease_Status"].inverse_transform([pred_encoded])[0]
        except Exception:  # noqa: BLE001
            pass
    return RISK_MAPPING.get(int(pred_encoded), "Unknown")


def run_models(encoded_row_df: pd.DataFrame):
    predicted_yield = float(yield_model.predict(encoded_row_df)[0])
    predicted_income = float(income_model.predict(encoded_row_df)[0])
    predicted_disease_encoded = int(disease_model.predict(encoded_row_df)[0])
    disease_status = decode_disease_status(predicted_disease_encoded)
    return predicted_yield, predicted_income, disease_status


def get_known_categories():
    if not MODELS_LOADED:
        return {}
    return {
        col: sorted(str(c) for c in label_encoders[col].classes_)
        for col in CATEGORICAL_COLUMNS
    }


# ----------------------------------------------------------------------
# PAGE ROUTES
# ----------------------------------------------------------------------

@app.route("/")
def home():
    return render_template("home.html", models_loaded=MODELS_LOADED)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict")
def predict_page():
    return render_template(
        "predict.html",
        models_loaded=MODELS_LOADED,
        model_error=MODEL_LOAD_ERROR,
        categories=get_known_categories(),
    )


@app.route("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")


# ----------------------------------------------------------------------
# API: single manual prediction
# ----------------------------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not MODELS_LOADED:
        return jsonify({"error": f"Models are not loaded: {MODEL_LOAD_ERROR}"}), 503

    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Request body must be JSON."}), 400

    missing = [c for c in REQUIRED_COLUMNS if c not in payload or payload[c] in ("", None)]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        row_df = pd.DataFrame({col: [payload[col]] for col in REQUIRED_COLUMNS})
        encoded_df = encode_dataframe(row_df)
    except UnknownCategoryError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not parse input: {exc}"}), 400

    try:
        predicted_yield, predicted_income, disease_status = run_models(encoded_df)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify({
        "predicted_yield_kg_per_hectare": round(predicted_yield, 2),
        "predicted_annual_income": round(predicted_income, 2),
        "predicted_disease_status": disease_status,
        "crop_name": payload.get("Crop_Name"),
    })


# ----------------------------------------------------------------------
# API: dataset upload + batch prediction + dashboard data
# ----------------------------------------------------------------------

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if not MODELS_LOADED:
        return jsonify({"error": f"Models are not loaded: {MODEL_LOAD_ERROR}"}), 503

    if "dataset" not in request.files:
        return jsonify({"error": "No file part named 'dataset' in the request."}), 400

    file = request.files["dataset"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Only .csv files are supported."}), 400

    try:
        raw_bytes = file.read()
        # keep_default_na=False + a trimmed na_values list stops pandas from
        # silently turning the literal string "None" (a valid category for
        # Disease_Name / Disease_Severity) into NaN.
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            keep_default_na=False,
            na_values=["", "NA", "N/A", "nan", "NaN", "null"],
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not read CSV: {exc}"}), 400

    if df.empty:
        return jsonify({"error": "The uploaded file has no rows."}), 400

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return jsonify({
            "error": "The dataset is missing required columns.",
            "missing_columns": missing_cols,
            "required_columns": REQUIRED_COLUMNS,
        }), 400

    # Cap rows processed in one go to keep the demo responsive.
    MAX_ROWS = 2000
    truncated = len(df) > MAX_ROWS
    if truncated:
        df = df.head(MAX_ROWS)

    results = []
    errors = []

    for idx, row in df.iterrows():
        row_df = pd.DataFrame({col: [row[col]] for col in REQUIRED_COLUMNS})
        try:
            encoded_df = encode_dataframe(row_df)
            predicted_yield, predicted_income, disease_status = run_models(encoded_df)
            results.append({
                "row": int(idx),
                "Crop_Name": str(row["Crop_Name"]),
                "Season": str(row["Season"]),
                "Soil_Type": str(row["Soil_Type"]),
                "Area": float(row["Area"]) if pd.notna(row["Area"]) else None,
                "predicted_yield_kg_per_hectare": round(predicted_yield, 2),
                "predicted_annual_income": round(predicted_income, 2),
                "predicted_disease_status": disease_status,
            })
        except UnknownCategoryError as exc:
            errors.append({"row": int(idx), "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            errors.append({"row": int(idx), "error": f"Prediction failed: {exc}"})

    if not results:
        return jsonify({
            "error": "No rows could be processed successfully.",
            "row_errors": errors[:20],
        }), 400

    results_df = pd.DataFrame(results)

    summary = build_dashboard_summary(results_df)
    summary["total_rows_in_file"] = int(len(df)) + (0 if not truncated else 0)
    summary["rows_processed"] = int(len(results))
    summary["rows_failed"] = int(len(errors))
    summary["truncated_to_max_rows"] = truncated

    token = uuid.uuid4().hex
    DATASET_STORE[token] = {
        "results": results,
        "errors": errors[:50],
        "summary": summary,
    }
    session["dataset_token"] = token

    return jsonify({
        "token": token,
        "summary": summary,
        "preview_rows": results[:25],
        "row_errors": errors[:20],
    })


@app.route("/api/dashboard-data", methods=["GET"])
def api_dashboard_data():
    token = request.args.get("token") or session.get("dataset_token")
    if not token or token not in DATASET_STORE:
        return jsonify({"error": "No processed dataset found. Please upload a CSV first."}), 404
    return jsonify(DATASET_STORE[token])


def build_dashboard_summary(results_df: pd.DataFrame) -> dict:
    """Compute aggregate stats used to power the dashboard charts."""

    def top_counts(series, n=8):
        counts = series.value_counts().head(n)
        return [{"label": str(k), "value": int(v)} for k, v in counts.items()]

    avg_yield_by_crop = (
        results_df.groupby("Crop_Name")["predicted_yield_kg_per_hectare"]
        .mean().round(2).sort_values(ascending=False).head(10)
    )
    avg_income_by_crop = (
        results_df.groupby("Crop_Name")["predicted_annual_income"]
        .mean().round(2).sort_values(ascending=False).head(10)
    )
    disease_distribution = results_df["predicted_disease_status"].value_counts()
    avg_yield_by_season = (
        results_df.groupby("Season")["predicted_yield_kg_per_hectare"]
        .mean().round(2)
    )

    return {
        "avg_predicted_yield": round(float(results_df["predicted_yield_kg_per_hectare"].mean()), 2),
        "avg_predicted_income": round(float(results_df["predicted_annual_income"].mean()), 2),
        "total_area": round(float(results_df["Area"].dropna().sum()), 2),
        "highest_yield_row": results_df.loc[results_df["predicted_yield_kg_per_hectare"].idxmax()].to_dict(),
        "highest_income_row": results_df.loc[results_df["predicted_annual_income"].idxmax()].to_dict(),
        "disease_distribution": [
            {"label": str(k), "value": int(v)} for k, v in disease_distribution.items()
        ],
        "crop_distribution": top_counts(results_df["Crop_Name"]),
        "avg_yield_by_crop": [
            {"label": str(k), "value": float(v)} for k, v in avg_yield_by_crop.items()
        ],
        "avg_income_by_crop": [
            {"label": str(k), "value": float(v)} for k, v in avg_income_by_crop.items()
        ],
        "avg_yield_by_season": [
            {"label": str(k), "value": float(v)} for k, v in avg_yield_by_season.items()
        ],
        "high_risk_count": int(
            (results_df["predicted_disease_status"] == "High Risk").sum()
        ),
    }


@app.route("/api/sample-template")
def api_sample_template():
    """Provide a tiny example CSV so users know the expected format."""
    sample = pd.DataFrame([{
        "Crop_Name": "Rice", "Crop_Age_Days": 60, "Growth_Stage": "Vegetative",
        "Variety": "Hybrid", "Season": "Kharif", "Area": 2.5, "Temperature": 29.5,
        "Humidity": 70, "Rainfall_mm": 120, "windspeedKmph": 8, "Sunlight_Hours": 6.5,
        "Soil_Type": "Loamy", "Soil_pH": 6.5, "N": 80, "P": 40, "K": 40,
        "Soil_Moisture": 35, "Irrigation_Type": "Drip", "Fertilizer_Usage": 50,
        "Pesticide_Usage": 5, "Disease_Name": "None", "Disease_Severity": "None",
        "Production": 5000, "Yield_per_Acre_kg": 2000,
    }])
    csv_data = sample.to_csv(index=False)
    return app.response_class(
        csv_data, mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=agriyield_sample_template.csv"},
    )


@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok", "models_loaded": MODELS_LOADED, "error": MODEL_LOAD_ERROR})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
