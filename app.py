"""Flask web app serving the Isoko and CHUK clustering models.

Pages:  /            choose a model
        /isoko       form for Isoko Supermarket customer segmentation
        /chuk        form for CHUK synthetic encounter grouping
API:    POST /api/predict/<model>  with a JSON object (or list of objects) of feature values
        GET  /health
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"

if not (MODELS / "metadata.json").exists():
    import train
    train.main()

with open(MODELS / "metadata.json", encoding="utf-8") as f:
    METADATA = json.load(f)

PIPELINES = {
    "isoko": joblib.load(MODELS / "isoko_kmeans.joblib"),
    "chuk": joblib.load(MODELS / "chuk_kmeans.joblib"),
}

ISOKO_PCA = joblib.load(MODELS / "isoko_pca.joblib")

# Label, unit, min, max, step for each Isoko input field
ISOKO_FIELDS = {
    "Age": ("Age", "years", 16, 100, 1),
    "MonthlyIncome_RWF": ("Monthly income", "RWF", 0, None, 1000),
    "VisitsPerMonth": ("Visits per month", "visits", 0, 31, 1),
    "AvgBasket_RWF": ("Average basket", "RWF per visit", 0, None, 100),
    "MoMoPayment_Percent": ("Paid with MoMo", "% of payments", 0, 100, 1),
    "Distance_km": ("Distance from store", "km", 0, None, 0.1),
    "Membership_Months": ("Membership length", "months", 0, None, 1),
}
SEGMENT_COLOURS = ["#e11d48", "#4f46e5", "#059669"]

TITLES = {
    "isoko": "Isoko Supermarket customer segments",
    "chuk": "CHUK synthetic outpatient encounter groups",
}

app = Flask(__name__)


def predict(model, records):
    meta = METADATA[model]
    features = meta["features"]
    rows = []
    for rec in records:
        row = {}
        for f in features:
            value = rec.get(f)
            if value in (None, ""):
                row[f] = None  # the pipeline's median imputer fills it
            else:
                try:
                    row[f] = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"'{f}' must be a number, got {value!r}")
                if model == "isoko":
                    label, _, lo, hi, _ = ISOKO_FIELDS[f]
                    if row[f] < lo or (hi is not None and row[f] > hi):
                        limit = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
                        raise ValueError(f"{label} must be {limit}, got {value}")
        rows.append(row)
    X = pd.DataFrame(rows, columns=features, dtype=float)
    labels = PIPELINES[model].predict(X)
    out = []
    for label in labels:
        info = meta["clusters"][str(int(label))]
        out.append({"cluster": int(label), "segment": info["name"], "action": info["action"]})
    if model == "isoko":
        coords = ISOKO_PCA.transform(PIPELINES["isoko"][:-1].transform(X))
        for item, (x, y), row in zip(out, coords, rows):
            item["pca"] = [round(float(x), 3), round(float(y), 3)]
            item["inputs"] = row
    return out


def pca_plot(meta, result, width=560, height=340, pad=30):
    """Scale the training points (and the new customer) to SVG coordinates."""
    pts = meta["pca"]["points"]
    xs = [p[0] for p in pts] + ([result["pca"][0]] if result else [])
    ys = [p[1] for p in pts] + ([result["pca"][1]] if result else [])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    def sx(x):
        return round(pad + (x - x0) / (x1 - x0) * (width - 2 * pad), 1)

    def sy(y):
        return round(height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad), 1)

    plot = {"width": width, "height": height,
            "points": [(sx(x), sy(y), c) for x, y, c in pts], "customer": None}
    if result:
        plot["customer"] = (sx(result["pca"][0]), sy(result["pca"][1]))
    return plot


@app.get("/")
def index():
    return render_template("index.html", metadata=METADATA, titles=TITLES)


@app.route("/<model>", methods=["GET", "POST"])
def model_page(model):
    if model not in PIPELINES:
        abort(404)
    meta = METADATA[model]
    values = {f: request.form.get(f, meta["defaults"][f]) for f in meta["features"]}
    result, error = None, None
    if request.method == "POST":
        try:
            result = predict(model, [request.form])[0]
        except ValueError as exc:
            error = str(exc)
    if model == "isoko":
        return render_template("isoko.html", title=TITLES[model], meta=meta, values=values,
                               result=result, error=error, fields=ISOKO_FIELDS,
                               plot=pca_plot(meta, result),
                               colours=SEGMENT_COLOURS)
    return render_template("model.html", model=model, title=TITLES[model], meta=meta,
                           values=values, result=result, error=error)


@app.post("/api/predict/<model>")
def api_predict(model):
    if model not in PIPELINES:
        return jsonify(error=f"unknown model '{model}', use one of {list(PIPELINES)}"), 404
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="send a JSON object or a list of objects"), 400
    records = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(r, dict) for r in records):
        return jsonify(error="each record must be a JSON object"), 400
    try:
        results = predict(model, records)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    for item in results:
        item.pop("inputs", None)
    return jsonify(results if isinstance(payload, list) else results[0])


@app.get("/health")
def health():
    return jsonify(status="ok", models=list(PIPELINES))


if __name__ == "__main__":
    app.run(debug=True)
