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
        rows.append(row)
    X = pd.DataFrame(rows, columns=features, dtype=float)
    labels = PIPELINES[model].predict(X)
    out = []
    for label in labels:
        info = meta["clusters"][str(int(label))]
        out.append({"cluster": int(label), "segment": info["name"], "action": info["action"]})
    return out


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
    return jsonify(results if isinstance(payload, list) else results[0])


@app.get("/health")
def health():
    return jsonify(status="ok", models=list(PIPELINES))


if __name__ == "__main__":
    app.run(debug=True)
