# RUKUNDO_ISHIMWE_FRANCOIS_26RP00584

Practical CAT – Unsupervised Learning. Two K-Means (k = 3) models, deployed as a Flask web app on Render.

| Model | Notebook | Data | Features |
|---|---|---|---|
| Isoko Supermarket customer segments | `Question1_Isoko_Unsupervised_Learning.ipynb` | `isoko_customers.csv` | Age, income, visits, basket, MoMo %, distance, membership |
| CHUK synthetic encounter groups | `Question2_CHUK_Unsupervised_Learning.ipynb` | `chuk_simulated_encounters.csv` | Age, triage wait, consultation, lab tests, follow-ups, pharmacy items |

## Question 1: Isoko Supermarket

The notebook follows the assessment checklist:

1. **Data cleaning**: 5 exact duplicate rows removed, 19 missing values (Age, income, distance) filled with the median, outliers kept as a genuine high-income segment, features standardised.
2. **Algorithm selection**: K-Means and Ward hierarchical clustering; k = 3 chosen with the elbow, silhouette, Davies-Bouldin and dendrogram.
3. **Model training**: cluster sizes and profiles for both methods; PCA (2 components explain about 88% of the variance).
4. **Model evaluation**: silhouette 0.551 (K-Means) vs 0.552 (hierarchical), Adjusted Rand Index 0.978, PCA cluster plots, segment interpretation and limitations.
5. **Model deployment**: https://rukundo-unsupervised-models.onrender.com/isoko takes a customer's details and returns the segment and the recommended action.

## Run locally

```bash
pip install -r requirements.txt
python train.py      # saves models/*.joblib and models/metadata.json
python app.py        # http://127.0.0.1:5000
```

## API

```bash
curl -X POST https://rukundo-unsupervised-models.onrender.com/api/predict/isoko \
  -H "Content-Type: application/json" \
  -d '{"Age":30,"MonthlyIncome_RWF":250000,"VisitsPerMonth":5,"AvgBasket_RWF":11000,"MoMoPayment_Percent":70,"Distance_km":3,"Membership_Months":18}'
```

Use `/api/predict/chuk` for the CHUK model. Send a list of objects to score several records. Missing fields are filled with the training median.

## Deploy on Render

1. On https://dashboard.render.com choose **New → Blueprint** and connect this repository. Render reads `render.yaml`.
2. Or use **New → Web Service** with:
   - Build command: `pip install -r requirements.txt && python train.py`
   - Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`
   - Environment variable `PYTHON_VERSION=3.13.3`

The CHUK data is synthetic. Its clusters are for operational planning only and must never decide diagnosis, urgency or treatment.
