# SuperKart Sales Prediction — MLOps Project

## Project scope
This project predicts `Product_Store_Sales_Total` for a product-store record. The supplied dataset has no date or period column, so it cannot support genuine weekly, monthly, quarterly, or annual time-series forecasting. The model is a supervised regression solution using the available product and store attributes.

## Repository structure
- `data/SuperKart.csv` — registered source dataset
- `scripts/validate_data.py` — schema and data validation
- `scripts/data_prep.py` — cleaning, split creation, and split exports
- `scripts/train_model.py` — preprocessing, Random Forest tuning, evaluation, and model saving
- `artifacts/` — trained model, metrics, experiment results, and train/test splits
- `app.py` — Streamlit frontend
- `.github/workflows/pipeline.yml` — automated validation and training workflow
- `SuperKart_MLOps.ipynb` — executed project notebook

## Run locally
```bash
pip install -r requirements.txt
python scripts/validate_data.py
python -c "from scripts.data_prep import prepare_data; prepare_data('data/SuperKart.csv', 'artifacts/splits')"
python scripts/train_model.py
streamlit run app.py
```

## Streamlit Community Cloud deployment
1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and deploy the repository.
3. Set the main file path to `app.py` and select Python 3.11 in the advanced settings.
4. Ensure `artifacts/best_model.joblib` is committed to the repository.
5. Add the deployed app URL to the notebook's editable deployment-links cell.

## GitHub Actions
The workflow has two jobs: `prepare-data` validates the dataset, creates train/test splits, and uploads them as a GitHub Actions workflow artifact; `train-evaluate` downloads those splits, tunes and evaluates the model, saves artifacts, and commits refreshed artifacts to `main`. Enable Actions and allow GitHub Actions to have read/write repository permissions.

## Important interpretation note
The target is product-store sales total. Predictions are not time-indexed revenue forecasts. A time-series forecasting extension requires historical sales observations with a date or period field.
