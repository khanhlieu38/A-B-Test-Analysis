# Airbnb A/B Testing Project

This project analyzes whether `Entire home/apt` listings outperform `Private room` listings on a booking proxy metric (`reviews_per_month`) using the Airbnb listings dataset.

## Project Structure

```text
AB-Testing-AirBNB-Project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_experiment_design.ipynb
│   ├── 04_analysis.ipynb
│   ├── 05_advanced.ipynb
│   └── 06_report.ipynb
├── src/
│   ├── __init__.py
│   └── ab_test_utils.py
├── reports/
├── README.md
├── requirements.txt
└── .gitignore
```

## Recommended Workflow

1. Create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Run [notebooks/01_data_loading.ipynb](C:/Users/khanh/OneDrive/Documents/GitHub/AB-Testing-AirBNB-Project/notebooks/01_data_loading.ipynb) to load raw data and create `data/processed/listings_cleaned.csv`.
4. Continue through notebooks `02` to `06` in order.

## Notes

- Raw source files belong in `data/raw/`.
- Derived datasets should be saved in `data/processed/`.
- Figures exported from notebooks should be saved in `reports/`.
- Reusable statistical helpers live in `src/ab_test_utils.py`.
