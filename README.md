# IPL 2026 Prediction Model

This project predicts the outcome of IPL 2026 matches using 17 years of historical data, ELO ratings, and Monte Carlo simulations.

## Key Features (v5)
The latest version (v5) includes several critical improvements:
- **Rolling Features**: Fixed data leakage by computing ELO, H2H, and win rates incrementally.
- **Home Advantage**: Integrated venue-based features and team home-city mapping.
- **Dynamic Form**: Team form updates automatically after each match result.
- **Ensemble Modeling**: Uses a combination of Logistic Regression, Gradient Boosting, and HistGradientBoosting (XGBoost alternative) for maximum accuracy.
- **Monte Carlo Simulations**: Runs 10,000 simulations to determine the most likely champion.

## Accuracy
- **Model v5**: Achieved **55.8% accuracy** on 43 real IPL 2026 matches, correctly identifying several key upsets.

## How to Run
1. Install dependencies: `pip install pandas scikit-learn numpy`
2. Run the predictor: `python3 predict_v5_full.py`

## Latest Prediction
- **Champion**: Punjab Kings (37.5% chance)
- **Runner Up**: Sunrisers Hyderabad (31.0% chance)
