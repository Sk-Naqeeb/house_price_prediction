# House Rent Prediction

A linear regression model built **from scratch** (using NumPy and manual gradient descent) to predict monthly house rent from property features, with a Random Forest baseline for comparison.

## Overview

This project predicts rental prices for houses/apartments across five Indian cities using a custom-implemented gradient descent algorithm — no `sklearn.linear_model` shortcuts for the core model. The goal was to understand the mechanics of linear regression end-to-end: cost functions, gradients, convergence, and the preprocessing decisions that make or break a model's performance.

## Dataset

- **Source:** [House Rent Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset) (Kaggle)
- **Size:** ~4,700 property listings across Mumbai, Delhi, Kolkata, Chennai, and Hyderabad
- **Target:** `Rent` (monthly rent in ₹)
- **Features used:** BHK, Size, Bathroom, Floor (parsed into current/total), Area Type, City, Furnishing Status, Tenant Preferred, Point of Contact

## Key Preprocessing Decisions

Getting from a broken model (R² = -0.39) to a working one (R² = 0.75) came down to a few important choices:

1. **Dropped `Area Locality`.** This column had 2,000+ unique values, which exploded into thousands of sparse one-hot columns when dummy-encoded — most appearing only once or twice in the dataset. This caused severe overfitting and was the single biggest fix. `City` retains location signal at a more learnable granularity.

2. **Dropped `Posted On`.** Exact listing dates (one-hot encoded into ~80 columns) added noise without meaningful predictive signal for a ~2.5 month data collection window.

3. **Parsed `Floor` into numeric columns.** Instead of dummy-encoding the raw string (`"4 out of 12"`), it's split into `current_floor` and `total_floors` — two clean numeric features instead of ~500 sparse dummies.

4. **Log-transformed `Rent`.** Rent is heavily right-skewed (median ₹16,000 vs. mean ₹35,151, with a max of ₹35,00,000). Training on `log(Rent)` prevents squared-error loss from being dominated by a handful of extremely expensive listings.

5. **Z-score normalized all features (and the log-target)**, which was essential for gradient descent to converge in a reasonable number of iterations with a stable learning rate.

## Approach

- **Model:** Batch gradient descent implemented manually (`compute_cost`, `compute_gradient`, `gradient_descent` — see `src/grad_function_2.py`)
- **Training:** ~20,000 iterations, `alpha = 1e-4` on standardized, log-transformed targets
- **Convergence:** Verified via cost-vs-iteration plots; final relative cost change < `5e-5` between iterations
- **Evaluation:** RMSE and R² on a held-out 20% test set, with predictions converted back to real rupees (undo z-score scaling, then `exp()` to reverse the log transform)

## Results

| Model | R² | RMSE |
|---|---|---|
| Linear Regression (from scratch, gradient descent) | **0.7472** | ₹31,741 |
| Random Forest (scikit-learn, default params) | 0.6956 | — |

The custom linear regression model slightly outperformed an out-of-the-box Random Forest — a good reminder that careful feature engineering and preprocessing often matter more than model complexity, especially on a dataset with strong underlying linear structure (rent scales fairly proportionally with size, BHK, etc.).

![Predicted vs Actual Rent](outputs/predicted_vs_actual_log.png)

## Project Structure

```
house-rent-prediction/
├── data/
│   └── House_Rent_Dataset.csv
├── src/
│   ├── data_set.py          # Data loading, preprocessing, training pipeline
│   └── grad_function_2.py   # Cost function, gradient computation, gradient descent
├── outputs/
│   └── predicted_vs_actual_log.png
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/YOUR_USERNAME/house-rent-prediction.git
cd house-rent-prediction
pip install -r requirements.txt
python src/data_set.py
```

## Possible Next Steps

- Target-encode `Area Locality` instead of dropping it, to recover some location signal without the dimensionality explosion
- Tune Random Forest / try Gradient Boosting to see if a nonlinear model can meaningfully beat the linear baseline
- Add cross-validation instead of a single train/test split for more robust performance estimates

## Tech Stack

Python · NumPy · pandas · scikit-learn · Matplotlib
