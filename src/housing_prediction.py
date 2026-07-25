import pandas as pd
import math, copy
import numpy as np
from sklearn.model_selection import train_test_split
from required_function import compute_cost, compute_gradient, gradient_descent
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, 'output')
os.makedirs(output_dir, exist_ok=True)

# Get the directory this script lives in
script_dir = os.path.dirname(os.path.abspath(__file__))

# Go up one level (out of src/), then into data/
csv_path = os.path.join(script_dir, '..', 'data', 'House_Rent_Dataset.csv')

df = pd.read_csv(csv_path)


# Assuming 'Rent' is the name of your target column:
def parse_floor(floor_str):
    floor_str = str(floor_str).strip()
    parts = floor_str.split(' out of ')
    
    # current floor
    if parts[0] == 'Ground':
        current = 0
    elif parts[0] in ('Upper Basement', 'Lower Basement'):
        current = -1
    else:
        current = int(parts[0])
    
    # total floors (if present)
    total = int(parts[1]) if len(parts) > 1 else current
    
    return pd.Series([current, total])

df[['current_floor', 'total_floors']] = df['Floor'].apply(parse_floor)
X = df.drop(['Rent', 'Area Locality', 'Posted On', 'Floor'], axis=1)
y = df['Rent']   
 
# # 1. Fill missing numerical values with median (if any exist)
X = X.fillna(X.median(numeric_only=True))

# 2. Convert text/categorical columns into numeric dummy variables
X = pd.get_dummies(X, drop_first=True)          # ONLY the target column
# print(X) 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mu = np.mean(X_train, axis=0)
sigma = np.std(X_train, axis=0)
epsilon = 1e-8

X_train_np = ((X_train - mu) / (sigma + epsilon)).to_numpy()
X_test_np  = ((X_test - mu) / (sigma + epsilon)).to_numpy()

# 1. Log-transform y FIRST, right after converting to numpy
y_train_log = np.log(y_train.to_numpy())
y_test_log  = np.log(y_test.to_numpy())

# 2. Compute mean/std of the LOG-transformed y (from training data only)
y_mu = np.mean(y_train_log)
y_sigma = np.std(y_train_log)

# 3. Scale the log values (same z-score approach as before)
y_train_scaled = (y_train_log - y_mu) / y_sigma
y_test_scaled  = (y_test_log - y_mu) / y_sigma

n = X_train_np.shape[1]
initial_w = np.zeros(n)
b_init = 0.0
iterations = 20000
alpha = 1e-3
# run gradient descent 
w_final, b_final, J_hist = gradient_descent(X_train_np, y_train_scaled, initial_w, b_init,
                                                    compute_cost, compute_gradient, 
                                                    alpha, iterations)
print(f"b,w found by gradient descent: {b_final:0.2f},{w_final} ")
print(J_hist)
print((J_hist[-2] - J_hist[-1]) / J_hist[-2])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(J_hist)
ax1.set_title("Cost vs. Iteration (full)")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Cost")

ax2.plot(J_hist[len(J_hist)//2:])  # second half only
ax2.set_title("Cost vs. Iteration (tail)")
ax2.set_xlabel("Iteration (second half)")
ax2.set_ylabel("Cost")

plt.tight_layout()
plt.show()


# Predict on test set — output is in "scaled log-rent" units
y_pred_scaled = np.dot(X_test_np, w_final) + b_final

# Step 1: undo z-score scaling → back to log-rent
y_pred_log = y_pred_scaled * y_sigma + y_mu

# Step 2: undo log → back to real rupees
y_pred_actual = np.exp(y_pred_log)

# Compare against the ORIGINAL (non-log) test rents
rmse = np.sqrt(np.mean((y_pred_actual - y_test.to_numpy()) ** 2))
print(f"Test RMSE: ₹{rmse:.2f}")

ss_res = np.sum((y_test.to_numpy() - y_pred_actual) ** 2)
ss_tot = np.sum((y_test.to_numpy() - np.mean(y_test.to_numpy())) ** 2)
r2 = 1 - ss_res / ss_tot
print(f"R²: {r2:.4f}")

plt.figure(figsize=(8, 8))
plt.scatter(y_test.to_numpy(), y_pred_actual, alpha=0.4, s=15, color='steelblue')
min_val = min(y_test.min(), y_pred_actual.min())
max_val = max(y_test.max(), y_pred_actual.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Actual Rent (₹, log scale)')
plt.ylabel('Predicted Rent (₹, log scale)')
plt.title('Predicted vs Actual Rent (log scale)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'predicted_vs_actual_log.png'), dpi=150)
plt.show()
