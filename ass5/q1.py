import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# Data for Q.1
x = np.array([0.5, 0.8, 1.5, 2.1, 5.4, 3.2, 1.8, 0.9, 2.2, 0.7, 
              4.3, 3.8, 4.7, 6.4, 4.1, 3.1, 2.7, 1.6, 0.6, 1.1])
y = np.array([5.12, 7.06, 8.65, 11.78, 26.37, 19.91, 10.57, 7.39, 10.99, 9.36, 
              22.35, 22.30, 24.08, 29.91, 20.25, 18.53, 15.25, 11.04, 7.25, 10.08])

n = len(x)

# --- (a) Estimate Parameters using Least Squares Regression ---
mean_x, mean_y = np.mean(x), np.mean(y)

# Calculating Covariance and Variance components
S_xy = np.sum((x - mean_x) * (y - mean_y))
S_xx = np.sum((x - mean_x)**2)

# Slope and Intercept
slope = S_xy / S_xx
intercept = mean_y - slope * mean_x

# Predictions and Residuals
y_pred = slope * x + intercept
residuals = y - y_pred

# Variance of residuals (Sum of Squared Residuals / (n - 2))
SSR = np.sum(residuals**2)
var_res = SSR / (n - 2)

print("--- (a) Linear Regression Parameters ---")
print(f"Slope (m): {slope:.4f}")
print(f"Intercept (c): {intercept:.4f}")
print(f"Variance of residuals: {var_res:.4f}")


# --- (b) and (c) Residual Independence and Distribution Plots ---
plt.figure(figsize=(12, 5))

# Plot (b) Residuals vs x (To evaluate Independence)
plt.subplot(1, 2, 1)
plt.scatter(x, residuals, color='blue', edgecolor='k', alpha=0.7)
plt.axhline(0, color='red', linestyle='--')
plt.title('Residuals vs x (Independence Check)')
plt.xlabel('x')
plt.ylabel('Residuals')
plt.grid(True, linestyle=':', alpha=0.6)

# Plot (c) Histogram of residuals (To evaluate Distribution)
plt.subplot(1, 2, 2)
plt.hist(residuals, bins=6, color='green', edgecolor='black', alpha=0.7)
plt.title('Histogram of Residuals (Distribution Check)')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.grid(axis='y', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()


# --- (d) Calculate the Coefficient of Determination (R^2) ---
# Total Sum of Squares
SST = np.sum((y - mean_y)**2)
r_squared = 1 - (SSR / SST)

print("\n--- (d) Coefficient of Determination ---")
print(f"R-squared: {r_squared:.4f}")


# --- (e) Prediction for x = 7 and 90% Confidence Interval ---
x_new = 7
y_new_pred = slope * x_new + intercept

# Standard error of the prediction for a specific x_0
se_pred = np.sqrt(var_res * (1 + 1/n + ((x_new - mean_x)**2) / S_xx))

# t-critical value for 90% CI and degrees of freedom = n - 2
alpha = 0.10
t_crit = stats.t.ppf(1 - alpha/2, df=n-2)

margin_error = t_crit * se_pred
ci_lower = y_new_pred - margin_error
ci_upper = y_new_pred + margin_error

print("\n--- (e) Prediction and Confidence Interval for x = 7 ---")
print(f"Predicted y for x = 7: {y_new_pred:.4f}")
print(f"90% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
