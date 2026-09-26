import numpy as np
import matplotlib.pyplot as plt

# --- 1(a): 5th Order Newton's Interpolating Polynomial ---
T = np.array([0, 8, 16, 24, 32, 40], dtype=float)
O = np.array([14.621, 11.843, 9.870, 8.418, 7.305, 6.413], dtype=float)

def newton_coefficients(x, y):
    n = len(x)
    coef = np.zeros([n, n])
    coef[:,0] = y
    
    for j in range(1,n):
        for i in range(n-j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x[i+j] - x[i])
            
    return coef[0,:] # Returns the coefficients for the polynomial

coefficients = newton_coefficients(T, O)
print("Newton Interpolating Polynomial Coefficients:")
for i, c in enumerate(coefficients):
    print(f"a_{i} = {c:.6f}")


# --- 1(c): Gauss Elimination ---
def gauss_elimination(A, b):
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)])
    
    for i in range(n):
        # Pivot
        max_row = i + np.argmax(np.abs(M[i:, i]))
        M[[i, max_row]] = M[[max_row, i]]
        
        # Elimination
        for j in range(i + 1, n):
            factor = M[j, i] / M[i, i]
            M[j, i:] -= factor * M[i, i:]
            
    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - np.dot(M[i, i+1:n], x[i+1:n])) / M[i, i]
        
    return x


# --- 1(d): Plotting ---
T_plot = np.linspace(0, 40, 500)

def evaluate_newton(x_data, coef, x):
    n = len(x_data)
    p = coef[-1]
    for k in range(1, n):
        p = coef[n - 1 - k] + (x - x_data[n - 1 - k]) * p
    return p

O_newton = np.array([evaluate_newton(T, coefficients, t) for t in T_plot])

plt.figure(figsize=(10, 6))
plt.plot(T_plot, O_newton, label="5th Order Newton Polynomial", color="blue", linewidth=2)
plt.scatter(T, O, color="red", s=50, zorder=5, label="Given Data Points")
plt.title("Dissolved Oxygen vs Temperature: Newton's Interpolation & Spline")
plt.xlabel("Temperature T (°C)")
plt.ylabel("Dissolved Oxygen O (mg/L)")
plt.legend()
plt.grid(True)
plt.show()
