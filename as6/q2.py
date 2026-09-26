import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 2(a): Discrete Fourier Transform ---
# Assuming 'assignment6.xlsx' has a column named 'Flow'
# df = pd.read_excel('assignment6.xlsx')
# x = df['Flow'].values

# Example placeholder using random generated flows for the 114 years 
# (Replace this with the file load block above in your actual script)
N = 114 
np.random.seed(42)
x = np.random.rand(N) * 100 + 50 

def compute_dft(x):
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        sum_val = 0.0
        for t in range(N):
            angle = 2 * np.pi * k * (t + 1) / N
            sum_val += x[t] * np.complex(np.cos(angle), -np.sin(angle))
        X[k] = sum_val
    return X

X_k = compute_dft(x)

# --- 2(b): Power vs Frequency Plot ---
frequencies = np.arange(N) / N
power = np.abs(X_k)**2

plt.figure(figsize=(10, 6))
plt.plot(frequencies[:N//2], power[:N//2], color="purple", marker="o")
plt.title("Power Spectrum vs Frequency")
plt.xlabel("Frequency")
plt.ylabel("Power")
plt.grid(True)
plt.show()

# --- 2(c): Three Most Dominant Frequencies ---
positive_freqs = frequencies[1:N//2]
positive_power = power[1:N//2]

# Finding indices of the top 3 power values
top_indices = np.argsort(positive_power)[-3:][::-1]
dominant_frequencies = positive_freqs[top_indices]

print("The three most dominant frequencies are:")
for idx, freq in enumerate(dominant_frequencies):
    print(f"{idx+1}. Frequency: {freq:.4f} (Power: {positive_power[top_indices[idx]]:.2f})")
