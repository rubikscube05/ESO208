import numpy as np
import matplotlib.pyplot as plt

T_val = 1.0
t = np.linspace(0.001, T_val - 0.001, 1000)
t = t[np.abs(t - T_val/2) > 0.005]
C_t = np.abs((2 * np.pi * t / T_val) / np.tan(2 * np.pi * t / T_val))

plt.figure(figsize=(8, 5))
plt.plot(t, C_t, label='Condition Number C(t)', color='blue')
plt.axvline(x=T_val/2, color='red', linestyle='--', label='Asymptote at t = T/2')
plt.title('Condition Number of y(t) = sin(2πt/T) for 0 ≤ t ≤ T')
plt.xlabel('Time (t)')
plt.ylabel('Condition Number C(t)')
plt.ylim(0, 50)
plt.legend()
plt.grid(True)
plt.show()
