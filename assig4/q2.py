import numpy as np

def cholesky_decomposition(A):
    n = len(A)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            sum1 = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = np.sqrt(A[i][i] - sum1)
            else:
                L[i][j] = (A[i][j] - sum1) / L[j][j]
    return L

C = np.array([[8, 20, 15], [20, 80, 50], [15, 50, 60]], dtype=float)
L_chol = cholesky_decomposition(C)

print("Cholesky Lower Triangular Matrix L:\n", L_chol)
