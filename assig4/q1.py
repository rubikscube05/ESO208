import numpy as np

# (a) LU Decomposition
def lu_decomposition(A):
    n = len(A)
    L = np.zeros((n, n))
    U = np.zeros((n, n))
    for i in range(n):
        L[i][i] = 1.0
        for k in range(i, n):
            U[i][k] = A[i][k] - sum(L[i][j] * U[j][k] for j in range(i))
        for k in range(i + 1, n):
            L[k][i] = (A[k][i] - sum(L[k][j] * U[j][i] for j in range(i))) / U[i][i]
    return L, U

# (b) Solve AX = B
def solve_lu(L, U, B):
    n = len(B)
    y = np.zeros(n)
    for i in range(n):
        y[i] = B[i] - sum(L[i][j] * y[j] for j in range(i))
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i+1, n))) / U[i][i]
    return x

# (c) Inverse of A
def inverse_lu(L, U):
    n = len(L)
    inv = np.zeros((n, n))
    I = np.eye(n)
    for i in range(n):
        inv[:, i] = solve_lu(L, U, I[:, i])
    return inv

# (d) Row-sum norm and condition number
def row_sum_norm(M):
    return max(np.sum(np.abs(M), axis=1))

A = np.array([[7, 2, -3], [2, 5, -3], [1, -1, -6]], dtype=float)
B = np.array([12, 18, -6], dtype=float)

L, U = lu_decomposition(A)
X = solve_lu(L, U, B)
A_inv = inverse_lu(L, U)
cond_num = row_sum_norm(A) * row_sum_norm(A_inv)

print("L Matrix:\n", L, "\nU Matrix:\n", U)
print("Solution X:\n", X)
print("Inverse of A:\n", A_inv)
print("Condition Number (row-sum norm):", cond_num)
