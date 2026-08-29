import numpy as np

def gauss_elimination_pivoting(A, b):
    n = len(b)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    for i in range(n):
        # Partial Pivoting
        max_row = i + np.argmax(np.abs(A[i:, i]))
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]

        # Forward Elimination
        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]

    # Back Substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x

if __name__ == "__main__":
    # System of equations for Q.2(b)
    A = [
        [ 2, -6, -1],
        [-3, -1,  7],
        [-8,  1, -2]
    ]
    b = [-38, -34, -20]
    
    roots = gauss_elimination_pivoting(A, b)
    print(f"Roots: x1 = {roots[0]:.2f}, x2 = {roots[1]:.2f}, x3 = {roots[2]:.2f}")
