import math

def f(x):
    return math.exp((x-1)**2) - 1

def secant_method(x_prev, x_curr, tol=1e-6, max_iter=100):
    print("Standard Secant Method:")
    for i in range(max_iter):
        f_prev = f(x_prev)
        f_curr = f(x_curr)
        if f_curr - f_prev == 0:
            print("Division by zero")
            break
        
        x_next = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        print(f"Iteration {i+1}: x = {x_next:.6f}")
        
        if abs(x_next - x_curr) < tol:
            return x_next
        x_prev, x_curr = x_curr, x_next
    return x_curr

def modified_secant_method(x_prev, x_curr, m=2, tol=1e-6, max_iter=100):
    print("\nModified Secant Method (m=2):")
    for i in range(max_iter):
        f_prev = f(x_prev)
        f_curr = f(x_curr)
        if f_curr - f_prev == 0:
            print("Division by zero")
            break
            
        x_next = x_curr - m * f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        print(f"Iteration {i+1}: x = {x_next:.6f}")
        
        if abs(x_next - x_curr) < tol:
            return x_next
        x_prev, x_curr = x_curr, x_next
    return x_curr

if __name__ == "__main__":
    x_minus_1 = -0.5
    x_0 = 0.0
    secant_method(x_minus_1, x_0)
    modified_secant_method(x_minus_1, x_0)
