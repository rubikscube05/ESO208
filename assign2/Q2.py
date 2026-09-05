import math
def f_depth(y):
    """
    Target function: f(y) = (sqrt(S) * (By)^(5/3)) / (n * (B + 2y)^(2/3)) - Q = 0
    """
    B, S, n, Q = 20.0, 0.0002, 0.03, 5.0
    
    numerator = math.sqrt(S) * ((B * y)**(5/3))
    denominator = n * ((B + 2 * y)**(2/3))
    
    return (numerator / denominator) - Q

def df_depth(y):
    """
    Analytical derivative of f_depth(y) with respect to y.
    Using quotient rule: (U'V - UV') / V^2
    """
    B, S, n = 20.0, 0.0002, 0.03
    
    # U = (By)^(5/3), V = (B + 2y)^(2/3)
    U = (B * y)**(5/3)
    V = (B + 2 * y)**(2/3)
    
    # dU/dy and dV/dy
    dU_dy = (5/3) * ((B * y)**(2/3)) * B
    dV_dy = (2/3) * ((B + 2 * y)**(-1/3)) * 2
    
    C = math.sqrt(S) / n
    
    derivative = C * ((dU_dy * V - U * dV_dy) / (V**2))
    return derivative

def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    """
    Finds the root of function f starting from initial guess x0.
    """
    x = x0
    
    print(f"{'Iter':<5} | {'y (Depth)':<10} | {'f(y)':<12} | {'Error':<10}")
    print("-" * 45)
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-12:
            print("Derivative is zero. Newton-Raphson fails.")
            return None
            
        x_new = x - fx / dfx
        error = abs(x_new - x)
        
        print(f"{i+1:<5} | {x_new:<10.5f} | {fx:<12.5e} | {error:<10.5e}")
        
        if error < tol:
            return x_new
            
        x = x_new
        
    print("Maximum iterations reached.")
    return x

# Execute Q2
print("--- Q.2 Newton-Raphson Method Execution ---")
initial_guess = 1.0 # 1 meter is a reasonable starting guess for flow depth
root_y = newton_raphson(f_depth, df_depth, initial_guess)
if root_y is not None:
    print(f"\nResult: The flow depth is approximately {root_y:.4f} m")
