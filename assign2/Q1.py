import math

def f_temp(T):
    """
    Function to find the root of: f(T) = ln(Osf_calc) - ln(10) = 0
    where Ta = T + 273.15
    """
    Ta = T + 273.15
    Osf_target = 10.0
    
    term1 = -139.34411
    term2 = (1.575701e5) / Ta
    term3 = (6.642308e7) / (Ta**2)
    term4 = (1.243800e10) / (Ta**3)
    term5 = (8.621949e11) / (Ta**4)
    
    ln_Osf = term1 + term2 - term3 + term4 - term5
    
    return ln_Osf - math.log(Osf_target)

def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """
    Finds the root of function f within the bracket [a, b].
    """
    if f(a) * f(b) >= 0:
        print("Bisection method fails. Root is not bracketed.")
        return None
    
    print(f"{'Iter':<5} | {'a':<10} | {'b':<10} | {'c (Root)':<10} | {'f(c)':<12}")
    print("-" * 55)
    
    for i in range(max_iter):
        c = (a + b) / 2.0
        fc = f(c)
        
        print(f"{i+1:<5} | {a:<10.5f} | {b:<10.5f} | {c:<10.5f} | {fc:<12.5e}")
        
        # Check if the result is within the accepted tolerance
        if abs(fc) < tol or (b - a) / 2.0 < tol:
            return c
        
        # Narrow the bracket
        if f(c) * f(a) < 0:
            b = c
        else:
            a = c
            
    print("Maximum iterations reached.")
    return c

# Execute Q1
print("--- Q.1 Bisection Method Execution ---")
root_T = bisection_method(f_temp, 0.0, 40.0)
if root_T is not None:
    print(f"\nResult: The freshwater temperature is approximately {root_T:.4f} °C\n")
