"""
Python wrapper for LAPACK linear system solvers with complete pivoting.

This module provides easy-to-use Python interfaces for:
- sgesvx: Standard LAPACK solver with partial pivoting
- sgesvx_gecp: Custom solver with complete pivoting
"""

import numpy as np
import lapack_solver  # This will be the compiled f2py module
from scipy.linalg import lapack  # For standard sgesvx

def solve_linear_system(A, B, use_complete_pivoting=False, trans='N', fact='N'):
    """
    Solve the linear system A*X = B or A^T*X = B.
    
    Parameters:
    -----------
    A : array_like, shape (n, n)
        Coefficient matrix
    B : array_like, shape (n, nrhs) or (n,)
        Right-hand side matrix/vector
    use_complete_pivoting : bool, optional
        If True, use complete pivoting (sgesvx_gecp)
        If False, use standard partial pivoting (sgesvx)
    trans : str, optional
        'N' for A*X = B, 'T' for A^T*X = B
    fact : str, optional
        'N' to factor the matrix, 'F' if already factored
    
    Returns:
    --------
    X : ndarray
        Solution matrix/vector
    info : dict
        Dictionary containing solver information:
        - 'info': exit status
        - 'rcond': reciprocal condition number
        - 'ferr': forward error bounds
        - 'berr': backward error bounds
        - 'ipiv': row pivot indices
        - 'jpiv': column pivot indices (complete pivoting only)
    """
    
    # Convert inputs to numpy arrays
    A = np.asarray(A, dtype=np.float32, order='F')
    B = np.asarray(B, dtype=np.float32, order='F')
    
    # Ensure B is 2D
    if B.ndim == 1:
        B = B.reshape(-1, 1)
    
    n = A.shape[0]
    nrhs = B.shape[1]
    
    # Validate inputs
    if A.shape[1] != n:
        raise ValueError("Matrix A must be square")
    if B.shape[0] != n:
        raise ValueError("Matrix B must have same number of rows as A")
    
    # Allocate arrays
    AF = A.copy()  # Factorized matrix
    X = np.zeros_like(B)  # Solution
    ipiv = np.zeros(n, dtype=np.int32)  # Row pivots
    jpiv = np.zeros(n, dtype=np.int32)  # Column pivots (for complete pivoting)
    R = np.ones(n, dtype=np.float32)  # Row scaling
    C = np.ones(n, dtype=np.float32)  # Column scaling
    ferr = np.zeros(nrhs, dtype=np.float32)  # Forward error bounds
    berr = np.zeros(nrhs, dtype=np.float32)  # Backward error bounds
    work = np.zeros(4*n, dtype=np.float32)  # Work array
    iwork = np.zeros(n, dtype=np.int32)  # Integer work array
    
    # Set parameters
    equed = 'N'  # No equilibration
    rcond = 0.0
    
    # Call the appropriate solver
    if use_complete_pivoting:
        info = lapack_solver.sgesvx_gecp(
            fact, trans, n, nrhs, A, n, AF, n, ipiv, jpiv,
            equed, R, C, B, n, X, n, rcond, ferr, berr,
            work, iwork
        )
        
        result_info = {
            'info': info,
            'rcond': rcond,
            'ferr': ferr.copy(),
            'berr': berr.copy(),
            'ipiv': ipiv.copy(),
            'jpiv': jpiv.copy()
        }
    else:
        # Use scipy's sgesvx for standard partial pivoting
        x, rcond, ferr, berr, info = lapack.sgesvx(
            A, B, trans=trans, fact=fact
        )
        X = x.T if x.ndim > 1 else x.reshape(-1, 1)
        
        result_info = {
            'info': info,
            'rcond': rcond,
            'ferr': ferr,
            'berr': berr,
            'ipiv': None  # scipy doesn't return ipiv directly
        }
    
    # Return solution as 1D if input was 1D
    if B.ndim == 1:
        X = X.flatten()
    
    return X, result_info

def compare_solvers(A, B, trans='N'):
    """
    Compare standard and complete pivoting solvers.
    
    Parameters:
    -----------
    A : array_like, shape (n, n)
        Coefficient matrix
    B : array_like, shape (n, nrhs) or (n,)
        Right-hand side matrix/vector
    trans : str, optional
        'N' for A*X = B, 'T' for A^T*X = B
    
    Returns:
    --------
    results : dict
        Dictionary containing results from both solvers
    """
    
    # Solve with standard partial pivoting
    X_partial, info_partial = solve_linear_system(A, B, use_complete_pivoting=False, trans=trans)
    
    # Solve with complete pivoting
    X_complete, info_complete = solve_linear_system(A, B, use_complete_pivoting=True, trans=trans)
    
    # Compute difference between solutions
    solution_diff = np.linalg.norm(X_partial - X_complete)
    
    return {
        'partial_pivoting': {
            'solution': X_partial,
            'info': info_partial
        },
        'complete_pivoting': {
            'solution': X_complete,
            'info': info_complete
        },
        'solution_difference': solution_diff
    }

# Example usage
if __name__ == "__main__":
    # Test with a simple 3x3 system
    A = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0],
                  [7.0, 8.0, 10.0]], dtype=np.float32)
    
    B = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    
    print("Testing LAPACK solvers...")
    print("Matrix A:")
    print(A)
    print("Right-hand side B:")
    print(B)
    print()
    
    # Test both solvers
    results = compare_solvers(A, B)
    
    print("Partial pivoting solution:")
    print(results['partial_pivoting']['solution'])
    print("Complete pivoting solution:")
    print(results['complete_pivoting']['solution'])
    print(f"Solution difference: {results['solution_difference']}")
    print()
    
    print("Partial pivoting info:")
    print(f"  INFO: {results['partial_pivoting']['info']['info']}")
    print(f"  RCOND: {results['partial_pivoting']['info']['rcond']}")
    print(f"  Row pivots: {results['partial_pivoting']['info']['ipiv']}")
    print()
    
    print("Complete pivoting info:")
    print(f"  INFO: {results['complete_pivoting']['info']['info']}")
    print(f"  RCOND: {results['complete_pivoting']['info']['rcond']}")
    print(f"  Row pivots: {results['complete_pivoting']['info']['ipiv']}")
    print(f"  Col pivots: {results['complete_pivoting']['info']['jpiv']}")
