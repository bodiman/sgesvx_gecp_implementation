#!/usr/bin/env python3
"""
Test with a matrix that should really favor complete pivoting.
"""

import numpy as np
import lapack_solver

def test_problematic_matrix():
    """Test with a matrix where complete pivoting should clearly win."""
    print("Testing with a matrix designed to favor complete pivoting:")
    print("1e-8  1.0   1.0")
    print("1.0   1e-8  1.0") 
    print("1.0   1.0   1e-8")
    print()
    
    # Create a matrix where diagonal elements are tiny compared to off-diagonal
    A = np.array([
        [1e-8, 1.0,  1.0],
        [1.0,  1e-8, 1.0],
        [1.0,  1.0,  1e-8]
    ], dtype=np.float32)
    
    b = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    x_true = np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)
    
    print(f"A = {A}")
    print(f"b = {b}")
    print(f"x_true = {x_true}")
    print(f"Condition number: {np.linalg.cond(A):.2e}")
    print()
    
    # Test with our solvers
    n = 3
    nrhs = 1
    
    # Test sgesvx
    print("Testing sgesvx (partial pivoting):")
    try:
        a_sgesvx = np.asfortranarray(A.copy())
        af_sgesvx = np.asfortranarray(np.zeros_like(A))
        ipiv_sgesvx = np.zeros(n, dtype=np.int32)
        equed_sgesvx = np.array(['N'], dtype='c')
        r_sgesvx = np.zeros(n, dtype=np.float32)
        c_sgesvx = np.zeros(n, dtype=np.float32)
        b_sgesvx = np.asfortranarray(b.copy().reshape(-1, 1))
        x_sgesvx = np.asfortranarray(np.zeros_like(b_sgesvx))
        ferr_sgesvx = np.zeros(nrhs, dtype=np.float32)
        berr_sgesvx = np.zeros(nrhs, dtype=np.float32)
        work_sgesvx = np.zeros(4*n, dtype=np.float32)
        iwork_sgesvx = np.zeros(n, dtype=np.int32)

        rcond_sgesvx, info_sgesvx = lapack_solver.sgesvx(
            'N', 'N', n, nrhs, a_sgesvx, af_sgesvx, ipiv_sgesvx, equed_sgesvx, r_sgesvx, c_sgesvx, 
            b_sgesvx, x_sgesvx, ferr_sgesvx, berr_sgesvx, work_sgesvx, iwork_sgesvx
        )
        
        print(f"✅ sgesvx succeeded! info={info_sgesvx}")
        print(f"x = {x_sgesvx.flatten()}")
        print(f"Error vs true: {np.linalg.norm(x_sgesvx.flatten() - x_true):.2e}")
        print(f"Residual: {np.linalg.norm(A @ x_sgesvx.flatten() - b):.2e}")
        print(f"ipiv = {ipiv_sgesvx}")

    except Exception as e:
        print(f"❌ sgesvx exception: {e}")

    print()
    
    # Test sgesvx_gecp
    print("Testing sgesvx_gecp (complete pivoting):")
    try:
        a_gecp = np.asfortranarray(A.copy())
        af_gecp = np.asfortranarray(np.zeros_like(A))
        ipiv_gecp = np.zeros(n, dtype=np.int32)
        jpiv_gecp = np.zeros(n, dtype=np.int32)
        equed_gecp = np.array(['N'], dtype='c')
        r_gecp = np.zeros(n, dtype=np.float32)
        c_gecp = np.zeros(n, dtype=np.float32)
        b_gecp = np.asfortranarray(b.copy().reshape(-1, 1))
        x_gecp = np.asfortranarray(np.zeros_like(b_gecp))
        ferr_gecp = np.zeros(nrhs, dtype=np.float32)
        berr_gecp = np.zeros(nrhs, dtype=np.float32)
        work_gecp = np.zeros(4*n, dtype=np.float32)
        iwork_gecp = np.zeros(n, dtype=np.int32)

        rcond_gecp, info_gecp = lapack_solver.sgesvx_gecp(
            'N', 'N', n, nrhs, a_gecp, af_gecp, ipiv_gecp, jpiv_gecp, equed_gecp, r_gecp, c_gecp, 
            b_gecp, x_gecp, ferr_gecp, berr_gecp, work_gecp, iwork_gecp
        )
        
        print(f"✅ sgesvx_gecp succeeded! info={info_gecp}")
        print(f"x = {x_gecp.flatten()}")
        print(f"Error vs true: {np.linalg.norm(x_gecp.flatten() - x_true):.2e}")
        print(f"Residual: {np.linalg.norm(A @ x_gecp.flatten() - b):.2e}")
        print(f"ipiv = {ipiv_gecp}")
        print(f"jpiv = {jpiv_gecp}")
        if not np.array_equal(jpiv_gecp, np.arange(1, n + 1)):
            print("✅ Column pivoting occurred!")
        else:
            print("No column pivoting occurred")

    except Exception as e:
        print(f"❌ sgesvx_gecp exception: {e}")

if __name__ == "__main__":
    test_problematic_matrix()
