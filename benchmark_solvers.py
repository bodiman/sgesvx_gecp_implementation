#!/usr/bin/env python3
"""
Benchmark script comparing sgesvx (partial pivoting) vs sgesvx_gecp (complete pivoting)
for randomly generated linear systems of varying sizes.
"""

import numpy as np
import time
from typing import Dict, List, Tuple
import sys
import os

# Try to import matplotlib, but don't fail if it's not available
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib not available - plots will be skipped")

# Import our custom LAPACK solvers
try:
    import lapack_solver
    print("✅ Successfully imported custom LAPACK solvers")
except ImportError as e:
    print(f"❌ Failed to import custom LAPACK solvers: {e}")
    print("Please run the build script first: ./simple_build.sh")
    sys.exit(1)

# Import standard LAPACK for comparison (optional)
try:
    from scipy.linalg import lapack as scipy_lapack
    HAS_SCIPY = True
    print("✅ Successfully imported SciPy LAPACK")
except ImportError as e:
    HAS_SCIPY = False
    print(f"⚠️  SciPy not available: {e}")
    print("   (This is optional - we'll use our custom solvers only)")


def generate_random_system(n: int, condition_number: float = 1e6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a random linear system A*x = b with specified condition number.
    
    Args:
        n: Size of the system (n x n matrix)
        condition_number: Desired condition number of the matrix
        
    Returns:
        A: Random n x n matrix with specified condition number
        b: Random right-hand side vector
    """
    # Generate random matrix
    A = np.random.randn(n, n).astype(np.float32)
    
    # Create a matrix with specified condition number
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s = np.linspace(condition_number, 1.0, n).astype(np.float32)
    A = (U * s) @ Vt
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true


def generate_ill_conditioned_matrix(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a more challenging version of the classic ill-conditioned matrix pattern:
    1e-8  1.0   1.0
    -1.0  1e-8  1.0  
    -1.0 -1.0   1e-8
    
    This matrix is problematic for partial pivoting because the diagonal elements
    are much smaller than the off-diagonal elements, making it ill-conditioned.
    
    Args:
        n: Size of the system (n x n matrix)
        
    Returns:
        A: Ill-conditioned n x n matrix
        b: Right-hand side vector
        x_true: True solution
    """
    # Create a more challenging ill-conditioned matrix pattern
    A = np.zeros((n, n), dtype=np.float32)
    
    # Fill the matrix with the pattern
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i, j] = 1e-8  # Very small diagonal elements
            elif i < j:
                A[i, j] = 1.0   # Upper triangular part
            else:
                A[i, j] = -1.0  # Lower triangular part
    
    # Generate a solution and compute RHS
    x_true = np.ones(n, dtype=np.float32)  # Simple solution
    b = A @ x_true
    
    return A, b, x_true


def solve_with_sgesvx(A: np.ndarray, b: np.ndarray) -> Dict:
    """
    Solve linear system using standard sgesvx (partial pivoting).
    
    Returns:
        Dictionary with solution, timing, and error information
    """
    n = A.shape[0]
    nrhs = 1
    
    # Prepare arrays with Fortran ordering
    a = np.asfortranarray(A.copy())
    af = np.asfortranarray(np.zeros_like(A))
    ipiv = np.zeros(n, dtype=np.int32)
    equed = np.array(['N'], dtype='c')
    r = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    b_copy = np.asfortranarray(b.copy().reshape(-1, 1))
    x = np.asfortranarray(np.zeros_like(b_copy))
    ferr = np.zeros(nrhs, dtype=np.float32)
    berr = np.zeros(nrhs, dtype=np.float32)
    work = np.zeros(4*n, dtype=np.float32)
    iwork = np.zeros(n, dtype=np.int32)
    
    # Time the solve
    start_time = time.perf_counter()
    
    try:
        rcond, info = lapack_solver.sgesvx(
            'N',  # fact: 'N' for new factorization
            'N',  # trans: 'N' for no transpose
            n, nrhs, a, af, ipiv, equed, r, c, 
            b_copy, x, ferr, berr, work, iwork
        )
        
        solve_time = time.perf_counter() - start_time
        
        if info != 0:
            return {
                'success': False,
                'info': info,
                'time': solve_time,
                'error': f"LAPACK error code: {info}"
            }
        
        return {
            'success': True,
            'x': x.flatten(),
            'time': solve_time,
            'rcond': rcond,
            'forward_error': ferr[0],
            'backward_error': berr[0],
            'info': info
        }
        
    except Exception as e:
        return {
            'success': False,
            'time': time.perf_counter() - start_time,
            'error': str(e)
        }


def solve_with_sgesvx_gecp(A: np.ndarray, b: np.ndarray) -> Dict:
    """
    Solve linear system using sgesvx_gecp (complete pivoting).
    
    Returns:
        Dictionary with solution, timing, and error information
    """
    n = A.shape[0]
    nrhs = 1
    
    # Prepare arrays with Fortran ordering
    a = np.asfortranarray(A.copy())
    af = np.asfortranarray(np.zeros_like(A))
    ipiv = np.zeros(n, dtype=np.int32)
    jpiv = np.zeros(n, dtype=np.int32)  # Additional for complete pivoting
    equed = np.array(['N'], dtype='c')
    r = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    b_copy = np.asfortranarray(b.copy().reshape(-1, 1))
    x = np.asfortranarray(np.zeros_like(b_copy))
    ferr = np.zeros(nrhs, dtype=np.float32)
    berr = np.zeros(nrhs, dtype=np.float32)
    work = np.zeros(4*n, dtype=np.float32)
    iwork = np.zeros(n, dtype=np.int32)
    
    # Time the solve
    start_time = time.perf_counter()
    
    try:
        rcond, info = lapack_solver.sgesvx_gecp(
            'N',  # fact: 'N' for new factorization
            'N',  # trans: 'N' for no transpose
            n, nrhs, a, af, ipiv, jpiv, equed, r, c, 
            b_copy, x, ferr, berr, work, iwork
        )
        
        solve_time = time.perf_counter() - start_time
        
        if info != 0:
            return {
                'success': False,
                'info': info,
                'time': solve_time,
                'error': f"LAPACK error code: {info}"
            }
        
        return {
            'success': True,
            'x': x.flatten(),
            'time': solve_time,
            'rcond': rcond,
            'forward_error': ferr[0],
            'backward_error': berr[0],
            'info': info
        }
        
    except Exception as e:
        return {
            'success': False,
            'time': time.perf_counter() - start_time,
            'error': str(e)
        }


def calculate_errors(x_computed: np.ndarray, x_true: np.ndarray, A: np.ndarray, b: np.ndarray) -> Dict:
    """
    Calculate forward and backward errors for the computed solution.
    
    Args:
        x_computed: Computed solution
        x_true: True solution
        A: Coefficient matrix
        b: Right-hand side vector
        
    Returns:
        Dictionary with error metrics
    """
    # Forward error: ||x_computed - x_true|| / ||x_true||
    forward_error = np.linalg.norm(x_computed - x_true) / np.linalg.norm(x_true)
    
    # Backward error: ||A*x_computed - b|| / (||A|| * ||x_computed|| + ||b||)
    residual = A @ x_computed - b
    backward_error = np.linalg.norm(residual) / (np.linalg.norm(A) * np.linalg.norm(x_computed) + np.linalg.norm(b))
    
    # Relative residual
    relative_residual = np.linalg.norm(residual) / np.linalg.norm(b)
    
    return {
        'forward_error': forward_error,
        'backward_error': backward_error,
        'relative_residual': relative_residual,
        'residual_norm': np.linalg.norm(residual)
    }


def run_benchmark(max_size: int = 30, num_trials: int = 10, condition_numbers: List[float] = None, include_ill_conditioned: bool = True) -> Dict:
    """
    Run comprehensive benchmark comparing both solvers.
    
    Args:
        max_size: Maximum system size to test
        num_trials: Number of trials per system size
        condition_numbers: List of condition numbers to test
        include_ill_conditioned: Whether to include the special ill-conditioned matrix
        
    Returns:
        Dictionary with benchmark results
    """
    if condition_numbers is None:
        condition_numbers = [1e2, 1e4, 1e6, 1e8]
    
    sizes = list(range(5, max_size + 1, 5))  # Test sizes: 5, 10, 15, ..., max_size
    
    results = {
        'sizes': sizes,
        'condition_numbers': condition_numbers,
        'sgesvx': {size: {cond: [] for cond in condition_numbers} for size in sizes},
        'sgesvx_gecp': {size: {cond: [] for cond in condition_numbers} for size in sizes},
        'ill_conditioned': {
            'sgesvx': {size: [] for size in sizes},
            'sgesvx_gecp': {size: [] for size in sizes}
        }
    }
    
    total_tests = len(sizes) * len(condition_numbers) * num_trials * 2
    if include_ill_conditioned:
        total_tests += len(sizes) * 2  # One test per size for each solver
    
    test_count = 0
    
    print(f"Running benchmark: {len(sizes)} sizes × {len(condition_numbers)} conditions × {num_trials} trials × 2 solvers")
    if include_ill_conditioned:
        print(f"Plus {len(sizes)} ill-conditioned matrix tests")
    print(f"Total tests: {total_tests}")
    print("-" * 60)
    
    for size in sizes:
        print(f"\nTesting size {size}×{size}:")
        
        # Test random matrices with different condition numbers
        for cond_num in condition_numbers:
            print(f"  Condition number: {cond_num:.0e}")
            
            for trial in range(num_trials):
                test_count += 1
                if test_count % 20 == 0:
                    print(f"    Progress: {test_count}/{total_tests} ({100*test_count/total_tests:.1f}%)")
                
                # Generate random system
                A, b, x_true = generate_random_system(size, cond_num)
                
                # Test sgesvx
                result_sgesvx = solve_with_sgesvx(A, b)
                if result_sgesvx['success']:
                    errors = calculate_errors(result_sgesvx['x'], x_true, A, b)
                    result_sgesvx.update(errors)
                
                # Test sgesvx_gecp
                result_gecp = solve_with_sgesvx_gecp(A, b)
                if result_gecp['success']:
                    errors = calculate_errors(result_gecp['x'], x_true, A, b)
                    result_gecp.update(errors)
                
                # Store results
                results['sgesvx'][size][cond_num].append(result_sgesvx)
                results['sgesvx_gecp'][size][cond_num].append(result_gecp)
        
        # Test the special ill-conditioned matrix
        if include_ill_conditioned:
            print(f"  Special ill-conditioned matrix:")
            test_count += 2
            
            try:
                A, b, x_true = generate_ill_conditioned_matrix(size)
                cond_num = np.linalg.cond(A)
                print(f"    Condition number: {cond_num:.2e}")
                
                # Test sgesvx
                result_sgesvx = solve_with_sgesvx(A, b)
                if result_sgesvx['success']:
                    errors = calculate_errors(result_sgesvx['x'], x_true, A, b)
                    result_sgesvx.update(errors)
                    result_sgesvx['condition_number'] = cond_num
                
                # Test sgesvx_gecp
                result_gecp = solve_with_sgesvx_gecp(A, b)
                if result_gecp['success']:
                    errors = calculate_errors(result_gecp['x'], x_true, A, b)
                    result_gecp.update(errors)
                    result_gecp['condition_number'] = cond_num
                
                # Store results
                results['ill_conditioned']['sgesvx'][size].append(result_sgesvx)
                results['ill_conditioned']['sgesvx_gecp'][size].append(result_gecp)
                
            except Exception as e:
                print(f"    ❌ Error with ill-conditioned matrix: {e}")
    
    print(f"\n✅ Benchmark completed! ({test_count}/{total_tests} tests)")
    return results


def analyze_results(results: Dict) -> None:
    """
    Analyze and display benchmark results.
    """
    print("\n" + "="*80)
    print("BENCHMARK RESULTS ANALYSIS")
    print("="*80)
    
    sizes = results['sizes']
    condition_numbers = results['condition_numbers']
    
    # Summary statistics
    print("\n📊 SUMMARY STATISTICS")
    print("-" * 40)
    
    for size in sizes:
        print(f"\nMatrix size: {size}×{size}")
        
        for cond_num in condition_numbers:
            print(f"  Condition number: {cond_num:.0e}")
            
            # sgesvx results
            sgesvx_results = results['sgesvx'][size][cond_num]
            successful_sgesvx = [r for r in sgesvx_results if r['success']]
            
            # sgesvx_gecp results  
            gecp_results = results['sgesvx_gecp'][size][cond_num]
            successful_gecp = [r for r in gecp_results if r['success']]
            
            if successful_sgesvx and successful_gecp:
                # Timing comparison
                sgesvx_times = [r['time'] for r in successful_sgesvx]
                gecp_times = [r['time'] for r in successful_gecp]
                
                avg_time_sgesvx = np.mean(sgesvx_times)
                avg_time_gecp = np.mean(gecp_times)
                speedup = avg_time_sgesvx / avg_time_gecp
                
                # Error comparison
                sgesvx_forward_errors = [r['forward_error'] for r in successful_sgesvx]
                gecp_forward_errors = [r['forward_error'] for r in successful_gecp]
                
                avg_forward_sgesvx = np.mean(sgesvx_forward_errors)
                avg_forward_gecp = np.mean(gecp_forward_errors)
                
                print(f"    sgesvx:      {avg_time_sgesvx*1000:.2f}ms avg, {avg_forward_sgesvx:.2e} forward error")
                print(f"    sgesvx_gecp: {avg_time_gecp*1000:.2f}ms avg, {avg_forward_gecp:.2e} forward error")
                print(f"    Speedup:     {speedup:.2f}x {'(sgesvx faster)' if speedup > 1 else '(gecp faster)'}")
                
                # Accuracy comparison
                if avg_forward_gecp < avg_forward_sgesvx:
                    accuracy_improvement = avg_forward_sgesvx / avg_forward_gecp
                    print(f"    Accuracy:    GECP {accuracy_improvement:.2f}x more accurate")
                else:
                    accuracy_improvement = avg_forward_gecp / avg_forward_sgesvx
                    print(f"    Accuracy:    sgesvx {accuracy_improvement:.2f}x more accurate")
            else:
                print(f"    ⚠️  Some solves failed (sgesvx: {len(successful_sgesvx)}/{len(sgesvx_results)}, gecp: {len(successful_gecp)}/{len(gecp_results)})")
    
    # Analyze ill-conditioned matrix results
    if 'ill_conditioned' in results:
        print(f"\n" + "="*60)
        print("ILL-CONDITIONED MATRIX RESULTS")
        print("="*60)
        
        for size in sizes:
            sgesvx_results = results['ill_conditioned']['sgesvx'][size]
            gecp_results = results['ill_conditioned']['sgesvx_gecp'][size]
            
            if sgesvx_results and gecp_results:
                sgesvx_result = sgesvx_results[0]  # Only one test per size
                gecp_result = gecp_results[0]
                
                if sgesvx_result['success'] and gecp_result['success']:
                    print(f"\nSize {size}×{size}:")
                    print(f"  Condition number: {sgesvx_result['condition_number']:.2e}")
                    print(f"  sgesvx:      {sgesvx_result['time']*1000:.2f}ms, {sgesvx_result['forward_error']:.2e} forward error")
                    print(f"  sgesvx_gecp: {gecp_result['time']*1000:.2f}ms, {gecp_result['forward_error']:.2e} forward error")
                    
                    # Accuracy comparison
                    if sgesvx_result['forward_error'] == 0 and gecp_result['forward_error'] == 0:
                        print(f"  Both solvers achieved perfect accuracy!")
                    elif gecp_result['forward_error'] < sgesvx_result['forward_error']:
                        accuracy_improvement = sgesvx_result['forward_error'] / gecp_result['forward_error']
                        print(f"  🎯 GECP is {accuracy_improvement:.2f}x more accurate!")
                    else:
                        accuracy_improvement = gecp_result['forward_error'] / sgesvx_result['forward_error']
                        print(f"  sgesvx is {accuracy_improvement:.2f}x more accurate")
                    
                    # Speed comparison
                    speedup = sgesvx_result['time'] / gecp_result['time']
                    print(f"  Speed: {speedup:.2f}x {'(sgesvx faster)' if speedup > 1 else '(gecp faster)'}")
                else:
                    print(f"\nSize {size}×{size}: ⚠️  Some solves failed")


def create_plots(results: Dict) -> None:
    """
    Create visualization plots of the benchmark results.
    """
    if not HAS_MATPLOTLIB:
        print("⚠️  matplotlib not available, skipping plots")
        return
        
    print("\n📈 Creating plots...")
    
    sizes = results['sizes']
    condition_numbers = results['condition_numbers']
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('LAPACK Solver Benchmark: sgesvx vs sgesvx_gecp', fontsize=16)
    
    # Plot 1: Timing comparison
    ax1 = axes[0, 0]
    for cond_num in condition_numbers:
        sgesvx_times = []
        gecp_times = []
        
        for size in sizes:
            sgesvx_results = [r for r in results['sgesvx'][size][cond_num] if r['success']]
            gecp_results = [r for r in results['sgesvx_gecp'][size][cond_num] if r['success']]
            
            if sgesvx_results and gecp_results:
                sgesvx_times.append(np.mean([r['time'] for r in sgesvx_results]) * 1000)
                gecp_times.append(np.mean([r['time'] for r in gecp_results]) * 1000)
            else:
                sgesvx_times.append(np.nan)
                gecp_times.append(np.nan)
        
        ax1.plot(sizes, sgesvx_times, 'o-', label=f'sgesvx (κ={cond_num:.0e})', alpha=0.7)
        ax1.plot(sizes, gecp_times, 's-', label=f'sgesvx_gecp (κ={cond_num:.0e})', alpha=0.7)
    
    ax1.set_xlabel('Matrix Size')
    ax1.set_ylabel('Time (ms)')
    ax1.set_title('Runtime Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Forward error comparison
    ax2 = axes[0, 1]
    for cond_num in condition_numbers:
        sgesvx_errors = []
        gecp_errors = []
        
        for size in sizes:
            sgesvx_results = [r for r in results['sgesvx'][size][cond_num] if r['success']]
            gecp_results = [r for r in results['sgesvx_gecp'][size][cond_num] if r['success']]
            
            if sgesvx_results and gecp_results:
                sgesvx_errors.append(np.mean([r['forward_error'] for r in sgesvx_results]))
                gecp_errors.append(np.mean([r['forward_error'] for r in gecp_results]))
            else:
                sgesvx_errors.append(np.nan)
                gecp_errors.append(np.nan)
        
        ax2.plot(sizes, sgesvx_errors, 'o-', label=f'sgesvx (κ={cond_num:.0e})', alpha=0.7)
        ax2.plot(sizes, gecp_errors, 's-', label=f'sgesvx_gecp (κ={cond_num:.0e})', alpha=0.7)
    
    ax2.set_xlabel('Matrix Size')
    ax2.set_ylabel('Forward Error')
    ax2.set_title('Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    # Plot 3: Speedup ratio
    ax3 = axes[1, 0]
    for cond_num in condition_numbers:
        speedups = []
        
        for size in sizes:
            sgesvx_results = [r for r in results['sgesvx'][size][cond_num] if r['success']]
            gecp_results = [r for r in results['sgesvx_gecp'][size][cond_num] if r['success']]
            
            if sgesvx_results and gecp_results:
                avg_time_sgesvx = np.mean([r['time'] for r in sgesvx_results])
                avg_time_gecp = np.mean([r['time'] for r in gecp_results])
                speedup = avg_time_sgesvx / avg_time_gecp
                speedups.append(speedup)
            else:
                speedups.append(np.nan)
        
        ax3.plot(sizes, speedups, 'o-', label=f'κ={cond_num:.0e}', alpha=0.7)
    
    ax3.axhline(y=1, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Matrix Size')
    ax3.set_ylabel('Speedup (sgesvx/gecp)')
    ax3.set_title('Speedup Ratio')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Accuracy improvement
    ax4 = axes[1, 1]
    for cond_num in condition_numbers:
        accuracy_ratios = []
        
        for size in sizes:
            sgesvx_results = [r for r in results['sgesvx'][size][cond_num] if r['success']]
            gecp_results = [r for r in results['sgesvx_gecp'][size][cond_num] if r['success']]
            
            if sgesvx_results and gecp_results:
                avg_error_sgesvx = np.mean([r['forward_error'] for r in sgesvx_results])
                avg_error_gecp = np.mean([r['forward_error'] for r in gecp_results])
                accuracy_ratio = avg_error_sgesvx / avg_error_gecp
                accuracy_ratios.append(accuracy_ratio)
            else:
                accuracy_ratios.append(np.nan)
        
        ax4.plot(sizes, accuracy_ratios, 'o-', label=f'κ={cond_num:.0e}', alpha=0.7)
    
    ax4.axhline(y=1, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Matrix Size')
    ax4.set_ylabel('Accuracy Ratio (sgesvx/gecp)')
    ax4.set_title('Accuracy Improvement')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('lapack_solver_benchmark.png', dpi=300, bbox_inches='tight')
    print("📊 Plots saved as 'lapack_solver_benchmark.png'")
    
    # Show the plot
    plt.show()


def main():
    """
    Main function to run the benchmark.
    """
    print("🚀 LAPACK Solver Benchmark")
    print("=" * 50)
    print("Comparing sgesvx (partial pivoting) vs sgesvx_gecp (complete pivoting)")
    print()
    
    # Configuration
    max_size = 30
    num_trials = 5  # Reduced for faster testing
    condition_numbers = [1e2, 1e4, 1e6]  # Reduced for faster testing
    
    print(f"Configuration:")
    print(f"  Max matrix size: {max_size}×{max_size}")
    print(f"  Trials per configuration: {num_trials}")
    print(f"  Condition numbers: {condition_numbers}")
    print()
    
    # Run benchmark
    results = run_benchmark(max_size, num_trials, condition_numbers)
    
    # Analyze results
    analyze_results(results)
    
    # Create plots
    create_plots(results)
    
    print("\n✅ Benchmark completed successfully!")
    print("Results saved in memory and plots saved to 'lapack_solver_benchmark.png'")


if __name__ == "__main__":
    main()
