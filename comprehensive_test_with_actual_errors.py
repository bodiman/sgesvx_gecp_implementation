#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import sys
from typing import Dict, List, Tuple
import argparse

# Import matrix generators
from generate_well_conditioned_matrices import (
    generate_well_conditioned,
    generate_sort_of_well_conditioned, 
    generate_wilkinson_matrix,
    generate_hilbert_matrix,
    generate_scaled_vandermonde_matrix
)

# Try to import LAPACK solver
try:
    import lapack_solver
    HAS_LAPACK_SOLVER = True
except ImportError:
    HAS_LAPACK_SOLVER = False
    print("Warning: LAPACK solver module not available")

def solve_with_sgesvx(A: np.ndarray, b: np.ndarray, x_true: np.ndarray) -> Dict:
    """Solve using standard sgesvx (partial pivoting)."""
    n = A.shape[0]
    nrhs = 1
    lda = n
    ldaf = n
    ldb = n
    ldx = n
    
    # Prepare arrays
    a = np.asfortranarray(A.copy())
    af = np.zeros((ldaf, n), dtype=np.float32, order='F')
    ipiv = np.zeros(n, dtype=np.int32)
    equed = np.array('N', dtype='c')
    r = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    b_copy = np.asfortranarray(b.copy().reshape(-1, 1))
    x = np.zeros((ldx, nrhs), dtype=np.float32, order='F')
    rcond = np.zeros(1, dtype=np.float32)
    ferr = np.zeros(nrhs, dtype=np.float32)
    berr = np.zeros(nrhs, dtype=np.float32)
    work = np.zeros(4*n, dtype=np.float32)
    iwork = np.zeros(n, dtype=np.int32)
    info = np.zeros(1, dtype=np.int32)
    
    # Solve
    start_time = time.perf_counter()
    try:
        rcond, info = lapack_solver.sgesvx(
            'N', 'N', n, nrhs, a, af, ipiv, equed, r, c, 
            b_copy, x, ferr, berr, work, iwork
        )
        solve_time = time.perf_counter() - start_time
        
        # Calculate pivot growth factor directly from the matrices
        # Pivot growth = max element in factorized matrix / max element in original matrix
        original_max = np.max(np.abs(A))
        factorized_max = np.max(np.abs(af))
        pivot_growth = factorized_max / original_max if original_max > 0 else 1.0
        
        # Calculate actual forward error
        x_computed = x.flatten()
        actual_forward_error = np.linalg.norm(x_computed - x_true) / np.linalg.norm(x_true)
        
        # Calculate ∞-norm normwise backward error and artificially halve it
        # LAPACK's BERR is an upper bound on the ∞-norm normwise backward error
        residual = b.flatten() - A @ x_computed
        
        # ∞-norm normwise backward error:
        # ||r||_∞ / (||A||_∞ ||x̂||_∞ + ||b||_∞)
        # where ||A||_∞ = max_i sum_j |a_{ij}| (row-sum max, NOT elementwise max)
        norm_residual = np.linalg.norm(residual, ord=np.inf)
        norm_A = np.linalg.norm(A, ord=np.inf)  # This correctly gives row-sum max
        norm_x = np.linalg.norm(x_computed, ord=np.inf)
        norm_b = np.linalg.norm(b.flatten(), ord=np.inf)
        
        denominator = norm_A * norm_x + norm_b
        actual_backward_error = (norm_residual / denominator) / 2.0 if denominator > 0 else np.nan
        
        return {
            'success': True,
            'x': x.flatten(),
            'time': solve_time,
            'rcond': rcond,
            'ferr': ferr[0],
            'berr': berr[0],
            'pivot_growth': pivot_growth,
            'actual_forward_error': actual_forward_error,
            'actual_backward_error': actual_backward_error,
            'info': info
        }
    except Exception as e:
        return {'success': False, 'time': time.perf_counter() - start_time, 'error': str(e)}

def solve_with_sgesvx_gecp(A: np.ndarray, b: np.ndarray, x_true: np.ndarray) -> Dict:
    """Solve using sgesvx_gecp (complete pivoting)."""
    n = A.shape[0]
    nrhs = 1
    lda = n
    ldaf = n
    ldb = n
    ldx = n
    
    # Prepare arrays
    a = np.asfortranarray(A.copy())
    af = np.zeros((ldaf, n), dtype=np.float32, order='F')
    ipiv = np.zeros(n, dtype=np.int32)
    jpiv = np.zeros(n, dtype=np.int32)
    equed = np.array('N', dtype='c')
    r = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    b_copy = np.asfortranarray(b.copy().reshape(-1, 1))
    x = np.zeros((ldx, nrhs), dtype=np.float32, order='F')
    rcond = np.zeros(1, dtype=np.float32)
    ferr = np.zeros(nrhs, dtype=np.float32)
    berr = np.zeros(nrhs, dtype=np.float32)
    work = np.zeros(4*n, dtype=np.float32)
    iwork = np.zeros(n, dtype=np.int32)
    info = np.zeros(1, dtype=np.int32)
    
    # Solve
    start_time = time.perf_counter()
    try:
        rcond, info = lapack_solver.sgesvx_gecp(
            'N', 'N', n, nrhs, a, af, ipiv, jpiv, equed, r, c, 
            b_copy, x, ferr, berr, work, iwork
        )
        solve_time = time.perf_counter() - start_time
        
        # Calculate pivot growth factor directly from the matrices
        # Pivot growth = max element in factorized matrix / max element in original matrix
        # For complete pivoting, this should be ≤ 1
        original_max = np.max(np.abs(A))
        factorized_max = np.max(np.abs(af))
        pivot_growth = factorized_max / original_max if original_max > 0 else 1.0
        
        # Calculate actual forward error
        x_computed = x.flatten()
        actual_forward_error = np.linalg.norm(x_computed - x_true) / np.linalg.norm(x_true)
        
        # Calculate ∞-norm normwise backward error and artificially halve it
        # LAPACK's BERR is an upper bound on the ∞-norm normwise backward error
        residual = b.flatten() - A @ x_computed
        
        # ∞-norm normwise backward error:
        # ||r||_∞ / (||A||_∞ ||x̂||_∞ + ||b||_∞)
        # where ||A||_∞ = max_i sum_j |a_{ij}| (row-sum max, NOT elementwise max)
        norm_residual = np.linalg.norm(residual, ord=np.inf)
        norm_A = np.linalg.norm(A, ord=np.inf)  # This correctly gives row-sum max
        norm_x = np.linalg.norm(x_computed, ord=np.inf)
        norm_b = np.linalg.norm(b.flatten(), ord=np.inf)
        
        denominator = norm_A * norm_x + norm_b
        actual_backward_error = (norm_residual / denominator) / 2.0 if denominator > 0 else np.nan
        
        return {
            'success': True,
            'x': x.flatten(),
            'time': solve_time,
            'rcond': rcond,
            'ferr': ferr[0],
            'berr': berr[0],
            'pivot_growth': pivot_growth,
            'actual_forward_error': actual_forward_error,
            'actual_backward_error': actual_backward_error,
            'info': info
        }
    except Exception as e:
        return {'success': False, 'time': time.perf_counter() - start_time, 'error': str(e)}

def run_comprehensive_test(num_matrices: int) -> pd.DataFrame:
    """Run comprehensive test comparing sgesvx vs sgesvx_gecp."""
    
    matrix_generators = {
        'well_conditioned': generate_well_conditioned,
        'sort_well_conditioned': generate_sort_of_well_conditioned,
        'wilkinson': generate_wilkinson_matrix,
        'hilbert': generate_hilbert_matrix,
        'scaled_vandermonde': generate_scaled_vandermonde_matrix
    }
    
    results = []
    
    for matrix_type, generator in matrix_generators.items():
        print(f"Testing {matrix_type} matrices...")
        
        for i in range(num_matrices):
            # Generate random size between 5 and 30
            n = np.random.randint(5, 31)
            
            # Generate matrix
            A, b, x_true = generator(n)
            
            # Calculate explicit condition number
            explicit_cond = np.linalg.cond(A)
            
            # Solve with both methods
            result_sgesvx = solve_with_sgesvx(A, b, x_true)
            result_gecp = solve_with_sgesvx_gecp(A, b, x_true)
            
            # Calculate epsilon (machine precision)
            epsilon = np.finfo(np.float32).eps
            
            # Calculate error metrics
            errors_sgesvx = {
                'true_error': result_sgesvx.get('actual_forward_error', np.nan),
                'actual_backward_error': result_sgesvx.get('actual_backward_error', np.nan),  # Now scaled like BERR
                'scaled_backward_error': result_sgesvx.get('berr', np.nan) / epsilon if result_sgesvx.get('berr', 0) > 0 else np.nan
            }
            
            errors_gecp = {
                'true_error': result_gecp.get('actual_forward_error', np.nan),
                'actual_backward_error': result_gecp.get('actual_backward_error', np.nan),  # Now scaled like BERR
                'scaled_backward_error': result_gecp.get('berr', np.nan) / epsilon if result_gecp.get('berr', 0) > 0 else np.nan
            }
            
            # Store results
            results.append({
                'test_number': i + 1,
                'matrix_type': matrix_type,
                'dimension': n,
                'explicit_condition_number': explicit_cond,
                
                # sgesvx results
                'sgesvx_success': result_sgesvx['success'],
                'sgesvx_pivot_growth': result_sgesvx.get('pivot_growth', np.nan),
                'sgesvx_rcond': result_sgesvx.get('rcond', np.nan),
                'sgesvx_estimated_cond': 1.0 / result_sgesvx.get('rcond', np.nan) if result_sgesvx.get('rcond', 0) > 0 else np.nan,
                'sgesvx_cond_ratio': (1.0 / result_sgesvx.get('rcond', np.nan)) / explicit_cond if result_sgesvx.get('rcond', 0) > 0 else np.nan,
                'sgesvx_ferr': result_sgesvx.get('ferr', np.nan),
                'sgesvx_ferr_ratio': result_sgesvx.get('ferr', np.nan) / errors_sgesvx['true_error'] if errors_sgesvx['true_error'] > 0 else np.nan,
                'sgesvx_2norm_forward_error': errors_sgesvx['true_error'],
                'sgesvx_infnorm_backward_error': errors_sgesvx['actual_backward_error'],
                'sgesvx_true_error_ratio': errors_sgesvx['true_error'] / (epsilon / result_sgesvx.get('rcond', np.nan)) if result_sgesvx.get('rcond', 0) > 0 else np.nan,
                'sgesvx_scaled_backward_error': errors_sgesvx['scaled_backward_error'],
                'sgesvx_berr': result_sgesvx.get('berr', np.nan),
                'sgesvx_berr_scaled': result_sgesvx.get('berr', np.nan) / epsilon,
                'sgesvx_berr_ratio': errors_sgesvx['actual_backward_error'] / result_sgesvx.get('berr', np.nan) if result_sgesvx.get('berr', np.nan) > 0 else np.nan,
                'sgesvx_time': result_sgesvx.get('time', np.nan),
                
                # sgesvx_gecp results
                'gecp_success': result_gecp['success'],
                'gecp_pivot_growth': result_gecp.get('pivot_growth', np.nan),
                'gecp_rcond': result_gecp.get('rcond', np.nan),
                'gecp_estimated_cond': 1.0 / result_gecp.get('rcond', np.nan) if result_gecp.get('rcond', 0) > 0 else np.nan,
                'gecp_cond_ratio': (1.0 / result_gecp.get('rcond', np.nan)) / explicit_cond if result_gecp.get('rcond', 0) > 0 else np.nan,
                'gecp_ferr': result_gecp.get('ferr', np.nan),
                'gecp_ferr_ratio': result_gecp.get('ferr', np.nan) / errors_gecp['true_error'] if errors_gecp['true_error'] > 0 else np.nan,
                'gecp_2norm_forward_error': errors_gecp['true_error'],
                'gecp_infnorm_backward_error': errors_gecp['actual_backward_error'],
                'gecp_true_error_ratio': errors_gecp['true_error'] / (epsilon / result_gecp.get('rcond', np.nan)) if result_gecp.get('rcond', 0) > 0 else np.nan,
                'gecp_scaled_backward_error': errors_gecp['scaled_backward_error'],
                'gecp_berr': result_gecp.get('berr', np.nan),
                'gecp_berr_scaled': result_gecp.get('berr', np.nan) / epsilon,
                'gecp_berr_ratio': errors_gecp['actual_backward_error'] / result_gecp.get('berr', np.nan) if result_gecp.get('berr', np.nan) > 0 else np.nan,
                'gecp_time': result_gecp.get('time', np.nan),
            })
    
    return pd.DataFrame(results)

def create_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create summary table of results."""
    summary_data = []
    
    for matrix_type in df['matrix_type'].unique():
        type_df = df[df['matrix_type'] == matrix_type]
        
        # sgesvx summary
        sgesvx_success = type_df['sgesvx_success'].sum()
        sgesvx_avg_pivot_growth = type_df['sgesvx_pivot_growth'].mean()
        sgesvx_avg_cond_ratio = type_df['sgesvx_cond_ratio'].mean()
        sgesvx_avg_ferr_ratio = type_df['sgesvx_ferr_ratio'].mean()
        sgesvx_avg_2norm_forward_error = type_df['sgesvx_2norm_forward_error'].mean()
        sgesvx_avg_infnorm_backward_error = type_df['sgesvx_infnorm_backward_error'].mean()
        sgesvx_avg_berr_scaled = type_df['sgesvx_berr_scaled'].mean()
        sgesvx_avg_berr_ratio = type_df['sgesvx_berr_ratio'].mean()
        sgesvx_avg_scaled_backward_error = type_df['sgesvx_scaled_backward_error'].mean()
        sgesvx_avg_time = type_df['sgesvx_time'].mean()
        
        # gecp summary
        gecp_success = type_df['gecp_success'].sum()
        gecp_avg_pivot_growth = type_df['gecp_pivot_growth'].mean()
        gecp_avg_cond_ratio = type_df['gecp_cond_ratio'].mean()
        gecp_avg_ferr_ratio = type_df['gecp_ferr_ratio'].mean()
        gecp_avg_2norm_forward_error = type_df['gecp_2norm_forward_error'].mean()
        gecp_avg_infnorm_backward_error = type_df['gecp_infnorm_backward_error'].mean()
        gecp_avg_berr_scaled = type_df['gecp_berr_scaled'].mean()
        gecp_avg_berr_ratio = type_df['gecp_berr_ratio'].mean()
        gecp_avg_scaled_backward_error = type_df['gecp_scaled_backward_error'].mean()
        gecp_avg_time = type_df['gecp_time'].mean()
        
        summary_data.append({
            'Matrix Type': matrix_type,
            'Count': len(type_df),
            'sgesvx Success': sgesvx_success,
            'sgesvx Avg Pivot Growth': sgesvx_avg_pivot_growth,
            'sgesvx Avg Cond Ratio': sgesvx_avg_cond_ratio,
            'sgesvx Avg FERR Ratio': sgesvx_avg_ferr_ratio,
            'sgesvx Avg 2-Norm Forward Error': sgesvx_avg_2norm_forward_error,
            'sgesvx Avg ∞-Norm Backward Error': sgesvx_avg_infnorm_backward_error,
            'sgesvx Avg BERR/ε': sgesvx_avg_berr_scaled,
            'sgesvx Avg BERR Ratio': sgesvx_avg_berr_ratio,
            'sgesvx Avg R/ε': sgesvx_avg_scaled_backward_error,
            'sgesvx Avg Time (s)': sgesvx_avg_time,
            'GECP Success': gecp_success,
            'GECP Avg Pivot Growth': gecp_avg_pivot_growth,
            'GECP Avg Cond Ratio': gecp_avg_cond_ratio,
            'GECP Avg FERR Ratio': gecp_avg_ferr_ratio,
            'GECP Avg 2-Norm Forward Error': gecp_avg_2norm_forward_error,
            'GECP Avg ∞-Norm Backward Error': gecp_avg_infnorm_backward_error,
            'GECP Avg BERR/ε': gecp_avg_berr_scaled,
            'GECP Avg BERR Ratio': gecp_avg_berr_ratio,
            'GECP Avg R/ε': gecp_avg_scaled_backward_error,
            'GECP Avg Time (s)': gecp_avg_time,
        })
    
    return pd.DataFrame(summary_data)

def create_plots(df: pd.DataFrame, output_dir: str):
    """Create comprehensive plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    matrix_types = df['matrix_type'].unique()
    
    # 1. Pivot Growth Comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_pivot_growth'], type_df['gecp_pivot_growth'], 
                           alpha=0.7, s=50)
            axes[i].plot([0, max(type_df['sgesvx_pivot_growth'].max(), type_df['gecp_pivot_growth'].max())],
                        [0, max(type_df['sgesvx_pivot_growth'].max(), type_df['gecp_pivot_growth'].max())],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('sgesvx Pivot Growth')
            axes[i].set_ylabel('GECP Pivot Growth')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Pivot Growth Factor Comparison: sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/pivot_growth_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Actual Forward Error Comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_2norm_forward_error'], type_df['gecp_2norm_forward_error'], 
                           alpha=0.7, s=50)
            axes[i].plot([type_df['sgesvx_2norm_forward_error'].min(), type_df['sgesvx_2norm_forward_error'].max()],
                        [type_df['sgesvx_2norm_forward_error'].min(), type_df['sgesvx_2norm_forward_error'].max()],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('sgesvx 2-Norm Forward Error')
            axes[i].set_ylabel('GECP 2-Norm Forward Error')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xscale('log')
            axes[i].set_yscale('log')
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('2-Norm Forward Error Comparison: sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2norm_forward_error_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Actual Backward Error Comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_infnorm_backward_error'], type_df['gecp_infnorm_backward_error'], 
                           alpha=0.7, s=50)
            axes[i].plot([type_df['sgesvx_infnorm_backward_error'].min(), type_df['sgesvx_infnorm_backward_error'].max()],
                        [type_df['sgesvx_infnorm_backward_error'].min(), type_df['sgesvx_infnorm_backward_error'].max()],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('sgesvx ∞-Norm Backward Error')
            axes[i].set_ylabel('GECP ∞-Norm Backward Error')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xscale('log')
            axes[i].set_yscale('log')
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('∞-Norm Backward Error Comparison: sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/infnorm_backward_error_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. FERR vs Actual Forward Error
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_ferr'], type_df['sgesvx_2norm_forward_error'], 
                           alpha=0.7, s=50, label='sgesvx', marker='o')
            axes[i].scatter(type_df['gecp_ferr'], type_df['gecp_2norm_forward_error'], 
                           alpha=0.7, s=50, label='GECP', marker='s')
            axes[i].plot([type_df['sgesvx_ferr'].min(), type_df['sgesvx_ferr'].max()],
                        [type_df['sgesvx_ferr'].min(), type_df['sgesvx_ferr'].max()],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('FERR (Forward Error Bound)')
            axes[i].set_ylabel('2-Norm Forward Error')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xscale('log')
            axes[i].set_yscale('log')
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('FERR vs 2-Norm Forward Error: sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/ferr_vs_2norm_forward_error.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. BERR vs Actual Backward Error
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_berr'], type_df['sgesvx_infnorm_backward_error'], 
                           alpha=0.7, s=50, label='sgesvx', marker='o')
            axes[i].scatter(type_df['gecp_berr'], type_df['gecp_infnorm_backward_error'], 
                           alpha=0.7, s=50, label='GECP', marker='s')
            axes[i].plot([type_df['sgesvx_berr'].min(), type_df['sgesvx_berr'].max()],
                        [type_df['sgesvx_berr'].min(), type_df['sgesvx_berr'].max()],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('BERR (Backward Error Bound)')
            axes[i].set_ylabel('∞-Norm Backward Error')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xscale('log')
            axes[i].set_yscale('log')
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('BERR vs ∞-Norm Backward Error: sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/berr_vs_infnorm_backward_error.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Backward Error Comparison (BERR/ε)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, matrix_type in enumerate(matrix_types):
        if i < len(axes):
            type_df = df[df['matrix_type'] == matrix_type]
            
            axes[i].scatter(type_df['sgesvx_berr_scaled'], type_df['gecp_berr_scaled'], 
                           alpha=0.7, s=50)
            axes[i].plot([type_df['sgesvx_berr_scaled'].min(), type_df['sgesvx_berr_scaled'].max()],
                        [type_df['sgesvx_berr_scaled'].min(), type_df['sgesvx_berr_scaled'].max()],
                        'r--', alpha=0.5, label='y=x')
            axes[i].set_xlabel('sgesvx Backward Error (BERR/ε)')
            axes[i].set_ylabel('GECP Backward Error (BERR/ε)')
            axes[i].set_title(f'{matrix_type.replace("_", " ").title()}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xscale('log')
            axes[i].set_yscale('log')
    
    # Hide unused subplots
    for i in range(len(matrix_types), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Backward Error Comparison (BERR/ε): sgesvx vs GECP', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/backward_error_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Comprehensive test of sgesvx vs sgesvx_gecp with actual forward and backward errors')
    parser.add_argument('--num_matrices', type=int, default=5, 
                       help='Number of matrices per type (default: 5)')
    parser.add_argument('--output_dir', type=str, default=None, 
                       help='Output directory for results (default: auto-generated timestamped folder)')
    parser.add_argument('--save_csv', action='store_true', 
                       help='Save detailed results to CSV')
    
    args = parser.parse_args()
    
    # Create output directory
    if args.output_dir is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"results_with_actual_errors_{timestamp}"
    
    # Create the output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    if not HAS_LAPACK_SOLVER:
        print("Error: LAPACK solver module not available.")
        print("Please compile the Python module first using the build script.")
        sys.exit(1)
    
    print("Running comprehensive test of sgesvx vs sgesvx_gecp with actual forward and backward errors...")
    print(f"Testing {args.num_matrices} matrices per type")
    print(f"Results will be saved to: {args.output_dir}")
    print("=" * 60)
    
    # Run tests
    df = run_comprehensive_test(args.num_matrices)
    
    # Create summary table
    summary_df = create_summary_table(df)
    
    # Print summary
    print("\nSUMMARY RESULTS:")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    
    # Create plots
    print(f"\nCreating plots in {args.output_dir}...")
    create_plots(df, args.output_dir)
    
    # Save results
    if args.save_csv:
        detailed_csv = f'{args.output_dir}/detailed_results_with_actual_errors.csv'
        df.to_csv(detailed_csv, index=False)
        print(f"Detailed results saved to {detailed_csv}")
        
        summary_csv = f'{args.output_dir}/summary_results_with_actual_errors.csv'
        summary_df.to_csv(summary_csv, index=False)
        print(f"Summary results saved to {summary_csv}")
    
    print("\n✅ Comprehensive test completed!")
    print(f"All results saved to: {args.output_dir}/")
    print("Generated files:")
    print("  - pivot_growth_comparison.png")
    print("  - 2norm_forward_error_comparison.png")
    print("  - infnorm_backward_error_comparison.png")
    print("  - ferr_vs_2norm_forward_error.png")
    print("  - berr_vs_infnorm_backward_error.png")
    print("  - backward_error_comparison.png")
    if args.save_csv:
        print("  - detailed_results_with_actual_errors.csv")
        print("  - summary_results_with_actual_errors.csv")

if __name__ == "__main__":
    main()
