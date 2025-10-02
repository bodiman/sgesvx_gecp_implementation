#!/usr/bin/env python3
"""
Script for generating well-conditioned matrices for testing linear solvers.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import argparse

def generate_well_conditioned(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate well-conditioned matrices as described in the paper.
    Elements drawn from normal distribution with mean 0 and variance 10.
    Diagonal elements replaced with elements from normal distribution with mean 0 and variance 10,000.
    
    Args:
        n: Size of the matrix (n x n)
        
    Returns:
        A: Well-conditioned n x n matrix
        b: Right-hand side vector
        x_true: True solution
    """
    # Generate random matrix with variance 10
    A = np.random.normal(0, np.sqrt(10), (n, n)).astype(np.float32)
    
    # Replace diagonal elements with high variance elements
    diagonal_elements = np.random.normal(0, np.sqrt(10000), n).astype(np.float32)
    np.fill_diagonal(A, diagonal_elements)
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true

def generate_sort_of_well_conditioned(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate "sort of well-conditioned" matrices as described in the paper.
    Elements drawn from normal distribution with mean 0 and variance 10.
    Random column elements replaced with elements from normal distribution with mean 0 and variance 10,000.
    This should favor complete pivoting over partial pivoting.
    
    Args:
        n: Size of the matrix (n x n)
        
    Returns:
        A: Sort of well-conditioned n x n matrix
        b: Right-hand side vector
        x_true: True solution
    """
    # Generate random matrix with variance 10
    A = np.random.normal(0, np.sqrt(10), (n, n)).astype(np.float32)
    
    # Replace random column elements with high variance elements
    for i in range(n):
        # Choose a random column for each row
        col = np.random.randint(0, n)
        A[i, col] = np.random.normal(0, np.sqrt(10000), 1).astype(np.float32)[0]
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true


def generate_wilkinson_matrix(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate the correct Wilkinson matrix (ill-conditioned).
    
    The Wilkinson matrix has:
    - Unit diagonal (1s on diagonal)
    - Ones in the last column
    - -1 in the lower triangle (below diagonal)
    - Zeros elsewhere
    
    This gives pivot growth factor of 2^(n-1) with partial pivoting.
    
    Args:
        n: Size of the matrix (n x n)
        
    Returns:
        A: Wilkinson matrix
        b: Right-hand side vector
        x_true: True solution
    """
    A = np.zeros((n, n), dtype=np.float32)
    
    # Unit diagonal
    np.fill_diagonal(A, 1.0)
    
    # Ones in the last column
    A[:, -1] = 1.0
    
    # -1 in the lower triangle (below diagonal)
    for i in range(1, n):
        for j in range(i):
            A[i, j] = -1.0
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true

def generate_hilbert_matrix(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a modified Hilbert matrix (moderately ill-conditioned).
    H_ij = 1 / (1 + i + j) with scaling to make it solvable
    
    Args:
        n: Size of the matrix (n x n)
        
    Returns:
        A: Modified Hilbert matrix
        b: Right-hand side vector
        x_true: True solution
    """
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            A[i, j] = 1.0 / (1.0 + i + j)
    
    # Scale the matrix to make it more solvable
    # Add some regularization to improve conditioning
    scale_factor = 1.0 / (n * n)  # Scale down to reduce condition number
    A = A * scale_factor
    
    # Add small diagonal terms to improve conditioning
    for i in range(n):
        A[i, i] += 0.01 * scale_factor
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true

def generate_scaled_vandermonde_matrix(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a modified scaled Vandermonde matrix (moderately ill-conditioned).
    V_ij = x_i^j where x_i are sampled from normal distribution with larger variance.
    
    Args:
        n: Size of the matrix (n x n)
        
    Returns:
        A: Modified scaled Vandermonde matrix
        b: Right-hand side vector
        x_true: True solution
    """
    # Sample x from normal distribution with mean 0 and larger variance (0.1 instead of 0.01)
    x = np.random.normal(0, np.sqrt(0.1), n).astype(np.float32)
    
    # Create Vandermonde matrix
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            A[i, j] = x[i] ** j
    
    # Scale the matrix to make it more solvable
    scale_factor = 1.0 / n  # Scale down to reduce condition number
    A = A * scale_factor
    
    # Add small diagonal terms to improve conditioning
    for i in range(n):
        A[i, i] += 0.1 * scale_factor
    
    # Generate random solution and compute RHS
    x_true = np.random.randn(n).astype(np.float32)
    b = A @ x_true
    
    return A, b, x_true

def analyze_matrix_properties(A: np.ndarray, name: str) -> Dict:
    """
    Analyze properties of a matrix.
    
    Args:
        A: Matrix to analyze
        name: Name of the matrix
        
    Returns:
        Dictionary with matrix properties
    """
    cond_num = np.linalg.cond(A)
    det = np.linalg.det(A)
    rank = np.linalg.matrix_rank(A)
    
    # Check if symmetric
    is_symmetric = np.allclose(A, A.T, atol=1e-6)
    
    # Check if positive definite (for symmetric matrices)
    is_positive_definite = False
    if is_symmetric:
        eigenvals = np.linalg.eigvals(A)
        eigenvals = np.real(eigenvals)
        is_positive_definite = np.all(eigenvals > 0)
    
    # Check diagonal dominance
    is_diagonally_dominant = True
    for i in range(A.shape[0]):
        row_sum = np.sum(np.abs(A[i, :])) - np.abs(A[i, i])
        if np.abs(A[i, i]) <= row_sum:
            is_diagonally_dominant = False
            break
    
    properties = {
        'name': name,
        'condition_number': cond_num,
        'determinant': det,
        'rank': rank,
        'is_symmetric': is_symmetric,
        'is_positive_definite': is_positive_definite,
        'is_diagonally_dominant': is_diagonally_dominant,
        'size': A.shape[0]
    }
    
    return properties

def print_matrix_properties(properties: Dict):
    """Print matrix properties in a formatted way."""
    print(f"\nMatrix: {properties['name']}")
    print(f"  Size: {properties['size']}x{properties['size']}")
    print(f"  Condition number: {properties['condition_number']:.2e}")
    print(f"  Determinant: {properties['determinant']:.2e}")
    print(f"  Rank: {properties['rank']}")
    print(f"  Symmetric: {properties['is_symmetric']}")
    print(f"  Positive definite: {properties['is_positive_definite']}")
    print(f"  Diagonally dominant: {properties['is_diagonally_dominant']}")

def main():
    parser = argparse.ArgumentParser(description='Generate matrices for testing linear solvers')
    parser.add_argument('--size', type=int, default=None, help='Matrix size (default: random between 5-30)')
    parser.add_argument('--type', type=str, default='all', 
                       choices=['all', 'well', 'sort_well', 'wilkinson', 'hilbert', 'vandermonde'],
                       help='Type of matrix to generate (default: all)')
    parser.add_argument('--save', action='store_true', help='Save matrices to files')
    parser.add_argument('--plot', action='store_true', help='Create visualization plots')
    parser.add_argument('--num_matrices', type=int, default=1, help='Number of matrices to generate (default: 1)')
    
    args = parser.parse_args()
    
    # Generate random size between 5 and 30 if not specified
    if args.size is None:
        args.size = np.random.randint(5, 31)
    
    print(f"Generating {args.num_matrices} matrix(ces) of size {args.size}x{args.size}")
    print("=" * 60)
    
    all_matrices = {}
    all_properties = []
    
    for matrix_num in range(args.num_matrices):
        print(f"\nMatrix {matrix_num + 1}:")
        matrices = {}
        properties_list = []
        
        # Generate different types of matrices
        if args.type in ['all', 'well']:
            A, b, x_true = generate_well_conditioned(args.size)
            matrices['well_conditioned'] = (A, b, x_true)
            props = analyze_matrix_properties(A, f'Well Conditioned #{matrix_num + 1}')
            properties_list.append(props)
            print_matrix_properties(props)
        
        if args.type in ['all', 'sort_well']:
            A, b, x_true = generate_sort_of_well_conditioned(args.size)
            matrices['sort_well_conditioned'] = (A, b, x_true)
            props = analyze_matrix_properties(A, f'Sort of Well Conditioned #{matrix_num + 1}')
            properties_list.append(props)
            print_matrix_properties(props)
        
        if args.type in ['all', 'wilkinson']:
            A, b, x_true = generate_wilkinson_matrix(args.size)
            matrices['wilkinson'] = (A, b, x_true)
            props = analyze_matrix_properties(A, f'Wilkinson Matrix #{matrix_num + 1}')
            properties_list.append(props)
            print_matrix_properties(props)
        
        if args.type in ['all', 'hilbert']:
            A, b, x_true = generate_hilbert_matrix(args.size)
            matrices['hilbert'] = (A, b, x_true)
            props = analyze_matrix_properties(A, f'Hilbert Matrix #{matrix_num + 1}')
            properties_list.append(props)
            print_matrix_properties(props)
        
        if args.type in ['all', 'vandermonde']:
            A, b, x_true = generate_scaled_vandermonde_matrix(args.size)
            matrices['scaled_vandermonde'] = (A, b, x_true)
            props = analyze_matrix_properties(A, f'Scaled Vandermonde Matrix #{matrix_num + 1}')
            properties_list.append(props)
            print_matrix_properties(props)
        
        # Store matrices and properties
        for name, matrix_data in matrices.items():
            key = f"{name}_{matrix_num + 1}"
            all_matrices[key] = matrix_data
        all_properties.extend(properties_list)
    
    # Save matrices if requested
    if args.save:
        print(f"\nSaving matrices to files...")
        for name, (A, b, x_true) in all_matrices.items():
            np.savetxt(f'matrix_{name}.txt', A, fmt='%.6f')
            np.savetxt(f'rhs_{name}.txt', b, fmt='%.6f')
            np.savetxt(f'solution_{name}.txt', x_true, fmt='%.6f')
            print(f"  Saved {name} matrix and vectors")
    
    # Create plots if requested
    if args.plot:
        try:
            print(f"\nCreating visualization plots...")
            num_matrices = len(all_matrices)
            cols = min(3, num_matrices)
            rows = (num_matrices + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
            if num_matrices == 1:
                axes = [axes]
            elif rows == 1:
                axes = axes.reshape(1, -1)
            axes = axes.flatten()
            
            for i, (name, (A, b, x_true)) in enumerate(all_matrices.items()):
                if i < len(axes):
                    im = axes[i].imshow(A, cmap='RdBu', aspect='equal')
                    axes[i].set_title(f'{name.replace("_", " ").title()}\nCond: {np.linalg.cond(A):.2e}')
                    axes[i].set_xlabel('Column')
                    axes[i].set_ylabel('Row')
                    plt.colorbar(im, ax=axes[i])
            
            # Hide unused subplots
            for i in range(num_matrices, len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            plt.savefig('generated_matrices.png', dpi=300, bbox_inches='tight')
            print("  Saved plot to 'generated_matrices.png'")
            
        except ImportError:
            print("  matplotlib not available, skipping plots")
    
    print(f"\n✅ Generated {len(all_matrices)} matrices")
    print("Matrix types generated:")
    for prop in all_properties:
        print(f"  - {prop['name']}: condition number {prop['condition_number']:.2e}")

if __name__ == "__main__":
    main()
