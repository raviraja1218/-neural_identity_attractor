#!/usr/bin/env python
"""
Improved Fixed Point Finder with Multiple Strategies
"""
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize, differential_evolution
from scipy.linalg import eig
import pickle
import sys
sys.path.append('src')

# Import our fixed ODE
from grn.dynamics_fixed import GRNODE_Fixed

print("="*60)
print("IMPROVED FIXED POINT FINDER")
print("="*60)

# Load data
print("\nLoading data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
print(f"Dataset shape: {adata.shape}")

# Load gene list
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    identity_genes = [g.strip() for g in f.readlines() if g.strip()]

print(f"Identity genes: {len(identity_genes)}")

# Get expression matrix
expression_matrix = adata[:, identity_genes].X.toarray()
print(f"Expression matrix: {expression_matrix.shape}")

# Get neuron types
neuron_types = adata.obs['cell_type'].unique()
print(f"Number of neuron types: {len(neuron_types)}")

# Initialize GRN ODE
print("\nInitializing GRN ODE...")
grn = GRNODE_Fixed()
print(f"GRN has {grn.n_genes} genes")

# Test ODE at mean expression
print("\nTesting ODE at global mean expression...")
global_mean = expression_matrix.mean(axis=0)
dx_mean = grn.dynamics(0, global_mean)
print(f"Global mean expression shape: {global_mean.shape}")
print(f"dx/dt at global mean: mean={dx_mean.mean():.4f}, max={dx_mean.max():.4f}")

# Strategy 1: Find ONE good fixed point first
print("\n" + "="*60)
print("STRATEGY 1: Find one stable fixed point")
print("="*60)

def find_any_fixed_point(grn_system, n_trials=10):
    """Try to find any fixed point with multiple initial guesses"""
    best_result = None
    best_error = float('inf')
    
    for trial in range(n_trials):
        # Try different initial guesses
        if trial == 0:
            x0 = np.ones(grn_system.n_genes) * 0.5  # Moderate expression
        elif trial == 1:
            x0 = np.ones(grn_system.n_genes) * 1.0  # Higher expression
        elif trial == 2:
            x0 = np.ones(grn_system.n_genes) * 0.1  # Lower expression
        else:
            x0 = np.random.rand(grn_system.n_genes) * 2  # Random
        
        try:
            # Define objective: minimize ||dx/dt||
            def objective(x):
                dx = grn_system.dynamics(0, x)
                return np.sum(dx**2)
            
            # Use optimization to find minimum
            result = minimize(objective, x0, method='L-BFGS-B', 
                            bounds=[(0, 10) for _ in range(grn_system.n_genes)],
                            options={'maxiter': 100, 'ftol': 1e-6})
            
            if result.success:
                final_dx = grn_system.dynamics(0, result.x)
                error = np.sum(final_dx**2)
                
                if error < best_error:
                    best_error = error
                    best_result = {
                        'x': result.x,
                        'error': error,
                        'success': True,
                        'message': result.message
                    }
                    print(f"  Trial {trial+1}: Found point with error={error:.2e}")
            
        except Exception as e:
            print(f"  Trial {trial+1} failed: {e}")
    
    return best_result

# Try to find any fixed point
print("\nSearching for any fixed point...")
any_fp = find_any_fixed_point(grn, n_trials=5)

if any_fp:
    print(f"✅ Found a fixed point with error={any_fp['error']:.2e}")
    print(f"  Expression range: [{any_fp['x'].min():.4f}, {any_fp['x'].max():.4f}]")
    
    # Test stability at this point
    print("\nTesting stability...")
    # Numerical Jacobian
    n = grn.n_genes
    J = np.zeros((n, n))
    epsilon = 1e-6
    x0 = any_fp['x']
    
    for i in range(n):
        x_plus = x0.copy()
        x_minus = x0.copy()
        
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        
        f_plus = grn.dynamics(0, x_plus)
        f_minus = grn.dynamics(0, x_minus)
        
        J[:, i] = (f_plus - f_minus) / (2 * epsilon)
    
    eigenvalues = eig(J)[0]
    max_real = eigenvalues.real.max()
    print(f"  Max real eigenvalue: {max_real:.4f}")
    print(f"  Stable: {max_real < 0}")
    
    # Save this point
    np.save('results/grn/example_fixed_point.npy', any_fp['x'])
    print(f"  Saved to: results/grn/example_fixed_point.npy")
    
else:
    print("❌ Could not find any fixed point")
    print("Trying alternative approach...")
    
    # Strategy 2: Check if system has stable dynamics at all
    print("\nSimulating dynamics to check for stability...")
    x0 = np.ones(grn.n_genes) * 0.5
    
    # Simple Euler integration
    dt = 0.01
    n_steps = 1000
    x = x0.copy()
    
    trajectory = []
    for step in range(n_steps):
        dx = grn.dynamics(0, x)
        x = x + dx * dt
        x = np.maximum(x, 0)  # Keep non-negative
        trajectory.append(x.copy())
        
        if step % 200 == 0:
            dx_norm = np.linalg.norm(dx)
            print(f"  Step {step}: ||dx/dt|| = {dx_norm:.4f}")
    
    trajectory = np.array(trajectory)
    final_x = trajectory[-1]
    final_dx = grn.dynamics(0, final_x)
    final_error = np.linalg.norm(final_dx)
    
    print(f"\nAfter {n_steps} steps:")
    print(f"  Final ||dx/dt|| = {final_error:.4f}")
    print(f"  Final expression range: [{final_x.min():.4f}, {final_x.max():.4f}]")
    
    if final_error < 0.1:
        print("✅ System appears to converge to approximate fixed point")
        np.save('results/grn/approximate_fixed_point.npy', final_x)
        any_fp = {'x': final_x, 'error': final_error, 'success': True}
    else:
        print("⚠️ System does not appear to converge")

print("\n" + "="*60)
print("STRATEGY 2: Find fixed points near neuron type means")
print("="*60)

if any_fp:
    print("\nUsing discovered fixed point as reference...")
    reference_point = any_fp['x']
    
    # Now try to find neuron-type-specific fixed points
    # using the reference as initial guess
    
    def find_neuron_fixed_point(neuron_type, reference_point, grn_system):
        """Find fixed point for a neuron type using reference as starting point"""
        type_mask = adata.obs['cell_type'] == neuron_type
        if type_mask.sum() == 0:
            return None
        
        type_expression = expression_matrix[type_mask]
        type_mean = type_expression.mean(axis=0)
        
        # Blend reference point with type mean
        alpha = 0.7  # Weight for reference point
        initial_guess = alpha * reference_point + (1 - alpha) * type_mean
        
        def objective(x):
            dx = grn_system.dynamics(0, x)
            return np.sum(dx**2)
        
        try:
            result = minimize(objective, initial_guess, method='L-BFGS-B',
                            bounds=[(0, 10) for _ in range(grn_system.n_genes)],
                            options={'maxiter': 50, 'ftol': 1e-4})
            
            if result.success:
                final_dx = grn_system.dynamics(0, result.x)
                error = np.sum(final_dx**2)
                
                return {
                    'fixed_point': result.x,
                    'error': error,
                    'converged': True,
                    'neuron_type': neuron_type,
                    'n_cells': len(type_expression)
                }
            else:
                return None
                
        except Exception as e:
            print(f"  Error for {neuron_type}: {e}")
            return None
    
    print("\nFinding fixed points for neuron types...")
    neuron_fixed_points = {}
    
    for i, ntype in enumerate(neuron_types):
        if i % 10 == 0:
            print(f"  {i}/{len(neuron_types)}: Processing...")
        
        result = find_neuron_fixed_point(ntype, reference_point, grn)
        if result and result['error'] < 0.1:  # Reasonable error threshold
            neuron_fixed_points[ntype] = result
    
    print(f"\nFound {len(neuron_fixed_points)}/{len(neuron_types)} neuron-type fixed points")
    
    if len(neuron_fixed_points) > 0:
        # Save results
        with open('results/grn/neuron_fixed_points.pkl', 'wb') as f:
            pickle.dump(neuron_fixed_points, f)
        
        # Create summary
        summary_data = []
        for ntype, result in neuron_fixed_points.items():
            summary_data.append({
                'neuron_type': ntype,
                'n_cells': result['n_cells'],
                'error': result['error'],
                'fp_norm': np.linalg.norm(result['fixed_point'])
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('results/grn/neuron_fixed_points_summary.csv', index=False)
        
        print(f"\n✅ Saved {len(neuron_fixed_points)} fixed points")
        
        # Create visualization
        print("\nCreating visualization...")
        
        # Collect fixed points
        fp_matrix = np.array([data['fixed_point'] for data in neuron_fixed_points.values()])
        neuron_names = list(neuron_fixed_points.keys())
        
        # PCA projection
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        fp_2d = pca.fit_transform(fp_matrix)
        
        plt.figure(figsize=(12, 10))
        plt.scatter(fp_2d[:, 0], fp_2d[:, 1], s=100, alpha=0.7, edgecolor='black', c='blue')
        
        # Add some labels
        for i, name in enumerate(neuron_names):
            if i % 5 == 0:  # Label every 5th
                plt.annotate(name.split('_')[0], 
                            (fp_2d[i, 0], fp_2d[i, 1]),
                            xytext=(5, 5), textcoords='offset points',
                            fontsize=8)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
        plt.title(f'Neuronal Identity Attractors ({len(neuron_fixed_points)} types)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/phase3/neuron_attractors_pca.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Saved visualization: figures/phase3/neuron_attractors_pca.png")
        
    else:
        print("❌ Could not find neuron-type-specific fixed points")
        
else:
    print("❌ Cannot proceed without at least one reference fixed point")

print("\n" + "="*60)
print("DIAGNOSTIC: Check ODE Parameters")
print("="*60)

# Check if parameters might be causing issues
print("\nChecking ODE parameters...")
print(f"Hill coefficients: mean={grn.hill_coeffs.mean():.2f}, range=[{grn.hill_coeffs.min():.2f}, {grn.hill_coeffs.max():.2f}]")
print(f"Degradation rates: mean={grn.degradation_rates.mean():.2f}, range=[{grn.degradation_rates.min():.2f}, {grn.degradation_rates.max():.2f}]")
print(f"Production rates: mean={grn.production_rates.mean():.2f}, range=[{grn.production_rates.min():.2f}, {grn.production_rates.max():.2f}]")
print(f"Half-max: mean={grn.half_max.mean():.2f}, range=[{grn.half_max.min():.2f}, {grn.half_max.max():.2f}]")

# Suggest parameter adjustments if needed
if grn.production_rates.mean() > 50:
    print("\n⚠️ Warning: Production rates might be too high for stability")
    print("  Consider reducing production_rate max in config")

if grn.hill_coeffs.mean() > 3:
    print("\n⚠️ Warning: Hill coefficients might be too steep")
    print("  Consider reducing hill_coefficients max in config")

print("\n" + "="*60)
print("FIXED POINT FINDING - INTERIM RESULTS")
print("="*60)
print(f"\nNeuron types analyzed: {len(neuron_types)}")
print(f"Fixed points found: {len(neuron_fixed_points) if 'neuron_fixed_points' in locals() else 0}")
print(f"Success rate: {(len(neuron_fixed_points) if 'neuron_fixed_points' in locals() else 0)/len(neuron_types)*100:.1f}%")

if 'neuron_fixed_points' in locals() and len(neuron_fixed_points) > 0:
    print(f"\n✅ PROCEED TO STABILITY ANALYSIS")
    print(f"Files saved:")
    print(f"  - results/grn/neuron_fixed_points.pkl")
    print(f"  - results/grn/neuron_fixed_points_summary.csv")
    print(f"  - figures/phase3/neuron_attractors_pca.png")
else:
    print(f"\n❌ NEED PARAMETER ADJUSTMENT")
    print(f"Next: Adjust ODE parameters and try again")
