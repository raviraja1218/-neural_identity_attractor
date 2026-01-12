#!/usr/bin/env python
"""
MINIMAL GRN TEST
Start with 5 genes only to get working system
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

print("="*60)
print("MINIMAL GRN TEST (5 genes)")
print("="*60)

# Simple GRN with 5 genes
# genes: [g0, g1, g2, g3, g4]
# interactions: g0 activates g1, g1 represses g2, etc.

def simple_grn_dynamics(x, params):
    """
    x: expression levels of 5 genes
    params: [alpha_i, beta_i, n_ij, K_ij]
    """
    dx = np.zeros(5)
    
    # Simple Hill functions
    for i in range(5):
        # Self-degradation
        degradation = params['beta'][i] * x[i]
        
        # Simple regulation: gene i-1 regulates gene i (circular)
        regulator = x[(i-1) % 5]
        activation = params['alpha'][i] * (regulator**2) / (1 + regulator**2)
        
        dx[i] = activation - degradation
    
    return dx

# Set parameters for STABLE system
params = {
    'alpha': np.array([2.0, 2.0, 2.0, 2.0, 2.0]),  # Production rates
    'beta': np.array([1.0, 1.0, 1.0, 1.0, 1.0])   # Degradation rates
}

print("Testing with KNOWN stable parameters...")

# Try to find fixed point
def objective(x):
    return np.sum(simple_grn_dynamics(x, params)**2)

# Multiple starting points
best_x = None
best_error = float('inf')

for attempt in range(20):
    x0 = np.random.rand(5) * 2  # Random start
    
    result = minimize(objective, x0, bounds=[(0, 5)]*5, 
                     method='L-BFGS-B', options={'maxiter': 100})
    
    if result.success:
        error = objective(result.x)
        if error < best_error:
            best_error = error
            best_x = result.x

if best_x is not None:
    print(f"✅ FOUND FIXED POINT!")
    print(f"  Error: {best_error:.2e}")
    print(f"  Expression: {best_x}")
    
    # Check stability numerically
    eps = 1e-6
    n = 5
    J = np.zeros((n, n))
    f0 = simple_grn_dynamics(best_x, params)
    
    for i in range(n):
        x_plus = best_x.copy()
        x_minus = best_x.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        J[:, i] = (simple_grn_dynamics(x_plus, params) - 
                  simple_grn_dynamics(x_minus, params)) / (2*eps)
    
    eigenvalues = np.linalg.eigvals(J)
    max_real = eigenvalues.real.max()
    
    print(f"  Max eigenvalue real part: {max_real:.6f}")
    print(f"  Stable: {max_real < 0}")
    
    if max_real < 0:
        print("\n🎉 SUCCESS! Minimal GRN has stable fixed point")
        
        # Save for next step
        np.save('results/grn/minimal_grn_fixed_point.npy', best_x)
        np.save('results/grn/minimal_grn_params.npy', params)
        
        # Test with expression data
        print("\nTesting with real C. elegans expression...")
        import scanpy as sc
        adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
        
        # Get 5 core genes if they exist
        core_genes = ['mec-3', 'unc-86', 'che-1', 'unc-30', 'ttx-3']
        # We'll use first 5 identity genes as proxy
        with open('processed/identity_genes_proper_ids.txt', 'r') as f:
            all_genes = [g.strip() for g in f.readlines()]
        
        test_genes = all_genes[:5]
        print(f"  Using genes: {test_genes}")
        
        # Get expression for these genes
        test_data = adata[:, test_genes].X.toarray()
        print(f"  Expression shape: {test_data.shape}")
        print(f"  Expression range: [{test_data.min():.3f}, {test_data.max():.3f}]")
        
        # Scale to match our ODE range (0-5)
        scaled_data = (test_data - test_data.min()) / (test_data.max() - test_data.min()) * 5
        print(f"  Scaled range: [{scaled_data.min():.3f}, {scaled_data.max():.3f}]")
        
        # Try to find fixed point starting from real data
        centroid = scaled_data.mean(axis=0)
        print(f"  Starting from centroid: {centroid}")
        
        result = minimize(objective, centroid, bounds=[(0, 5)]*5,
                         method='L-BFGS-B')
        
        if result.success:
            print(f"  ✅ Found fixed point from real data!")
            print(f"    Error: {result.fun:.2e}")
            print(f"    Expression: {result.x}")
        else:
            print(f"  ❌ Could not find fixed point from real data")
    else:
        print("\n❌ GRN is unstable - need to adjust parameters")
else:
    print("❌ Could not find any fixed point")

print("\n" + "="*60)
print("MINIMAL TEST COMPLETE")
print("="*60)
