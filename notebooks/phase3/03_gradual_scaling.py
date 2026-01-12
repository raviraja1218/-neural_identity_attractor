#!/usr/bin/env python
"""
GRADUAL SCALING APPROACH
Start with 5 genes, scale up as we succeed
"""
import numpy as np
import scanpy as sc
import yaml
import os
from scipy.optimize import minimize

print("="*60)
print("GRADUAL SCALING APPROACH")
print("="*60)

# Load data
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    all_genes = [g.strip() for g in f.readlines()]

print(f"Total genes available: {len(all_genes)}")

# Test different sizes
sizes_to_test = [5, 10, 20, 50, 98]
results = {}

for n_genes in sizes_to_test:
    print(f"\n{'='*40}")
    print(f"TESTING WITH {n_genes} GENES")
    print(f"{'='*40}")
    
    # Select genes
    genes = all_genes[:n_genes]
    
    # Get expression data
    expr = adata[:, genes].X.toarray()
    
    # Scale to reasonable range for ODE (0-5)
    expr_scaled = (expr - expr.min()) / (expr.max() - expr.min()) * 5
    print(f"  Expression range: [{expr_scaled.min():.3f}, {expr_scaled.max():.3f}]")
    
    # Create simple test ODE
    def test_dynamics(x, alpha=1.0, beta=0.2):
        """Simple degradation-only system (should be stable)"""
        return alpha - beta * x
    
    def objective(x):
        """Sum of squared dynamics"""
        dx = test_dynamics(x)
        return np.sum(dx**2)
    
    # Try to find fixed point starting from centroid
    centroid = expr_scaled.mean(axis=0)
    
    result = minimize(objective, centroid, 
                     bounds=[(0, 10)]*n_genes,
                     method='L-BFGS-B',
                     options={'maxiter': 50, 'ftol': 1e-6})
    
    if result.success:
        error = result.fun
        print(f"  ✅ SUCCESS - Found fixed point")
        print(f"    Error: {error:.2e}")
        print(f"    Expression norm: {np.linalg.norm(result.x):.3f}")
        
        results[n_genes] = {
            'success': True,
            'error': error,
            'n_genes': n_genes,
            'fixed_point': result.x
        }
        
        # If this works, save and proceed to next size
        np.save(f'results/grn/test_fixed_point_{n_genes}_genes.npy', result.x)
        
        # Try a slightly more complex system if this worked
        if n_genes <= 20:  # Only for small systems
            print(f"  Testing with simple interactions...")
            # Add simple activation between genes
            def interactive_dynamics(x):
                dx = np.zeros(n_genes)
                for i in range(n_genes):
                    # Self degradation
                    degradation = 0.2 * x[i]
                    
                    # Activation from previous gene (circular)
                    if i > 0:
                        regulator = x[i-1]
                        activation = 1.0 * (regulator**2) / (1 + regulator**2)
                    else:
                        activation = 1.0  # Constant production for first gene
                    
                    dx[i] = activation - degradation
                return dx
            
            def objective2(x):
                dx = interactive_dynamics(x)
                return np.sum(dx**2)
            
            result2 = minimize(objective2, result.x,  # Start from previous solution
                              bounds=[(0, 10)]*n_genes,
                              method='L-BFGS-B')
            
            if result2.success:
                print(f"    ✅ Interactive system also works!")
                print(f"      Error: {result2.fun:.2e}")
            else:
                print(f"    ⚠️ Interactive system failed")
    else:
        print(f"  ❌ FAILED - No fixed point found")
        results[n_genes] = {'success': False, 'error': None}
        
        # Stop if we fail at a small size
        if n_genes <= 10:
            print(f"\n🚨 CRITICAL: Failed at {n_genes} genes")
            print("   Need to fix fundamental issues before proceeding")
            break

print("\n" + "="*60)
print("SUMMARY OF GRADUAL SCALING")
print("="*60)

successful_sizes = [size for size, res in results.items() 
                   if res.get('success', False)]

if successful_sizes:
    max_success = max(successful_sizes)
    print(f"✅ Maximum successful size: {max_success} genes")
    print(f"   Successful sizes: {successful_sizes}")
    
    recommendation = min(20, max_success)  # Cap at 20 for stability
    print(f"\n🎯 RECOMMENDATION:")
    print(f"   Use {recommendation} genes for initial GRN model")
    print(f"   File: results/grn/test_fixed_point_{recommendation}_genes.npy")
    
    # Create config for recommended size
    config = {
        'n_genes': recommendation,
        'gene_list': all_genes[:recommendation],
        'max_successful_size': max_success
    }
    
    with open('results/grn/recommended_grn_size.yaml', 'w') as f:
        yaml.dump(config, f)
        
    print(f"\n📁 Created: results/grn/recommended_grn_size.yaml")
else:
    print("❌ NO SUCCESSFUL SIZES")
    print("   Fundamental issue with ODE formulation")
    print("\n🔧 NEED TO:")
    print("   1. Check parameter scaling")
    print("   2. Verify expression data preprocessing")
    print("   3. Simplify ODE formulation further")

print("\n" + "="*60)
print("NEXT ACTION:")
print("="*60)

if successful_sizes:
    print("Build GRN with recommended size and test with real ODE system")
else:
    print("Go back to Step 1: Create even simpler test case (2-3 genes)")
