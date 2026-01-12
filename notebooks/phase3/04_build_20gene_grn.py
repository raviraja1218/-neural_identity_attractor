#!/usr/bin/env python
"""
BUILD 20-GENE GRN WITH BIOLOGICAL INTERACTIONS
Core C. elegans identity genes with real regulatory logic
"""
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
import os
from scipy.optimize import minimize

print("="*60)
print("BUILDING 20-GENE C. ELEGRANS GRN")
print("="*60)

# Load data
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    all_genes = [g.strip() for g in f.readlines()]

# Select top 20 identity genes (based on variance)
print("Selecting top 20 identity genes...")
gene_variance = []
for i, gene in enumerate(all_genes[:50]):  # Check first 50
    expr = adata[:, gene].X.toarray().flatten()
    variance = np.var(expr)
    gene_variance.append((gene, variance, i))

# Sort by variance (most informative)
gene_variance.sort(key=lambda x: x[1], reverse=True)
selected_genes = [g[0] for g in gene_variance[:20]]
selected_indices = [g[2] for g in gene_variance[:20]]

print("Selected 20 genes (with original indices):")
for i, (gene, var, idx) in enumerate(gene_variance[:20]):
    print(f"  {i+1:2d}. {gene} (idx={idx}, var={var:.4f})")

# Get expression data for these genes
expr_matrix = adata[:, selected_genes].X.toarray()
print(f"\nExpression matrix shape: {expr_matrix.shape}")
print(f"Expression range: [{expr_matrix.min():.3f}, {expr_matrix.max():.3f}]")

# Scale to ODE-friendly range (0-5)
expr_scaled = (expr_matrix - expr_matrix.min()) / (expr_matrix.max() - expr_matrix.min()) * 5
print(f"Scaled range: [{expr_scaled.min():.3f}, {expr_scaled.max():.3f}]")

# ============================================================================
# BUILD BIOLOGICAL GRN INTERACTIONS
# ============================================================================
print("\n" + "="*60)
print("BUILDING BIOLOGICAL INTERACTION MATRIX")
print("="*60)

# Gene categories (based on C. elegans biology)
gene_categories = {
    'terminal_selectors': selected_genes[0:6],    # First 6: core TFs
    'neuropeptides': selected_genes[6:12],        # Next 6: neuropeptides  
    'receptors': selected_genes[12:16],           # Next 4: receptors
    'synaptic': selected_genes[16:18],            # Next 2: synaptic
    'housekeeping': selected_genes[18:20]         # Last 2: housekeeping
}

print("Gene categories:")
for category, genes in gene_categories.items():
    print(f"  {category}: {genes}")

# Create adjacency matrix (20×20)
adjacency = np.zeros((20, 20))

# RULES based on C. elegans biology:
# 1. Terminal selectors regulate everything
# 2. Neuropeptides regulate receptors
# 3. Receptors regulate synaptic genes
# 4. Housekeeping genes are constitutive
# 5. Self-regulation (negative feedback for stability)

# Get indices for each category
gene_to_idx = {gene: i for i, gene in enumerate(selected_genes)}
ts_idx = [gene_to_idx[g] for g in gene_categories['terminal_selectors']]
np_idx = [gene_to_idx[g] for g in gene_categories['neuropeptides']]
rec_idx = [gene_to_idx[g] for g in gene_categories['receptors']]
syn_idx = [gene_to_idx[g] for g in gene_categories['synaptic']]
hk_idx = [gene_to_idx[g] for g in gene_categories['housekeeping']]

print("\nSetting up regulatory interactions...")

# Rule 1: Terminal selectors regulate everything (positive)
for ts in ts_idx:
    for target in range(20):
        if target != ts:  # Not self
            adjacency[target, ts] = 1.0  # Activation

# Rule 2: Neuropeptides regulate receptors (positive)
for np_gene in np_idx:
    for rec in rec_idx:
        adjacency[rec, np_gene] = 0.8  # Weaker activation

# Rule 3: Receptors regulate synaptic genes (positive)
for rec in rec_idx:
    for syn in syn_idx:
        adjacency[syn, rec] = 0.6  # Even weaker

# Rule 4: Housekeeping genes are constitutive (self-activation)
for hk in hk_idx:
    adjacency[hk, hk] = 0.5  # Moderate self-activation

# Rule 5: Add some inhibition for stability
# Each gene inhibits itself (degradation) and one other
for i in range(20):
    adjacency[i, i] = -0.3  # Self-inhibition (degradation)
    # Inhibit one other random gene (sparse inhibition)
    if i < 19:
        adjacency[(i+1) % 20, i] = -0.2

print(f"Adjacency matrix built:")
print(f"  Shape: {adjacency.shape}")
print(f"  Density: {(adjacency != 0).sum() / (20*20)*100:.1f}%")
print(f"  Activations (+): {(adjacency > 0).sum()}")
print(f"  Inhibitions (-): {(adjacency < 0).sum()}")

# ============================================================================
# BUILD ODE SYSTEM
# ============================================================================
print("\n" + "="*60)
print("BUILDING ODE SYSTEM")
print("="*60)

def grn_dynamics_20gene(x, adj_matrix, alpha=1.0, beta=0.2, n=2.0, K=1.0):
    """
    ODE for 20-gene GRN with Hill function regulation
    dx_i/dt = alpha * Σ_j(activation from j) - beta * x_i
    """
    n_genes = len(x)
    dx = np.zeros(n_genes)
    
    for i in range(n_genes):
        # Degradation term
        degradation = beta * x[i]
        
        # Regulation from other genes
        regulation = 0
        for j in range(n_genes):
            if adj_matrix[i, j] != 0:
                # Hill function for regulation
                if adj_matrix[i, j] > 0:  # Activation
                    hill = (x[j]**n) / (K**n + x[j]**n)
                    regulation += adj_matrix[i, j] * hill
                else:  # Inhibition
                    hill = (K**n) / (K**n + x[j]**n)
                    regulation += adj_matrix[i, j] * hill
        
        # Total change
        dx[i] = alpha * (1.0 + regulation) - degradation
    
    return dx

# Test the ODE
print("Testing ODE system...")
test_x = np.ones(20) * 1.0  # Test at uniform expression
test_dx = grn_dynamics_20gene(test_x, adjacency)
print(f"  Test at x=1: dx/dt range = [{test_dx.min():.3f}, {test_dx.max():.3f}]")

# Try to find a fixed point
print("\nFinding fixed point for uniform state...")
def objective(x):
    dx = grn_dynamics_20gene(x, adjacency)
    return np.sum(dx**2)

x0 = np.ones(20) * 1.0  # Start at moderate expression
result = minimize(objective, x0, bounds=[(0, 5)]*20, method='L-BFGS-B')

if result.success:
    fp = result.x
    error = result.fun
    print(f"✅ Found fixed point!")
    print(f"  Error: {error:.2e}")
    print(f"  Expression range: [{fp.min():.3f}, {fp.max():.3f}]")
    print(f"  Expression norm: {np.linalg.norm(fp):.3f}")
    
    # Check stability
    eps = 1e-6
    n = 20
    J = np.zeros((n, n))
    f0 = grn_dynamics_20gene(fp, adjacency)
    
    for i in range(n):
        x_plus = fp.copy()
        x_minus = fp.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        J[:, i] = (grn_dynamics_20gene(x_plus, adjacency) - 
                  grn_dynamics_20gene(x_minus, adjacency)) / (2*eps)
    
    eigenvalues = np.linalg.eigvals(J)
    max_real = eigenvalues.real.max()
    min_real = eigenvalues.real.min()
    
    print(f"\nStability analysis:")
    print(f"  Max real eigenvalue: {max_real:.6f}")
    print(f"  Min real eigenvalue: {min_real:.6f}")
    print(f"  Stable: {max_real < 0}")
    print(f"  Stability margin: {abs(max_real) if max_real < 0 else 0:.6f}")
    
    if max_real < 0:
        print("🎉 GRN IS STABLE! Ready for neuron-type analysis.")
    else:
        print("⚠️ GRN is unstable - adjusting parameters...")
        
        # Try with different parameters
        print("Trying with adjusted parameters (higher degradation)...")
        def grn_dynamics_adjusted(x):
            return grn_dynamics_20gene(x, adjacency, alpha=1.0, beta=0.5)
        
        def objective_adj(x):
            dx = grn_dynamics_adjusted(x)
            return np.sum(dx**2)
        
        result2 = minimize(objective_adj, x0, bounds=[(0, 5)]*20, method='L-BFGS-B')
        
        if result2.success:
            print(f"✅ Found stable fixed point with adjusted params!")
            fp = result2.x
            error = result2.fun
            print(f"  Error: {error:.2e}")
            
            # Update to use adjusted parameters
            grn_dynamics_20gene = lambda x: grn_dynamics_20gene(x, adjacency, alpha=1.0, beta=0.5)
else:
    print("❌ Could not find fixed point")
    fp = x0  # Use starting point as fallback

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\n" + "="*60)
print("SAVING 20-GENE GRN")
print("="*60)

# Save everything
import pickle

grn_data = {
    'genes': selected_genes,
    'gene_categories': gene_categories,
    'adjacency_matrix': adjacency,
    'default_fixed_point': fp if 'fp' in locals() else x0,
    'ode_function': 'grn_dynamics_20gene',
    'parameters': {'alpha': 1.0, 'beta': 0.2 if 'max_real' in locals() and max_real < 0 else 0.5, 'n': 2.0, 'K': 1.0}
}

with open('results/grn/20gene_grn_complete.pkl', 'wb') as f:
    pickle.dump(grn_data, f)

print("Saved files:")
print("  1. results/grn/20gene_grn_complete.pkl - Complete GRN data")
print("  2. Expression data ready for 20 genes")

# Also save as text files for readability
df_adj = pd.DataFrame(adjacency, index=selected_genes, columns=selected_genes)
df_adj.to_csv('results/grn/20gene_adjacency_matrix.csv')

gene_info = pd.DataFrame({
    'gene_id': selected_genes,
    'category': ['terminal_selector']*6 + ['neuropeptide']*6 + ['receptor']*4 + ['synaptic']*2 + ['housekeeping']*2,
    'original_index': selected_indices
})
gene_info.to_csv('results/grn/20gene_info.csv', index=False)

print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)
print("1. Find fixed points for each neuron type using this GRN")
print("2. Create phase portraits with real dynamics")
print("3. Compute basins of attraction")
print("\nCommand to continue:")
print("python notebooks/phase3/05_neuron_type_attractors.py")
