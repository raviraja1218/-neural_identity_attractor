#!/usr/bin/env python
# coding: utf-8

# # PHASE 3.2: Fixed Point Analysis
# ## Finding attractor states for neuronal identities

# In[ ]:


# Import libraries
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from scipy.linalg import eig
import pickle
import sys
sys.path.append('src')

# Import our fixed ODE
from grn.dynamics_fixed import GRNODE_Fixed

print("Phase 3.2: Fixed Point Analysis")


# In[ ]:


# Load data
print("Loading data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
print(f"Dataset shape: {adata.shape}")

# Load gene list
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    identity_genes = [g.strip() for g in f.readlines() if g.strip()]

print(f"Identity genes: {len(identity_genes)}")

# Get expression matrix for identity genes
expression_matrix = adata[:, identity_genes].X.toarray()  # 1801 neurons × 98 genes
print(f"Expression matrix: {expression_matrix.shape}")

# Get neuron types
neuron_types = adata.obs['cell_type'].unique()
print(f"Number of neuron types: {len(neuron_types)}")


# In[ ]:


# Initialize GRN ODE
print("Initializing GRN ODE...")
grn = GRNODE_Fixed()
print(f"GRN has {grn.n_genes} genes")

# Verify genes match
print(f"First 5 ODE genes: {grn.gene_names[:5]}")
print(f"First 5 identity genes: {identity_genes[:5]}")

# Save ODE parameters for reproducibility
grn.save_parameters('results/grn/ode_parameters_phase3_2.pkl')


# ## Find Fixed Points for Each Neuron Type

# In[ ]:


def find_fixed_point_for_neuron_type(neuron_type, expression_data, grn_system, max_iter=500):
    """Find fixed point (attractor) for a specific neuron type"""
    # Get all cells of this type
    type_mask = adata.obs['cell_type'] == neuron_type
    if type_mask.sum() == 0:
        return None
    
    type_expression = expression_data[type_mask]
    
    # Use mean expression as initial guess
    initial_guess = type_expression.mean(axis=0)
    
    # Define function for root finding (dx/dt = 0)
    def f_zero(x):
        return grn_system.dynamics(0, x)
    
    try:
        # Use fsolve to find fixed point
        fixed_point, info, ier, mesg = fsolve(
            f_zero,
            initial_guess,
            full_output=True,
            maxfev=max_iter,
            xtol=1e-6
        )
        
        if ier == 1:  # Solution found
            # Verify it's actually a fixed point
            dxdt = f_zero(fixed_point)
            max_error = np.abs(dxdt).max()
            
            if max_error < 1e-4:
                return {
                    'fixed_point': fixed_point,
                    'initial_guess': initial_guess,
                    'converged': True,
                    'error': max_error,
                    'iterations': info['nfev'],
                    'neuron_type': neuron_type,
                    'n_cells': len(type_expression)
                }
            else:
                print(f"  Warning: Solution not accurate for {neuron_type} (error={max_error:.2e})")
                return None
        else:
            print(f"  Warning: fsolve failed for {neuron_type}: {mesg}")
            return None
            
    except Exception as e:
        print(f"  Error finding fixed point for {neuron_type}: {e}")
        return None


# In[ ]:


# Find fixed points for all neuron types
print("Finding fixed points for neuron types...")

fixed_points = {}
successful_types = []
failed_types = []

for i, ntype in enumerate(neuron_types):
    if i % 10 == 0:
        print(f"  {i}/{len(neuron_types)}: Processing...")
    
    result = find_fixed_point_for_neuron_type(ntype, expression_matrix, grn)
    
    if result is not None:
        fixed_points[ntype] = result
        successful_types.append(ntype)
    else:
        failed_types.append(ntype)

print(f"\nResults: {len(successful_types)} successful, {len(failed_types)} failed")


# In[ ]:


# Save fixed points
with open('results/grn/fixed_points.pkl', 'wb') as f:
    pickle.dump(fixed_points, f)

# Create summary table
summary_data = []
for ntype, result in fixed_points.items():
    fp_norm = np.linalg.norm(result['fixed_point'])
    summary_data.append({
        'neuron_type': ntype,
        'n_cells': result['n_cells'],
        'fixed_point_norm': fp_norm,
        'convergence_error': result['error'],
        'iterations': result['iterations'],
        'converged': result['converged']
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('results/grn/fixed_points_summary.csv', index=False)

print(f"Saved {len(fixed_points)} fixed points")
print(f"Summary saved to: results/grn/fixed_points_summary.csv")


# ## Stability Analysis of Fixed Points

# In[ ]:


def analyze_stability(fixed_point, grn_system):
    """Calculate stability metrics for a fixed point"""
    # Numerical Jacobian using finite differences
    n = len(fixed_point)
    J = np.zeros((n, n))
    epsilon = 1e-6
    
    f0 = grn_system.dynamics(0, fixed_point)
    
    for i in range(n):
        x_plus = fixed_point.copy()
        x_minus = fixed_point.copy()
        
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        
        f_plus = grn_system.dynamics(0, x_plus)
        f_minus = grn_system.dynamics(0, x_minus)
        
        J[:, i] = (f_plus - f_minus) / (2 * epsilon)
    
    # Calculate eigenvalues
    eigenvalues = eig(J)[0]
    
    # Stability criteria
    max_real = eigenvalues.real.max()
    is_stable = max_real < 0
    
    # Additional metrics
    stability_margin = -max_real if is_stable else 0
    
    return {
        'jacobian': J,
        'eigenvalues': eigenvalues,
        'max_real_eigenvalue': max_real,
        'is_stable': is_stable,
        'stability_margin': stability_margin,
        'oscillation_freq': np.abs(eigenvalues.imag).mean()
    }


# In[ ]:


# Analyze stability for all fixed points
print("Analyzing stability...")

stability_results = {}
stable_count = 0

for ntype, fp_data in fixed_points.items():
    fixed_point = fp_data['fixed_point']
    
    stability = analyze_stability(fixed_point, grn)
    stability_results[ntype] = stability
    
    if stability['is_stable']:
        stable_count += 1

print(f"Stable attractors: {stable_count}/{len(fixed_points)} ({stable_count/len(fixed_points)*100:.1f}%)")


# In[ ]:


# Save stability results
with open('results/grn/stability_results.pkl', 'wb') as f:
    pickle.dump(stability_results, f)

# Create stability summary
stability_data = []
for ntype, result in stability_results.items():
    stability_data.append({
        'neuron_type': ntype,
        'max_real_eigenvalue': result['max_real_eigenvalue'],
        'is_stable': result['is_stable'],
        'stability_margin': result['stability_margin'],
        'oscillation_frequency': result['oscillation_freq']
    })

stability_df = pd.DataFrame(stability_data)
stability_df.to_csv('results/grn/stability_summary.csv', index=False)

print("Stability analysis saved")


# ## Visualize Results

# In[ ]:


# Create visualization of fixed points
print("Creating visualizations...")

# 1. 2D PCA projection of fixed points
from sklearn.decomposition import PCA

# Collect all fixed points
fp_matrix = np.array([data['fixed_point'] for data in fixed_points.values()])
neuron_type_names = list(fixed_points.keys())

# Reduce to 2D
pca = PCA(n_components=2, random_state=42)
fp_2d = pca.fit_transform(fp_matrix)

# Plot
plt.figure(figsize=(12, 10))

# Color by neuron category (simplified)
colors = []
for ntype in neuron_type_names:
    if 'motor' in ntype.lower():
        colors.append('red')
    elif 'sensory' in ntype.lower():
        colors.append('blue')
    elif 'interneuron' in ntype.lower():
        colors.append('green')
    else:
        colors.append('gray')

plt.scatter(fp_2d[:, 0], fp_2d[:, 1], c=colors, s=100, alpha=0.7, edgecolor='black')

# Add labels for major types
for i, ntype in enumerate(neuron_type_names):
    if i % 5 == 0:  # Label every 5th to avoid clutter
        plt.annotate(ntype.split('_')[0], 
                    (fp_2d[i, 0], fp_2d[i, 1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8)

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
plt.title('Fixed Points (Attractors) for Neuronal Identities', fontsize=14)
plt.grid(True, alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', edgecolor='black', label='Motor neurons'),
    Patch(facecolor='blue', edgecolor='black', label='Sensory neurons'),
    Patch(facecolor='green', edgecolor='black', label='Interneurons'),
    Patch(facecolor='gray', edgecolor='black', label='Other')
]
plt.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.savefig('figures/phase3/fixed_points_pca.png', dpi=300, bbox_inches='tight')
plt.show()


# In[ ]:


# 2. Stability visualization
plt.figure(figsize=(14, 5))

# Panel A: Histogram of max real eigenvalues
plt.subplot(1, 2, 1)
max_eigs = [r['max_real_eigenvalue'] for r in stability_results.values()]
plt.hist(max_eigs, bins=30, alpha=0.7, color='blue', edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Stability boundary')
plt.xlabel('Maximum Real Eigenvalue')
plt.ylabel('Number of Neuron Types')
plt.title('Distribution of Attractor Stability')
plt.legend()
plt.grid(True, alpha=0.3)

# Panel B: Stability margin vs fixed point norm
plt.subplot(1, 2, 2)
stability_margins = [r['stability_margin'] for r in stability_results.values()]
fp_norms = summary_df['fixed_point_norm'].values

scatter = plt.scatter(fp_norms, stability_margins, 
                      c=max_eigs, cmap='RdBu_r', 
                      s=50, alpha=0.7, edgecolor='black')

plt.xlabel('Fixed Point Norm (expression magnitude)')
plt.ylabel('Stability Margin (larger = more stable)')
plt.title('Stability vs Expression Level')
plt.colorbar(scatter, label='Max Real Eigenvalue')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase3/stability_analysis.png', dpi=300, bbox_inches='tight')
plt.show()


# ## Summary and Validation

# In[ ]:


# Final summary
print("="*60)
print("PHASE 3.2: FIXED POINT ANALYSIS - COMPLETE")
print("="*60)

print(f"\n📊 RESULTS SUMMARY:")
print(f"1. Neuron types analyzed: {len(neuron_types)}")
print(f"2. Fixed points found: {len(fixed_points)}")
print(f"3. Stable attractors: {stable_count} ({stable_count/len(fixed_points)*100:.1f}%)")
print(f"4. Mean stability margin: {np.mean(stability_margins):.4f}")
print(f"5. Mean fixed point norm: {np.mean(fp_norms):.4f}")

print(f"\n💾 FILES SAVED:")
print(f"1. Fixed points: results/grn/fixed_points.pkl")
print(f"2. Fixed points summary: results/grn/fixed_points_summary.csv")
print(f"3. Stability results: results/grn/stability_results.pkl")
print(f"4. Stability summary: results/grn/stability_summary.csv")
print(f"5. ODE parameters: results/grn/ode_parameters_phase3_2.pkl")
print(f"6. Figures: figures/phase3/fixed_points_pca.png")
print(f"7. Figures: figures/phase3/stability_analysis.png")

print(f"\n✅ PHASE 3.2 COMPLETE! Ready for Phase 3.3.")

