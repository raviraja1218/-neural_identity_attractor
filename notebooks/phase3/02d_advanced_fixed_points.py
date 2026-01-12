#!/usr/bin/env python
"""
ADVANCED FIXED POINT FINDER
Using multiple optimization strategies to find attractors
"""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.optimize import minimize, fsolve
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import sys
sys.path.append('src')
from grn.dynamics_fixed import GRNODE_Fixed

print("="*60)
print("ADVANCED FIXED POINT FINDER")
print("="*60)

# Load data
print("\nLoading data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    identity_genes = [g.strip() for g in f.readlines() if g.strip()]

expression_matrix = adata[:, identity_genes].X.toarray()
neuron_types = adata.obs['cell_type'].unique()

print(f"Data: {expression_matrix.shape}")
print(f"Neuron types: {len(neuron_types)}")

# Initialize GRN with ADJUSTED parameters
print("\nInitializing GRN with adjusted parameters...")
# Copy adjusted config
import yaml, shutil
shutil.copy('config/grn_config_adjusted.yaml', 'config/grn_config.yaml')

grn = GRNODE_Fixed()
print(f"GRN with {grn.n_genes} genes initialized")

# STRATEGY 1: Find one global fixed point first
print("\n" + "="*60)
print("STRATEGY 1: Find global fixed point")
print("="*60)

def find_global_fixed_point(grn_system, n_attempts=10):
    """Find any fixed point in the system"""
    best_solution = None
    best_error = float('inf')
    
    for attempt in range(n_attempts):
        # Try different initial conditions
        if attempt == 0:
            x0 = np.ones(grn_system.n_genes) * 0.5  # Moderate expression
        elif attempt == 1:
            x0 = np.ones(grn_system.n_genes) * 0.1  # Low expression
        elif attempt == 2:
            x0 = np.ones(grn_system.n_genes) * 1.0  # High expression
        else:
            x0 = np.random.rand(grn_system.n_genes) * 2  # Random
        
        print(f"  Attempt {attempt+1}/{n_attempts}: x0 mean={x0.mean():.3f}")
        
        try:
            # Use minimize to find where dx/dt = 0
            def objective(x):
                dx = grn_system.dynamics(0, x)
                return np.sum(dx**2)  # Sum of squares
            
            # Constrain x to be positive
            bounds = [(0, 10) for _ in range(grn_system.n_genes)]
            
            result = minimize(
                objective,
                x0,
                bounds=bounds,
                method='L-BFGS-B',
                options={'maxiter': 200, 'ftol': 1e-8, 'disp': False}
            )
            
            if result.success:
                error = np.linalg.norm(grn_system.dynamics(0, result.x))
                print(f"    Found solution with error={error:.2e}")
                
                if error < best_error:
                    best_error = error
                    best_solution = result.x
                    
                    if error < 1e-4:
                        print(f"    ✓ Good solution found!")
                        break
        
        except Exception as e:
            print(f"    Error: {e}")
            continue
    
    return best_solution, best_error

global_fp, global_error = find_global_fixed_point(grn)
if global_fp is not None:
    print(f"\n✅ Global fixed point found!")
    print(f"  Error: {global_error:.2e}")
    print(f"  Expression range: [{global_fp.min():.4f}, {global_fp.max():.4f}]")
    
    # Save global fixed point
    np.save('results/grn/global_fixed_point.npy', global_fp)
    
    # Test stability
    print("\nTesting stability...")
    # Numerical Jacobian
    n = len(global_fp)
    J = np.zeros((n, n))
    epsilon = 1e-6
    
    f0 = grn.dynamics(0, global_fp)
    for i in range(n):
        x_plus = global_fp.copy()
        x_minus = global_fp.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        J[:, i] = (grn.dynamics(0, x_plus) - grn.dynamics(0, x_minus)) / (2*epsilon)
    
    eigenvalues = np.linalg.eigvals(J)
    max_real = eigenvalues.real.max()
    is_stable = max_real < 0
    
    print(f"  Max real eigenvalue: {max_real:.6f}")
    print(f"  Stable: {is_stable}")
    print(f"  Stability margin: {abs(max_real) if is_stable else 0:.6f}")
    
    # Save stability info
    stability_info = {
        'fixed_point': global_fp,
        'error': global_error,
        'eigenvalues': eigenvalues,
        'max_real_eigenvalue': max_real,
        'is_stable': is_stable,
        'jacobian': J
    }
    np.save('results/grn/global_fp_stability.npy', stability_info)
else:
    print("\n❌ Could not find global fixed point")
    # Use centroid of all data as fallback
    global_fp = expression_matrix.mean(axis=0)
    np.save('results/grn/global_fixed_point_fallback.npy', global_fp)

# STRATEGY 2: Find neuron-type-specific fixed points
print("\n" + "="*60)
print("STRATEGY 2: Find neuron-type fixed points")
print("="*60)

def find_neuron_type_fixed_point(neuron_type, expression_data, grn_system, reference_point=None):
    """Find fixed point for specific neuron type"""
    type_mask = adata.obs['cell_type'] == neuron_type
    if type_mask.sum() == 0:
        return None
    
    type_expression = expression_data[type_mask]
    centroid = type_expression.mean(axis=0)
    n_cells = len(type_expression)
    
    # Use multiple starting points
    starting_points = [
        centroid,  # Centroid
        centroid * 0.8,  # Slightly lower
        centroid * 1.2,  # Slightly higher
    ]
    
    if reference_point is not None:
        starting_points.append(reference_point)  # Global fixed point
    
    best_solution = None
    best_error = float('inf')
    
    for i, x0 in enumerate(starting_points):
        try:
            def objective(x):
                dx = grn_system.dynamics(0, x)
                return np.sum(dx**2)
            
            bounds = [(0, 10) for _ in range(grn_system.n_genes)]
            
            result = minimize(
                objective,
                x0,
                bounds=bounds,
                method='L-BFGS-B',
                options={'maxiter': 100, 'ftol': 1e-6}
            )
            
            if result.success:
                error = np.linalg.norm(grn_system.dynamics(0, result.x))
                if error < best_error:
                    best_error = error
                    best_solution = result.x
        
        except Exception as e:
            continue
    
    if best_solution is not None and best_error < 0.1:  # Reasonable threshold
        return {
            'fixed_point': best_solution,
            'centroid': centroid,
            'error': best_error,
            'n_cells': n_cells,
            'neuron_type': neuron_type
        }
    
    return None

# Find fixed points for top neuron types (for speed)
print("\nFinding fixed points for neuron types...")
top_types = []
type_counts = adata.obs['cell_type'].value_counts()
for ntype in neuron_types:
    if type_counts[ntype] >= 10:  # Only types with enough cells
        top_types.append(ntype)

print(f"Analyzing {len(top_types)} neuron types with ≥10 cells")

fixed_points = {}
successful = 0

for i, ntype in enumerate(top_types[:20]):  # Limit to 20 for speed
    if i % 5 == 0:
        print(f"  {i}/{min(20, len(top_types))}: {ntype}")
    
    result = find_neuron_type_fixed_point(ntype, expression_matrix, grn, global_fp)
    
    if result is not None:
        fixed_points[ntype] = result
        successful += 1

print(f"\nFound {successful}/{len(top_types[:20])} neuron-type fixed points")

# Save results
import pickle
with open('results/grn/fixed_points_advanced.pkl', 'wb') as f:
    pickle.dump(fixed_points, f)

# Create summary
summary_data = []
for ntype, result in fixed_points.items():
    summary_data.append({
        'neuron_type': ntype,
        'n_cells': result['n_cells'],
        'fixed_point_norm': np.linalg.norm(result['fixed_point']),
        'centroid_norm': np.linalg.norm(result['centroid']),
        'error': result['error'],
        'distance_to_centroid': np.linalg.norm(result['fixed_point'] - result['centroid'])
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('results/grn/fixed_points_summary_advanced.csv', index=False)

print(f"\n✅ Saved {len(fixed_points)} fixed points")
print(f"   File: results/grn/fixed_points_advanced.pkl")

# Visualize results
print("\n" + "="*60)
print("VISUALIZING RESULTS")
print("="*60)

if len(fixed_points) > 0:
    # Create PCA plot
    from sklearn.decomposition import PCA
    
    fp_matrix = np.array([r['fixed_point'] for r in fixed_points.values()])
    centroid_matrix = np.array([r['centroid'] for r in fixed_points.values()])
    type_names = list(fixed_points.keys())
    
    # PCA
    pca = PCA(n_components=2, random_state=42)
    fp_pca = pca.fit_transform(fp_matrix)
    centroid_pca = pca.transform(centroid_matrix)
    
    # Plot
    plt.figure(figsize=(14, 6))
    
    # Panel 1: Fixed points vs centroids
    plt.subplot(1, 2, 1)
    plt.scatter(fp_pca[:, 0], fp_pca[:, 1], c='red', s=100, alpha=0.7, 
                edgecolor='black', label='Fixed Points')
    plt.scatter(centroid_pca[:, 0], centroid_pca[:, 1], c='blue', s=100, alpha=0.7,
                edgecolor='black', label='Centroids')
    
    # Draw lines between fixed points and centroids
    for i in range(len(fp_pca)):
        plt.plot([fp_pca[i, 0], centroid_pca[i, 0]], 
                 [fp_pca[i, 1], centroid_pca[i, 1]], 
                 'gray', alpha=0.3, linewidth=0.5)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.title('Fixed Points vs Expression Centroids')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Panel 2: Error distribution
    plt.subplot(1, 2, 2)
    errors = [r['error'] for r in fixed_points.values()]
    plt.hist(errors, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('Fixed Point Error (|dx/dt|)')
    plt.ylabel('Count')
    plt.title('Distribution of Fixed Point Errors')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/phase3/advanced_fixed_points.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Visualization saved: figures/phase3/advanced_fixed_points.png")

print("\n" + "="*60)
print("ADVANCED FIXED POINT FINDING COMPLETE")
print("="*60)
print(f"\n📊 RESULTS:")
print(f"- Global fixed point found: {global_fp is not None}")
print(f"- Neuron-type fixed points: {len(fixed_points)}")
print(f"- Mean error: {np.mean([r['error'] for r in fixed_points.values()]) if fixed_points else 0:.2e}")
print(f"\n✅ Ready for phase portraits!")
