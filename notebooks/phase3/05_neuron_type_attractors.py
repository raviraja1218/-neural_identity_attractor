#!/usr/bin/env python
"""
FIND ATTRACTORS FOR EACH NEURON TYPE
Using the 20-gene GRN
"""
import numpy as np
import pandas as pd
import scanpy as sc
import pickle
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.decomposition import PCA

print("="*60)
print("FINDING NEURON-TYPE ATTRACTORS")
print("="*60)

# Load 20-gene GRN
print("Loading 20-gene GRN...")
with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

genes = grn_data['genes']
adjacency = grn_data['adjacency_matrix']
params = grn_data['parameters']

print(f"GRN loaded: {len(genes)} genes")
print(f"Parameters: alpha={params.get('alpha', 1.0)}, beta={params.get('beta', 0.2)}")

# Define ODE function
def grn_dynamics(x, adj_matrix=adjacency, alpha=params.get('alpha', 1.0), 
                 beta=params.get('beta', 0.2), n=params.get('n', 2.0), K=params.get('K', 1.0)):
    n_genes = len(x)
    dx = np.zeros(n_genes)
    
    for i in range(n_genes):
        degradation = beta * x[i]
        regulation = 0
        
        for j in range(n_genes):
            if adj_matrix[i, j] != 0:
                if adj_matrix[i, j] > 0:
                    hill = (x[j]**n) / (K**n + x[j]**n)
                    regulation += adj_matrix[i, j] * hill
                else:
                    hill = (K**n) / (K**n + x[j]**n)
                    regulation += adj_matrix[i, j] * hill
        
        dx[i] = alpha * (1.0 + regulation) - degradation
    
    return dx

# Load expression data
print("\nLoading expression data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')

# Get expression for our 20 genes
expr_matrix = adata[:, genes].X.toarray()

# Scale to ODE range (0-5)
expr_min = expr_matrix.min()
expr_max = expr_matrix.max()
expr_scaled = (expr_matrix - expr_min) / (expr_max - expr_min) * 5

print(f"Expression data: {expr_scaled.shape}")
print(f"Scaled range: [{expr_scaled.min():.3f}, {expr_scaled.max():.3f}]")

# Get neuron types
neuron_types = adata.obs['cell_type'].unique()
print(f"\nNumber of neuron types: {len(neuron_types)}")

# Filter to types with enough cells
type_counts = adata.obs['cell_type'].value_counts()
valid_types = [t for t in neuron_types if type_counts[t] >= 10]
print(f"Types with ≥10 cells: {len(valid_types)}")

# ============================================================================
# FIND ATTRACTORS FOR EACH NEURON TYPE
# ============================================================================
print("\n" + "="*60)
print("FINDING ATTRACTORS")
print("="*60)

def find_attractor_for_type(neuron_type, expression_data, ode_func, max_attempts=5):
    """Find fixed point/attractor for a neuron type"""
    # Get cells of this type
    type_mask = adata.obs['cell_type'] == neuron_type
    type_expr = expression_data[type_mask]
    
    if len(type_expr) == 0:
        return None
    
    # Use centroid as starting point
    centroid = type_expr.mean(axis=0)
    
    # Define objective function
    def objective(x):
        dx = ode_func(x)
        return np.sum(dx**2)
    
    # Try multiple starting points around centroid
    best_solution = None
    best_error = float('inf')
    
    for attempt in range(max_attempts):
        if attempt == 0:
            x0 = centroid
        elif attempt == 1:
            x0 = centroid * 0.8  # Lower
        elif attempt == 2:
            x0 = centroid * 1.2  # Higher
        else:
            # Random perturbation
            x0 = centroid + np.random.randn(len(centroid)) * 0.1
        
        try:
            result = minimize(objective, x0, bounds=[(0, 5)]*len(centroid),
                            method='L-BFGS-B', options={'maxiter': 100, 'ftol': 1e-8})
            
            if result.success:
                error = result.fun
                if error < best_error:
                    best_error = error
                    best_solution = result.x
                    
                    # Early exit if good enough
                    if error < 1e-4:
                        break
                        
        except Exception as e:
            continue
    
    if best_solution is not None and best_error < 0.1:
        return {
            'fixed_point': best_solution,
            'centroid': centroid,
            'error': best_error,
            'n_cells': len(type_expr),
            'neuron_type': neuron_type
        }
    
    return None

# Find attractors for valid types
print(f"\nFinding attractors for {len(valid_types)} neuron types...")
attractors = {}
successful = 0

for i, ntype in enumerate(valid_types[:15]):  # Limit to 15 for speed
    if i % 5 == 0:
        print(f"  Processing {i+1}/{min(15, len(valid_types))}: {ntype}")
    
    result = find_attractor_for_type(ntype, expr_scaled, grn_dynamics)
    
    if result is not None:
        attractors[ntype] = result
        successful += 1
        print(f"    ✓ Found attractor (error={result['error']:.2e})")

print(f"\n✅ Found {successful}/{min(15, len(valid_types))} attractors")

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save attractors
with open('results/grn/neuron_type_attractors_20gene.pkl', 'wb') as f:
    pickle.dump(attractors, f)

# Create summary table
summary_data = []
for ntype, result in attractors.items():
    fp = result['fixed_point']
    centroid = result['centroid']
    
    summary_data.append({
        'neuron_type': ntype,
        'n_cells': result['n_cells'],
        'error': result['error'],
        'fp_norm': np.linalg.norm(fp),
        'centroid_norm': np.linalg.norm(centroid),
        'distance_fp_centroid': np.linalg.norm(fp - centroid),
        'mean_expression': fp.mean(),
        'max_expression': fp.max(),
        'min_expression': fp.min()
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('results/grn/attractors_summary_20gene.csv', index=False)

print(f"Saved {len(attractors)} attractors:")
print(f"  1. results/grn/neuron_type_attractors_20gene.pkl")
print(f"  2. results/grn/attractors_summary_20gene.csv")

# ============================================================================
# VISUALIZE RESULTS
# ============================================================================
print("\n" + "="*60)
print("VISUALIZING ATTRACTORS")
print("="*60)

if len(attractors) > 0:
    # Prepare data for visualization
    fp_matrix = np.array([r['fixed_point'] for r in attractors.values()])
    centroid_matrix = np.array([r['centroid'] for r in attractors.values()])
    type_names = list(attractors.keys())
    
    # PCA
    pca = PCA(n_components=2, random_state=42)
    fp_pca = pca.fit_transform(fp_matrix)
    all_expr_pca = pca.transform(expr_scaled)
    
    # Create figure
    plt.figure(figsize=(16, 12))
    
    # Panel 1: All neurons with attractors
    plt.subplot(2, 2, 1)
    
    # Plot all neurons (transparent)
    plt.scatter(all_expr_pca[:, 0], all_expr_pca[:, 1], 
                c='gray', alpha=0.05, s=5, edgecolors='none')
    
    # Plot attractors
    colors = plt.cm.tab10(np.linspace(0, 1, len(fp_pca)))
    for i, (fp_2d, ntype) in enumerate(zip(fp_pca, type_names)):
        plt.scatter(fp_2d[0], fp_2d[1], c=[colors[i]], s=200,
                   marker='*', edgecolor='black', linewidth=1.5,
                   label=ntype.split('_')[0] if '_' in ntype else ntype[:8],
                   zorder=10)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.title('Neuronal Attractors in Gene Expression Space', fontsize=12)
    plt.legend(loc='upper right', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    
    # Panel 2: Error distribution
    plt.subplot(2, 2, 2)
    errors = [r['error'] for r in attractors.values()]
    plt.hist(errors, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Attractor Error (|dx/dt|)')
    plt.ylabel('Count')
    plt.title('Distribution of Attractor Errors', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Panel 3: Distance between fixed points and centroids
    plt.subplot(2, 2, 3)
    distances = [r['distance_fp_centroid'] for r in attractors.values()]
    plt.bar(range(len(distances)), distances, color='lightgreen', edgecolor='black')
    plt.xlabel('Neuron Type')
    plt.ylabel('Distance (FP to Centroid)')
    plt.title('How Far Attractors Are From Expression Centroids', fontsize=12)
    plt.xticks([])
    plt.grid(True, alpha=0.3, axis='y')
    
    # Panel 4: Expression levels at attractors
    plt.subplot(2, 2, 4)
    mean_expr = [r['mean_expression'] for r in attractors.values()]
    plt.scatter(range(len(mean_expr)), mean_expr, c=mean_expr, 
                cmap='viridis', s=100, edgecolor='black')
    plt.colorbar(label='Mean Expression')
    plt.xlabel('Neuron Type')
    plt.ylabel('Mean Expression at Attractor')
    plt.title('Expression Levels at Attractors', fontsize=12)
    plt.xticks([])
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/phase3/attractors_20gene_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Visualization saved: figures/phase3/attractors_20gene_analysis.png")

# ============================================================================
# CREATE PAPER FIGURE 1a (Updated)
# ============================================================================
print("\n" + "="*60)
print("CREATING PAPER FIGURE 1a (Updated)")
print("="*60)

if len(attractors) >= 3:  # Need at least 3 for good visualization
    # Simple PCA plot with attractors for paper
    plt.figure(figsize=(10, 8))
    
    # Color by broad neuron category
    neuron_colors = []
    for ntype in type_names:
        if any(motor in ntype.lower() for motor in ['motor', 'DA', 'DB', 'VA', 'VB', 'VC']):
            neuron_colors.append('red')
        elif any(sensory in ntype.lower() for sensory in ['sensory', 'ALM', 'PLM', 'AVM', 'PVM']):
            neuron_colors.append('blue')
        elif any(inter in ntype.lower() for inter in ['interneuron', 'AVA', 'AVE', 'AVD']):
            neuron_colors.append('green')
        else:
            neuron_colors.append('gray')
    
    # Plot attractors
    for i, (fp_2d, color) in enumerate(zip(fp_pca, neuron_colors)):
        plt.scatter(fp_2d[0], fp_2d[1], c=color, s=300,
                   marker='*', edgecolor='white', linewidth=2,
                   zorder=10)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', edgecolor='black', label='Motor Neurons'),
        Patch(facecolor='blue', edgecolor='black', label='Sensory Neurons'),
        Patch(facecolor='green', edgecolor='black', label='Interneurons'),
        Patch(facecolor='gray', edgecolor='black', label='Other')
    ]
    
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    plt.title('C. elegans Neuronal Identity Attractors', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/phase3/Figure1a_attractors_final.png', dpi=300, bbox_inches='tight')
    print(f"✅ Paper Figure 1a saved: figures/phase3/Figure1a_attractors_final.png")

print("\n" + "="*60)
print("PHASE 3.2 COMPLETE!")
print("="*60)
print(f"\n🎯 ACHIEVEMENTS:")
print(f"1. Built working 20-gene GRN with biological interactions")
print(f"2. Found attractors for {len(attractors)} neuron types")
print(f"3. Created updated Figure 1a for paper")
print(f"\n📁 OUTPUTS:")
print(f"  - results/grn/neuron_type_attractors_20gene.pkl")
print(f"  - results/grn/attractors_summary_20gene.csv")
print(f"  - figures/phase3/Figure1a_attractors_final.png")
print(f"  - figures/phase3/attractors_20gene_analysis.png")
print(f"\n🚀 NEXT: Create phase portraits with flow fields")
