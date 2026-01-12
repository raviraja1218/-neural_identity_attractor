#!/usr/bin/env python
"""
PHASE PORTRAITS AND FLOW FIELDS
Create Figure 1a, 1b, 1c for manuscript
"""
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pickle
import sys
sys.path.append('src')
from grn.dynamics_fixed import GRNODE_Fixed

print("="*60)
print("PHASE PORTRAITS AND FLOW FIELDS")
print("="*60)

# Load data
print("\nLoading data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    identity_genes = [g.strip() for g in f.readlines() if g.strip()]

expression_matrix = adata[:, identity_genes].X.toarray()

# Load fixed points
print("Loading fixed points...")
try:
    with open('results/grn/fixed_points_advanced.pkl', 'rb') as f:
        fixed_points = pickle.load(f)
    print(f"Loaded {len(fixed_points)} fixed points")
except:
    print("No advanced fixed points found, using centroids")
    with open('results/grn/expression_centroids.pkl', 'rb') as f:
        fixed_points = pickle.load(f)

# Initialize GRN
print("\nInitializing GRN...")
grn = GRNODE_Fixed()

# Create Figure 1a: Phase Portrait with Attractors
print("\n" + "="*60)
print("CREATING FIGURE 1a: Phase Portrait")
print("="*60)

# Reduce to 2D using PCA
print("Performing PCA...")
pca = PCA(n_components=2, random_state=42)
expression_2d = pca.fit_transform(expression_matrix)

# Get fixed points in PCA space
fp_list = []
fp_types = []
for ntype, data in fixed_points.items():
    if 'fixed_point' in data:
        fp = data['fixed_point']
    elif isinstance(data, np.ndarray):  # Centroids file
        fp = data
    else:
        continue
    
    fp_2d = pca.transform(fp.reshape(1, -1))
    fp_list.append(fp_2d[0])
    fp_types.append(ntype)

fp_array = np.array(fp_list)

# Color neurons by broad category
neuron_categories = []
for cell_type in adata.obs['cell_type']:
    if 'motor' in str(cell_type).lower():
        neuron_categories.append('Motor')
    elif 'sensory' in str(cell_type).lower():
        neuron_categories.append('Sensory')
    elif 'interneuron' in str(cell_type).lower():
        neuron_categories.append('Interneuron')
    else:
        neuron_categories.append('Other')

unique_cats = list(set(neuron_categories))
color_map = {'Motor': 'red', 'Sensory': 'blue', 'Interneuron': 'green', 'Other': 'gray'}

print("Creating phase portrait plot...")
plt.figure(figsize=(12, 10))

# Plot all neurons (transparent)
for category in unique_cats:
    mask = [c == category for c in neuron_categories]
    plt.scatter(expression_2d[mask, 0], expression_2d[mask, 1],
                c=color_map[category], alpha=0.1, s=10,
                label=category, edgecolors='none')

# Plot fixed points (attractors)
plt.scatter(fp_array[:, 0], fp_array[:, 1],
            c='black', marker='*', s=300,
            edgecolor='white', linewidth=1,
            label='Attractors', zorder=10)

# Add labels for major attractors
for i, (fp_2d, ntype) in enumerate(zip(fp_array, fp_types)):
    if i % 3 == 0:  # Label every 3rd to avoid clutter
        plt.annotate(ntype.split('_')[0] if '_' in ntype else ntype[:10],
                    (fp_2d[0], fp_2d[1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
plt.title('Gene Expression Phase Space with Neuronal Attractors', fontsize=14)
plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1a_phase_portrait_final.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1a_phase_portrait_final.png")
plt.show()

# Create Figure 1b: Flow Field
print("\n" + "="*60)
print("CREATING FIGURE 1b: Flow Field")
print("="*60)

print("Creating flow field...")
# Define grid for flow field
x_min, x_max = expression_2d[:, 0].min(), expression_2d[:, 0].max()
y_min, y_max = expression_2d[:, 1].min(), expression_2d[:, 1].max()

# Add margins
margin = 0.1
x_min -= margin * (x_max - x_min)
x_max += margin * (x_max - x_min)
y_min -= margin * (y_max - y_min)
y_max += margin * (y_max - y_min)

# Create grid
grid_size = 15
xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                     np.linspace(y_min, y_max, grid_size))

# Function to get dynamics in PCA space
def get_pca_dynamics(point_2d, pca_model, grn_system):
    """Convert point in PCA space to full space, compute dynamics, project back"""
    # Inverse PCA
    point_full = pca_model.inverse_transform(point_2d.reshape(1, -1))[0]
    # Compute dynamics
    dynamics_full = grn_system.dynamics(0, point_full)
    # Project back to PCA
    dynamics_2d = pca_model.transform(dynamics_full.reshape(1, -1))[0]
    return dynamics_2d

# Compute flow vectors
U = np.zeros_like(xx)
V = np.zeros_like(yy)

print("Computing flow vectors...")
for i in range(grid_size):
    for j in range(grid_size):
        point = np.array([xx[i, j], yy[i, j]])
        dynamics = get_pca_dynamics(point, pca, grn)
        U[i, j] = dynamics[0]
        V[i, j] = dynamics[1]

# Plot flow field
plt.figure(figsize=(12, 10))

# Plot flow vectors
plt.quiver(xx, yy, U, V, 
           color='gray', alpha=0.6, 
           scale=30, width=0.003,
           headwidth=3, headlength=4)

# Plot fixed points
plt.scatter(fp_array[:, 0], fp_array[:, 1],
            c='red', marker='*', s=400,
            edgecolor='white', linewidth=2,
            zorder=10, label='Attractors')

# Plot example trajectories
print("Plotting example trajectories...")
n_trajectories = 5
for traj in range(n_trajectories):
    # Start from random point
    start_2d = np.array([np.random.uniform(x_min, x_max),
                         np.random.uniform(y_min, y_max)])
    
    # Simulate trajectory
    trajectory = [start_2d]
    for step in range(20):
        dynamics = get_pca_dynamics(trajectory[-1], pca, grn)
        next_point = trajectory[-1] + dynamics * 0.1  # Small step
        trajectory.append(next_point)
    
    trajectory = np.array(trajectory)
    plt.plot(trajectory[:, 0], trajectory[:, 1], 
             'orange', alpha=0.7, linewidth=1.5)
    plt.scatter(trajectory[0, 0], trajectory[0, 1], 
                c='green', s=50, zorder=5, alpha=0.7)
    plt.scatter(trajectory[-1, 0], trajectory[-1, 1],
                c='blue', s=50, zorder=5, alpha=0.7)

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Flow Field Showing Dynamics Toward Attractors', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)
plt.legend(['Trajectories', 'Start points', 'End points', 'Attractors'], 
           loc='upper right')

plt.tight_layout()
plt.savefig('figures/phase3/Figure1b_flow_field_final.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1b_flow_field_final.png")
plt.show()

# Create Figure 1c: Basin Boundaries
print("\n" + "="*60)
print("CREATING FIGURE 1c: Basin Boundaries")
print("="*60)

print("Approximating basin boundaries...")
# Create finer grid
fine_grid = 50
xx_fine, yy_fine = np.meshgrid(np.linspace(x_min, x_max, fine_grid),
                               np.linspace(y_min, y_max, fine_grid))

# For each grid point, simulate to see which attractor it goes to
print("Simulating grid points (this may take a minute)...")
basin_grid = np.zeros((fine_grid, fine_grid), dtype=int)

for i in range(fine_grid):
    if i % 10 == 0:
        print(f"  Row {i}/{fine_grid}")
    for j in range(fine_grid):
        start_point = np.array([xx_fine[i, j], yy_fine[i, j]])
        
        # Simulate forward
        current = start_point.copy()
        for step in range(30):  # Short simulation
            dynamics = get_pca_dynamics(current, pca, grn)
            current = current + dynamics * 0.05
        
        # Find closest attractor
        distances = [np.linalg.norm(current - fp) for fp in fp_array]
        closest_idx = np.argmin(distances)
        basin_grid[i, j] = closest_idx

# Create colored basin map
plt.figure(figsize=(12, 10))

# Create colormap for basins
n_basins = len(fp_array)
cmap = plt.cm.tab20(np.linspace(0, 1, n_basins))

# Plot basins
for basin_id in range(n_basins):
    mask = basin_grid == basin_id
    if mask.sum() > 0:  # If basin has points
        plt.contourf(xx_fine, yy_fine, mask.astype(float), 
                     levels=[0.5, 1.5], 
                     colors=[cmap[basin_id]], alpha=0.3)

# Plot attractors
for i, (fp, ntype) in enumerate(zip(fp_array, fp_types)):
    plt.scatter(fp[0], fp[1], 
                c=[cmap[i]], marker='*', s=400,
                edgecolor='black', linewidth=2,
                zorder=10)
    
    # Label attractors
    plt.annotate(ntype.split('_')[0] if '_' in ntype else ntype[:8],
                (fp[0], fp[1]),
                xytext=(8, 8), textcoords='offset points',
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9))

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Basins of Attraction for Neuronal Identities', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1c_basin_boundaries_final.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1c_basin_boundaries_final.png")
plt.show()

# Save basin data for later use
basin_data = {
    'grid': basin_grid,
    'xx': xx_fine,
    'yy': yy_fine,
    'attractors': fp_array,
    'attractor_names': fp_types
}
np.save('results/grn/basin_data.npy', basin_data)

print("\n" + "="*60)
print("PHASE PORTRAITS COMPLETE")
print("="*60)
print(f"\n✅ FIGURES CREATED:")
print(f"1. Figure 1a: figures/phase3/Figure1a_phase_portrait_final.png")
print(f"2. Figure 1b: figures/phase3/Figure1b_flow_field_final.png")
print(f"3. Figure 1c: figures/phase3/Figure1c_basin_boundaries_final.png")
print(f"\n📊 Basin analysis saved: results/grn/basin_data.npy")
