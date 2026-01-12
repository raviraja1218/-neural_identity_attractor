#!/usr/bin/env python
"""
PHASE PORTRAITS WITH REAL ODE DYNAMICS
Create Figure 1b and 1c for manuscript
"""
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import sys

print("="*60)
print("PHASE PORTRAITS WITH REAL DYNAMICS")
print("="*60)

# Load attractors
print("Loading attractors...")
try:
    with open('results/grn/neuron_type_attractors_20gene.pkl', 'rb') as f:
        attractors = pickle.load(f)
    print(f"Loaded {len(attractors)} attractors")
except:
    print("ERROR: No attractors found. Run step 5 first.")
    sys.exit(1)

# Load GRN
with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

adjacency = grn_data['adjacency_matrix']
params = grn_data['parameters']

# Define ODE function (same as before)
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

# Prepare data
fp_matrix = np.array([r['fixed_point'] for r in attractors.values()])
type_names = list(attractors.keys())

# PCA for visualization
pca = PCA(n_components=2, random_state=42)
fp_pca = pca.fit_transform(fp_matrix)

# ============================================================================
# FIGURE 1b: FLOW FIELD
# ============================================================================
print("\n" + "="*60)
print("CREATING FIGURE 1b: Flow Field")
print("="*60)

# Define grid around attractors
x_min, x_max = fp_pca[:, 0].min(), fp_pca[:, 0].max()
y_min, y_max = fp_pca[:, 1].min(), fp_pca[:, 1].max()

# Add margins
margin = 0.3
x_min -= margin * (x_max - x_min)
x_max += margin * (x_max - x_min)
y_min -= margin * (y_max - y_min)
y_max += margin * (y_max - y_min)

# Create grid
grid_size = 15
xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                     np.linspace(y_min, y_max, grid_size))

# Function to get dynamics in PCA space
def get_pca_dynamics(point_2d):
    """Convert point in PCA space to full space, compute dynamics, project back"""
    # Inverse PCA
    point_full = pca.inverse_transform(point_2d.reshape(1, -1))[0]
    # Compute dynamics
    dynamics_full = grn_dynamics(point_full)
    # Project back to PCA
    dynamics_2d = pca.transform(dynamics_full.reshape(1, -1))[0]
    return dynamics_2d

print("Computing flow vectors...")
U = np.zeros_like(xx)
V = np.zeros_like(yy)

for i in range(grid_size):
    for j in range(grid_size):
        point = np.array([xx[i, j], yy[i, j]])
        dynamics = get_pca_dynamics(point)
        U[i, j] = dynamics[0]
        V[i, j] = dynamics[1]

# Plot flow field
plt.figure(figsize=(12, 10))

# Plot flow vectors
plt.quiver(xx, yy, U, V, 
           color='gray', alpha=0.6, 
           scale=50, width=0.003,
           headwidth=3, headlength=4)

# Plot attractors with colors by type
# Color by category
colors = []
for ntype in type_names:
    if any(motor in ntype.lower() for motor in ['motor', 'DA', 'DB', 'VA', 'VB', 'VC']):
        colors.append('red')
    elif any(sensory in ntype.lower() for sensory in ['sensory', 'ALM', 'PLM', 'AVM', 'PVM']):
        colors.append('blue')
    elif any(inter in ntype.lower() for inter in ['interneuron', 'AVA', 'AVE', 'AVD']):
        colors.append('green')
    else:
        colors.append('purple')

for i, (fp_2d, color) in enumerate(zip(fp_pca, colors)):
    plt.scatter(fp_2d[0], fp_2d[1], c=color, s=400,
               marker='*', edgecolor='white', linewidth=2,
               zorder=10, label=type_names[i].split('_')[0] if i < 5 else None)

# Plot example trajectories
print("Plotting example trajectories...")
n_trajectories = 8
traj_colors = plt.cm.rainbow(np.linspace(0, 1, n_trajectories))

for traj_idx in range(n_trajectories):
    # Start from random point
    start_2d = np.array([np.random.uniform(x_min, x_max),
                         np.random.uniform(y_min, y_max)])
    
    # Simulate trajectory
    trajectory = [start_2d]
    for step in range(25):
        current = trajectory[-1]
        dynamics = get_pca_dynamics(current)
        next_point = current + dynamics * 0.08  # Small step
        trajectory.append(next_point)
    
    trajectory = np.array(trajectory)
    plt.plot(trajectory[:, 0], trajectory[:, 1], 
             color=traj_colors[traj_idx], alpha=0.7, linewidth=2)
    plt.scatter(trajectory[0, 0], trajectory[0, 1], 
                c=traj_colors[traj_idx], s=80, marker='o', zorder=5, alpha=0.7)
    plt.scatter(trajectory[-1, 0], trajectory[-1, 1],
                c=traj_colors[traj_idx], s=80, marker='s', zorder=5, alpha=0.7)

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Gene Regulatory Network Flow Field', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)

# Add simplified legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color='red', marker='*', linestyle='None', markersize=10, label='Motor Attractors'),
    Line2D([0], [0], color='blue', marker='*', linestyle='None', markersize=10, label='Sensory Attractors'),
    Line2D([0], [0], color='green', marker='*', linestyle='None', markersize=10, label='Interneuron Attractors'),
    Line2D([0], [0], color='gray', linewidth=2, label='Example Trajectories'),
    Line2D([0], [0], color='black', marker='o', linestyle='None', markersize=8, label='Start Points'),
    Line2D([0], [0], color='black', marker='s', linestyle='None', markersize=8, label='End Points')
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1b_flow_field_real.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1b_flow_field_real.png")
plt.show()

# ============================================================================
# FIGURE 1c: BASIN BOUNDARIES
# ============================================================================
print("\n" + "="*60)
print("CREATING FIGURE 1c: Basin Boundaries")
print("="*60)

print("Approximating basin boundaries...")
# Create finer grid for basins
fine_grid = 40
xx_fine, yy_fine = np.meshgrid(np.linspace(x_min, x_max, fine_grid),
                               np.linspace(y_min, y_max, fine_grid))

# For each grid point, simulate to see which attractor it converges to
print("Simulating grid points to determine basins...")
basin_grid = np.zeros((fine_grid, fine_grid), dtype=int)
basin_grid.fill(-1)  # Initialize as unknown

# Precompute attractor indices
attractor_indices = list(range(len(fp_pca)))

for i in range(fine_grid):
    if i % 10 == 0:
        print(f"  Row {i}/{fine_grid}")
    for j in range(fine_grid):
        start_point = np.array([xx_fine[i, j], yy_fine[i, j]])
        
        # Simulate forward
        current = start_point.copy()
        converged = False
        
        for step in range(50):
            dynamics = get_pca_dynamics(current)
            current = current + dynamics * 0.05
            
            # Check if close to any attractor
            distances = [np.linalg.norm(current - fp) for fp in fp_pca]
            min_dist = min(distances)
            
            if min_dist < 0.1:  # Convergence threshold
                basin_grid[i, j] = distances.index(min_dist)
                converged = True
                break
        
        if not converged:
            # Use final position to determine basin
            distances = [np.linalg.norm(current - fp) for fp in fp_pca]
            basin_grid[i, j] = np.argmin(distances)

# Create basin map
plt.figure(figsize=(12, 10))

# Create colormap for basins
n_basins = len(fp_pca)
cmap = plt.cm.tab20c(np.linspace(0, 1, n_basins))

# Plot basins
for basin_id in range(n_basins):
    mask = basin_grid == basin_id
    if mask.sum() > 0:
        plt.contourf(xx_fine, yy_fine, mask.astype(float), 
                     levels=[0.5, 1.5], 
                     colors=[cmap[basin_id]], alpha=0.25)

# Plot attractors
for i, (fp, ntype) in enumerate(zip(fp_pca, type_names)):
    plt.scatter(fp[0], fp[1], 
                c=[cmap[i]], marker='*', s=500,
                edgecolor='black', linewidth=2,
                zorder=10)
    
    # Label major attractors
    if i < 8:  # Label top 8 to avoid clutter
        plt.annotate(ntype.split('_')[0] if '_' in ntype else ntype[:6],
                    (fp[0], fp[1]),
                    xytext=(8, 8), textcoords='offset points',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9))

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Basins of Attraction for Neuronal Identities', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)

# Add colorbar legend for basin sizes
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=cmap[i], alpha=0.5, edgecolor='black',
          label=f'{type_names[i].split("_")[0] if "_" in type_names[i] else type_names[i][:8]} Basin')
    for i in range(min(6, n_basins))  # Show first 6
]
plt.legend(handles=legend_elements, loc='lower left', fontsize=9)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1c_basin_boundaries_real.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1c_basin_boundaries_real.png")
plt.show()

# Save basin data
basin_data = {
    'grid': basin_grid,
    'xx': xx_fine,
    'yy': yy_fine,
    'attractors': fp_pca,
    'attractor_names': type_names,
    'n_attractors': len(fp_pca)
}
np.save('results/grn/basin_data_20gene.npy', basin_data)

print("\n" + "="*60)
print("PHASE PORTRAITS COMPLETE")
print("="*60)
print(f"\n✅ FIGURES CREATED:")
print(f"1. Figure 1b: figures/phase3/Figure1b_flow_field_real.png")
print(f"2. Figure 1c: figures/phase3/Figure1c_basin_boundaries_real.png")
print(f"\n📊 Basin data saved: results/grn/basin_data_20gene.npy")
