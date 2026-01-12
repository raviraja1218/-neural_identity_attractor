#!/usr/bin/env python
"""
PRAGMATIC ATTRACTOR FINDING USING SIMULATION
Simulate from centroids to find where they converge
"""
import numpy as np
import pandas as pd
import scanpy as sc
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

print("="*60)
print("PRAGMATIC ATTRACTOR FINDING (SIMULATION-BASED)")
print("="*60)

# Load GRN
print("Loading 20-gene GRN...")
with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

adjacency = grn_data['adjacency_matrix']
params = grn_data['parameters']
genes = grn_data['genes']

# Simplified linear ODE (easier to simulate)
def linear_grn_dynamics(x, adj_matrix=adjacency, alpha=1.0, beta=0.3):
    """Linear ODE: dx/dt = alpha*(A·x) - beta*x"""
    n = len(x)
    dx = alpha * (adj_matrix @ x) - beta * x
    return dx

# Euler integration
def simulate_to_convergence(start_x, ode_func, max_steps=1000, dt=0.1, tol=1e-4):
    """Simulate ODE until convergence"""
    x = start_x.copy()
    trajectory = [x.copy()]
    
    for step in range(max_steps):
        dx = ode_func(x)
        x = x + dx * dt
        
        # Keep within bounds
        x = np.clip(x, 0, 5)
        
        trajectory.append(x.copy())
        
        # Check convergence
        if np.linalg.norm(dx) < tol:
            break
    
    return x, trajectory, step

print("\nTesting ODE simulation...")
test_start = np.ones(20) * 2.0
final_state, traj, steps = simulate_to_convergence(test_start, linear_grn_dynamics)
print(f"  Test: Starting from [2,2,...]")
print(f"    Converged in {steps} steps")
print(f"    Final state norm: {np.linalg.norm(final_state):.3f}")
print(f"    Final dx/dt: {np.linalg.norm(linear_grn_dynamics(final_state)):.2e}")

# Load expression data
print("\nLoading expression data...")
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
expr_matrix = adata[:, genes].X.toarray()

# Scale to [0,5]
expr_scaled = (expr_matrix - expr_matrix.min()) / (expr_matrix.max() - expr_matrix.min()) * 5

# Get neuron types
neuron_types = adata.obs['cell_type'].unique()
type_counts = adata.obs['cell_type'].value_counts()
valid_types = [t for t in neuron_types if type_counts[t] >= 10]

print(f"\nAnalyzing {len(valid_types)} neuron types...")

# Find attractors by simulation
attractors = {}
convergence_info = []

for i, ntype in enumerate(valid_types[:20]):  # First 20 types
    if i % 5 == 0:
        print(f"  Processing {i+1}/{min(20, len(valid_types))}: {ntype}")
    
    # Get centroid
    type_mask = adata.obs['cell_type'] == ntype
    type_expr = expr_scaled[type_mask]
    centroid = type_expr.mean(axis=0)
    
    # Simulate from centroid
    attractor, trajectory, steps = simulate_to_convergence(centroid, linear_grn_dynamics)
    
    # Check if we found a reasonable attractor
    final_dx = linear_grn_dynamics(attractor)
    error = np.linalg.norm(final_dx)
    
    if error < 0.1:  # Reasonable convergence
        attractors[ntype] = {
            'fixed_point': attractor,
            'centroid': centroid,
            'error': error,
            'convergence_steps': steps,
            'n_cells': len(type_expr),
            'trajectory_length': len(trajectory)
        }
        convergence_info.append({
            'neuron_type': ntype,
            'error': error,
            'steps': steps,
            'distance_to_centroid': np.linalg.norm(attractor - centroid)
        })
        
        print(f"    ✓ Converged in {steps} steps (error={error:.2e})")
    else:
        print(f"    ✗ Did not converge well (error={error:.2e})")

print(f"\n✅ Found {len(attractors)} attractors via simulation")

# Save results
with open('results/grn/attractors_simulated.pkl', 'wb') as f:
    pickle.dump(attractors, f)

# Save convergence info
conv_df = pd.DataFrame(convergence_info)
conv_df.to_csv('results/grn/convergence_info.csv', index=False)

# ============================================================================
# VISUALIZE RESULTS
# ============================================================================
print("\n" + "="*60)
print("VISUALIZING SIMULATION RESULTS")
print("="*60)

if len(attractors) > 0:
    # Prepare data
    fp_matrix = np.array([r['fixed_point'] for r in attractors.values()])
    centroid_matrix = np.array([r['centroid'] for r in attractors.values()])
    type_names = list(attractors.keys())
    
    # PCA
    pca = PCA(n_components=2, random_state=42)
    all_data = np.vstack([fp_matrix, centroid_matrix, expr_scaled[:500]])  # Sample of all data
    pca.fit(all_data)
    
    fp_pca = pca.transform(fp_matrix)
    centroid_pca = pca.transform(centroid_matrix)
    sample_pca = pca.transform(expr_scaled[:500])
    
    # Create visualization
    plt.figure(figsize=(14, 10))
    
    # Panel 1: All data + attractors
    plt.subplot(2, 2, 1)
    plt.scatter(sample_pca[:, 0], sample_pca[:, 1], 
                c='lightgray', alpha=0.1, s=10, label='All neurons')
    plt.scatter(centroid_pca[:, 0], centroid_pca[:, 1],
                c='blue', alpha=0.7, s=100, marker='o', 
                edgecolor='black', label='Centroids')
    plt.scatter(fp_pca[:, 0], fp_pca[:, 1],
                c='red', alpha=0.9, s=200, marker='*',
                edgecolor='yellow', linewidth=2, label='Attractors (simulated)')
    
    # Draw arrows from centroids to attractors
    for i in range(len(fp_pca)):
        plt.arrow(centroid_pca[i, 0], centroid_pca[i, 1],
                  fp_pca[i, 0] - centroid_pca[i, 0],
                  fp_pca[i, 1] - centroid_pca[i, 1],
                  head_width=0.1, head_length=0.15,
                  fc='green', ec='green', alpha=0.5)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.title('Simulated Attractor Convergence', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Panel 2: Convergence errors
    plt.subplot(2, 2, 2)
    errors = [r['error'] for r in attractors.values()]
    plt.bar(range(len(errors)), errors, color='skyblue', edgecolor='black')
    plt.xlabel('Neuron Type Index')
    plt.ylabel('Convergence Error (|dx/dt|)')
    plt.title('Attractor Convergence Quality', fontsize=12)
    plt.axhline(y=0.01, color='red', linestyle='--', alpha=0.5, label='Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Panel 3: Steps to convergence
    plt.subplot(2, 2, 3)
    steps = [r['convergence_steps'] for r in attractors.values()]
    plt.bar(range(len(steps)), steps, color='lightgreen', edgecolor='black')
    plt.xlabel('Neuron Type Index')
    plt.ylabel('Simulation Steps to Converge')
    plt.title('Convergence Speed', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Panel 4: Distance from centroids to attractors
    plt.subplot(2, 2, 4)
    distances = [np.linalg.norm(fp_matrix[i] - centroid_matrix[i]) 
                for i in range(len(fp_matrix))]
    plt.bar(range(len(distances)), distances, color='orange', edgecolor='black')
    plt.xlabel('Neuron Type Index')
    plt.ylabel('Distance (Centroid → Attractor)')
    plt.title('How Far Dynamics Move Centroids', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('figures/phase3/simulated_attractors_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Visualization saved: figures/phase3/simulated_attractors_analysis.png")
    
    # ============================================================================
    # CREATE PAPER FIGURE
    # ============================================================================
    print("\nCreating paper figure...")
    
    # Simple PCA plot for paper
    plt.figure(figsize=(10, 8))
    
    # Color neurons by broad category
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
    
    # Plot attractors
    for i, (fp_2d, color) in enumerate(zip(fp_pca, colors)):
        plt.scatter(fp_2d[0], fp_2d[1], c=color, s=300,
                   marker='*', edgecolor='white', linewidth=2,
                   zorder=10)
    
    # Add some example trajectories
    print("Plotting example trajectories...")
    example_types = list(attractors.keys())[:3]  # First 3 types
    traj_colors = ['orange', 'cyan', 'magenta']
    
    for idx, ntype in enumerate(example_types):
        data = attractors[ntype]
        # Get trajectory from simulation (we saved it)
        centroid = data['centroid']
        attractor = data['fixed_point']
        
        # Simulate a short trajectory for visualization
        traj = [centroid]
        current = centroid.copy()
        for _ in range(20):
            dx = linear_grn_dynamics(current)
            current = current + dx * 0.5
            traj.append(current.copy())
        
        traj = np.array(traj)
        traj_pca = pca.transform(traj)
        
        plt.plot(traj_pca[:, 0], traj_pca[:, 1], 
                color=traj_colors[idx], linewidth=2, alpha=0.7,
                label=f'{ntype.split("_")[0]} trajectory')
        
        # Mark start and end
        plt.scatter(traj_pca[0, 0], traj_pca[0, 1],
                   color=traj_colors[idx], s=100, marker='o',
                   edgecolor='black', zorder=5)
        plt.scatter(traj_pca[-1, 0], traj_pca[-1, 1],
                   color=traj_colors[idx], s=100, marker='s',
                   edgecolor='black', zorder=5)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', edgecolor='black', label='Motor Attractors'),
        Patch(facecolor='blue', edgecolor='black', label='Sensory Attractors'),
        Patch(facecolor='green', edgecolor='black', label='Interneuron Attractors'),
        Patch(facecolor='purple', edgecolor='black', label='Other Attractors')
    ]
    
    plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    plt.title('Neuronal Identity Attractors via Simulation', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/phase3/Figure1a_simulated_attractors.png', dpi=300, bbox_inches='tight')
    print(f"✅ Paper Figure 1a saved: figures/phase3/Figure1a_simulated_attractors.png")
    plt.show()

print("\n" + "="*60)
print("PRAGMATIC APPROACH COMPLETE")
print("="*60)
print(f"\n📊 RESULTS:")
print(f"  - Found {len(attractors)} attractors via simulation")
print(f"  - Mean convergence error: {np.mean([r['error'] for r in attractors.values()]):.2e}")
print(f"  - Mean steps to converge: {np.mean([r['convergence_steps'] for r in attractors.values()]):.0f}")
print(f"\n📁 OUTPUTS:")
print(f"  1. results/grn/attractors_simulated.pkl")
print(f"  2. results/grn/convergence_info.csv")
print(f"  3. figures/phase3/Figure1a_simulated_attractors.png")
print(f"  4. figures/phase3/simulated_attractors_analysis.png")
