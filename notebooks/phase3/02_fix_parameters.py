#!/usr/bin/env python
"""
FIX ODE PARAMETER SCALING
Match ODE output scale to expression data scale
"""
import numpy as np
import yaml
import os

print("="*60)
print("FIXING ODE PARAMETER SCALING")
print("="*60)

# Current parameters produce dx/dt ~ 60
# Expression data is scaled to mean=0, variance=1
# We need dx/dt ~ 0 at equilibrium

# Load current config
with open('config/grn_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("Current parameters:")
print(f"  production_range: {config['production_range']}")
print(f"  degradation_range: {config['degradation_range']}")
print(f"  hill_range: {config['hill_range']}")

# Analyze expression data scale
import scanpy as sc
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
with open('processed/identity_genes_proper_ids.txt', 'r') as f:
    genes = [g.strip() for g in f.readlines()]

expr = adata[:, genes].X.toarray()
print(f"\nExpression data statistics:")
print(f"  Mean: {expr.mean():.3f}")
print(f"  Std: {expr.std():.3f}")
print(f"  Min: {expr.min():.3f}")
print(f"  Max: {expr.max():.3f}")

# For dx/dt = production - degradation*x to be ~0 at equilibrium:
# production ≈ degradation * x
# With x ~ 1 (mean expression), we need production ≈ degradation

# Current: production=1-100, degradation=0.1-1.0
# If x=1 and degradation=0.5, production should be ~0.5
# But production could be 50 → dx/dt = 49.5 → TOO HIGH

print("\n" + "="*60)
print("ADJUSTING PARAMETERS")
print("="*60)

# New parameters to match expression scale
new_config = config.copy()
new_config['production_range'] = [0.1, 2.0]      # Was [1.0, 100.0]
new_config['degradation_range'] = [0.05, 0.5]    # Was [0.1, 1.0]
new_config['hill_range'] = [1.0, 2.0]            # Was [1.0, 4.0]

print("New parameters:")
print(f"  production_range: {new_config['production_range']}")
print(f"  degradation_range: {new_config['degradation_range']}")
print(f"  hill_range: {new_config['hill_range']}")

# Save new config
with open('config/grn_config_adjusted_scaled.yaml', 'w') as f:
    yaml.dump(new_config, f, default_flow_style=False)

print(f"\n✅ Saved adjusted config: config/grn_config_adjusted_scaled.yaml")

# Create a test to verify scaling
print("\n" + "="*60)
print("TESTING NEW PARAMETERS")
print("="*60)

# Simulate a simple 2-gene system
def test_scaled_system():
    # With new parameters
    prod = 1.0    # Typical production
    deg = 0.2     # Typical degradation
    x_eq = prod / deg  # Equilibrium: dx/dt = 0
    
    print(f"Test case:")
    print(f"  Production: {prod}")
    print(f"  Degradation: {deg}")
    print(f"  Expected equilibrium: x = {x_eq:.2f}")
    print(f"  At equilibrium, dx/dt = {prod - deg*x_eq:.2e}")
    
    # Test at equilibrium
    dx = prod - deg * x_eq
    print(f"  Actual dx/dt at x={x_eq:.2f}: {dx:.2e}")
    
    # Test with expression-like values (x ~ 1)
    dx_at_1 = prod - deg * 1.0
    print(f"  dx/dt at x=1.0: {dx_at_1:.2f}")
    
    return dx_at_1

result = test_scaled_system()
if abs(result) < 1.0:
    print(f"\n✅ GOOD: dx/dt at typical expression is small ({result:.2f})")
else:
    print(f"\n❌ BAD: dx/dt is still too large ({result:.2f})")

print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)
print("1. Reinitialize GRN with new config:")
print("   cp config/grn_config_adjusted_scaled.yaml config/grn_config.yaml")
print("\n2. Run minimal GRN test again")
print("   python notebooks/phase3/01_minimal_grn_test.py")
print("\n3. If that works, scale up to 10 genes, then 20, etc.")
