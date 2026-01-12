"""
Fixed GRN ODE System with numerical safeguards
"""
import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
import yaml

class GRNODE_Fixed:
    """Fixed ODE system with numerical safeguards"""
    
    def __init__(self, config_path='config/grn_config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load adjacency matrix
        self.adjacency = pd.read_csv(
            'results/grn/adjacency_matrix_combined.csv', 
            index_col=0
        )
        
        # Ensure matrix is square
        if self.adjacency.shape[0] != self.adjacency.shape[1]:
            print(f"⚠️ Warning: Matrix not square ({self.adjacency.shape})")
            # Make it square by taking common genes
            common_genes = list(set(self.adjacency.index) & set(self.adjacency.columns))
            self.adjacency = self.adjacency.loc[common_genes, common_genes]
        
        self.n_genes = len(self.adjacency)
        self.gene_names = self.adjacency.index.tolist()
        
        print(f"GRN initialized with {self.n_genes} genes")
        
        # Initialize parameters with safeguards
        self._initialize_parameters_safe()
        
    def _initialize_parameters_safe(self):
        """Initialize ODE parameters with safe ranges"""
        cfg = self.config['grn']
        
        # Hill coefficients (cooperativity) - ensure > 0
        self.hill_coeffs = np.random.uniform(
            max(1.0, cfg['hill_coefficients']['min']),
            cfg['hill_coefficients']['max'],
            self.n_genes
        )
        
        # Degradation rates (per hour) - ensure > 0
        self.degradation_rates = np.random.uniform(
            max(0.1, cfg['degradation_rates']['min']),
            cfg['degradation_rates']['max'],
            self.n_genes
        )
        
        # Production rates (max expression level) - ensure > 0
        self.production_rates = np.random.uniform(
            max(1.0, cfg['production_rates']['min']),
            min(50.0, cfg['production_rates']['max']),  # Cap at 50 for stability
            self.n_genes
        )
        
        # Half-max concentrations (activation thresholds) - ensure > 0
        self.half_max = np.random.uniform(
            max(0.5, cfg['half_max_concentrations']['min']),
            cfg['half_max_concentrations']['max'],
            self.n_genes
        )
        
        # Basal expression (leakiness) - small positive
        self.basal_rates = 0.05 * self.production_rates
        
        print(f"Parameters initialized: hill_coeffs={self.hill_coeffs.mean():.2f}, "
              f"degradation={self.degradation_rates.mean():.2f}, "
              f"production={self.production_rates.mean():.2f}")
    
    def safe_hill_function(self, x, n, K):
        """Hill activation function with numerical safeguards"""
        # Ensure positive inputs
        x_safe = max(x, 1e-10)
        K_safe = max(K, 1e-10)
        
        # Avoid overflow in exponentiation
        if x_safe > 100 or K_safe > 100:
            # For large values, approximate
            return 1.0 if x_safe > K_safe else 0.0
        
        x_n = x_safe ** n
        K_n = K_safe ** n
        
        # Avoid division by zero
        if K_n + x_n == 0:
            return 0.5
        
        return x_n / (K_n + x_n)
    
    def regulatory_input(self, x, gene_idx):
        """Calculate total regulatory input for a gene with safeguards"""
        # x should be non-negative
        x_safe = np.maximum(x, 0)
        
        regulators = self.adjacency.iloc[:, gene_idx]  # All genes regulating this gene
        
        total_input = self.basal_rates[gene_idx]
        
        for regulator_idx, weight in enumerate(regulators):
            if abs(weight) > 1e-10:  # Non-zero weight
                # Activation or repression
                if weight > 0:  # Activation
                    input_strength = self.safe_hill_function(
                        x_safe[regulator_idx], 
                        self.hill_coeffs[regulator_idx],
                        self.half_max[regulator_idx]
                    )
                    total_input += weight * input_strength
                else:  # Repression (weight < 0)
                    repression_strength = 1 - self.safe_hill_function(
                        x_safe[regulator_idx],
                        self.hill_coeffs[regulator_idx],
                        self.half_max[regulator_idx]
                    )
                    total_input += abs(weight) * repression_strength
        
        # Bound total input
        return min(total_input, 10.0)  # Cap at 10
    
    def dynamics(self, t, x):
        """ODE system: dx/dt for all genes with safeguards"""
        # Ensure x is non-negative
        x_safe = np.maximum(x, 0)
        
        dxdt = np.zeros_like(x_safe)
        
        for i in range(self.n_genes):
            # Production term: regulated by other genes
            production = self.production_rates[i] * self.regulatory_input(x_safe, i)
            
            # Degradation term: proportional to current level
            degradation = self.degradation_rates[i] * x_safe[i]
            
            # Net change
            dxdt[i] = production - degradation
            
            # Additional safeguard: bound rate of change
            max_rate = 10.0
            if abs(dxdt[i]) > max_rate:
                dxdt[i] = np.sign(dxdt[i]) * max_rate
        
        return dxdt
    
    def simulate(self, initial_conditions, t_span=(0, 10), t_eval=None):
        """Simulate GRN dynamics with error handling"""
        # Ensure initial conditions are non-negative
        x0 = np.maximum(initial_conditions, 0)
        
        if t_eval is None:
            t_eval = np.linspace(t_span[0], t_span[1], 100)
        
        try:
            solution = solve_ivp(
                fun=self.dynamics,
                t_span=t_span,
                y0=x0,
                t_eval=t_eval,
                method='RK45',
                rtol=1e-4,  # Relax tolerance for stability
                atol=1e-6,
                max_step=0.1  # Smaller steps for stability
            )
            
            # Ensure solution is non-negative
            solution.y = np.maximum(solution.y, 0)
            
            return solution
            
        except Exception as e:
            print(f"ODE solver error: {e}")
            # Return a simple solution
            return type('obj', (object,), {
                't': t_eval,
                'y': np.ones((len(x0), len(t_eval))) * x0.reshape(-1, 1)
            })
    
    def save_parameters(self, filename='results/grn/ode_parameters_final.pkl'):
        """Save ODE parameters for reproducibility"""
        import pickle
        
        params = {
            'adjacency': self.adjacency,
            'hill_coeffs': self.hill_coeffs,
            'degradation_rates': self.degradation_rates,
            'production_rates': self.production_rates,
            'half_max': self.half_max,
            'basal_rates': self.basal_rates,
            'gene_names': self.gene_names
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(params, f)
        
        print(f"Saved parameters to {filename}")
