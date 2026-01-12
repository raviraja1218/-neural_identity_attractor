"""
Gene Regulatory Network ODE System Implementation
"""
import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
import yaml

class GRNODE:
    """ODE system for C. elegans gene regulatory network"""
    
    def __init__(self, config_path='config/grn_config.yaml'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load adjacency matrix
        self.adjacency = pd.read_csv(
            'results/grn/adjacency_matrix_combined.csv', 
            index_col=0
        )
        
        self.n_genes = len(self.adjacency)
        self.gene_names = self.adjacency.index.tolist()
        
        # Initialize parameters
        self._initialize_parameters()
        
    def _initialize_parameters(self):
        """Initialize ODE parameters with biologically plausible values"""
        cfg = self.config['grn']
        
        # Hill coefficients (cooperativity)
        self.hill_coeffs = np.random.uniform(
            cfg['hill_coefficients']['min'],
            cfg['hill_coefficients']['max'],
            self.n_genes
        )
        
        # Degradation rates (per hour)
        self.degradation_rates = np.random.uniform(
            cfg['degradation_rates']['min'],
            cfg['degradation_rates']['max'],
            self.n_genes
        )
        
        # Production rates (max expression level)
        self.production_rates = np.random.uniform(
            cfg['production_rates']['min'],
            cfg['production_rates']['max'],
            self.n_genes
        )
        
        # Half-max concentrations (activation thresholds)
        self.half_max = np.random.uniform(
            cfg['half_max_concentrations']['min'],
            cfg['half_max_concentrations']['max'],
            self.n_genes
        )
        
        # Basal expression (leakiness)
        self.basal_rates = 0.1 * self.production_rates
        
    def hill_function(self, x, n, K):
        """Hill activation function"""
        return (x**n) / (K**n + x**n)
    
    def regulatory_input(self, x, gene_idx):
        """Calculate total regulatory input for a gene"""
        regulators = self.adjacency.iloc[:, gene_idx]  # All genes regulating this gene
        
        total_input = self.basal_rates[gene_idx]
        
        for regulator_idx, weight in enumerate(regulators):
            if weight != 0:
                # Activation or repression
                if weight > 0:  # Activation
                    input_strength = self.hill_function(
                        x[regulator_idx], 
                        self.hill_coeffs[regulator_idx],
                        self.half_max[regulator_idx]
                    )
                    total_input += weight * input_strength
                else:  # Repression (weight < 0)
                    repression_strength = 1 - self.hill_function(
                        x[regulator_idx],
                        self.hill_coeffs[regulator_idx],
                        self.half_max[regulator_idx]
                    )
                    total_input += abs(weight) * repression_strength
        
        return total_input
    
    def dynamics(self, t, x):
        """ODE system: dx/dt for all genes"""
        dxdt = np.zeros_like(x)
        
        for i in range(self.n_genes):
            # Production term: regulated by other genes
            production = self.production_rates[i] * self.regulatory_input(x, i)
            
            # Degradation term: proportional to current level
            degradation = self.degradation_rates[i] * x[i]
            
            # Net change
            dxdt[i] = production - degradation
        
        return dxdt
    
    def simulate(self, initial_conditions, t_span=(0, 100), t_eval=None):
        """Simulate GRN dynamics"""
        if t_eval is None:
            t_eval = np.linspace(t_span[0], t_span[1], 1000)
        
        solution = solve_ivp(
            fun=self.dynamics,
            t_span=t_span,
            y0=initial_conditions,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-8
        )
        
        return solution
    
    def jacobian(self, x):
        """Calculate Jacobian matrix at state x"""
        J = np.zeros((self.n_genes, self.n_genes))
        epsilon = self.config['stability']['jacobian_step']
        
        # Numerical Jacobian using finite differences
        for i in range(self.n_genes):
            x_plus = x.copy()
            x_minus = x.copy()
            
            x_plus[i] += epsilon
            x_minus[i] -= epsilon
            
            f_plus = self.dynamics(0, x_plus)
            f_minus = self.dynamics(0, x_minus)
            
            J[:, i] = (f_plus - f_minus) / (2 * epsilon)
        
        return J
    
    def save_parameters(self, filename='results/grn/ode_parameters.pkl'):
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
