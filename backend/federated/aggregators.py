"""
📊 Federated Aggregation Algorithms
Implements various strategies for combining client updates
"""

import torch
import torch.nn as nn
from typing import Dict, List
import numpy as np

class FedAvgAggregator:
    """
    Federated Averaging (FedAvg) - Original FL algorithm
    McMahan et al., 2017
    
    W_global = (W_1 + W_2 + ... + W_n) / n
    """
    
    @staticmethod
    def aggregate(client_updates: List[Dict]) -> Dict:
        """
        Simple averaging of client model weights
        
        Args:
            client_updates: List of dicts with 'weights' and 'num_samples'
        
        Returns:
            Aggregated model weights
        """
        if not client_updates:
            raise ValueError("No client updates provided")
        
        # Get keys from first client
        keys = client_updates[0]['weights'].keys()
        
        # Initialize aggregated weights
        aggregated_weights = {}
        for key in keys:
            aggregated_weights[key] = torch.zeros_like(
                client_updates[0]['weights'][key]
            )
        
        # Sum all client weights
        for update in client_updates:
            for key in keys:
                aggregated_weights[key] += update['weights'][key]
        
        # Average
        num_clients = len(client_updates)
        for key in keys:
            aggregated_weights[key] /= num_clients
        
        return aggregated_weights


class WeightedFedAvgAggregator:
    """
    Weighted Federated Averaging
    Weights each client by number of training samples
    
    W_global = Σ(n_i * W_i) / Σ(n_i)
    """
    
    @staticmethod
    def aggregate(client_updates: List[Dict]) -> Dict:
        """
        Sample-weighted averaging
        
        Args:
            client_updates: List of dicts with 'weights' and 'num_samples'
        
        Returns:
            Aggregated model weights
        """
        if not client_updates:
            raise ValueError("No client updates provided")
        
        # Calculate total samples
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Get keys from first client
        keys = client_updates[0]['weights'].keys()
        
        # Initialize aggregated weights
        aggregated_weights = {}
        for key in keys:
            aggregated_weights[key] = torch.zeros_like(
                client_updates[0]['weights'][key]
            )
        
        # Weighted sum
        for update in client_updates:
            weight = update['num_samples'] / total_samples
            for key in keys:
                aggregated_weights[key] += weight * update['weights'][key]
        
        return aggregated_weights


class FedProxAggregator:
    """
    Federated Proximal (FedProx)
    Li et al., 2020
    
    Adds proximal term to keep local models close to global model
    Handles heterogeneous data better than FedAvg
    """
    
    def __init__(self, mu: float = 0.01):
        """
        Initialize FedProx aggregator
        
        Args:
            mu: Proximal term coefficient (higher = more regularization)
        """
        self.mu = mu
    
    def aggregate(self, client_updates: List[Dict], global_weights: Dict) -> Dict:
        """
        FedProx aggregation with proximal term
        
        Args:
            client_updates: List of client model weights
            global_weights: Current global model weights
        
        Returns:
            Aggregated model weights
        """
        # Use weighted averaging
        aggregated = WeightedFedAvgAggregator.aggregate(client_updates)
        
        # Apply proximal term
        keys = aggregated.keys()
        for key in keys:
            # Proximal regularization toward global model
            aggregated[key] = (1 - self.mu) * aggregated[key] + self.mu * global_weights[key]
        
        return aggregated


class FedAdamAggregator:
    """
    Federated Adam (FedAdam)
    Reddi et al., 2020
    
    Applies adaptive learning rates to server-side aggregation
    """
    
    def __init__(
        self,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        tau: float = 0.01
    ):
        """
        Initialize FedAdam aggregator
        
        Args:
            beta_1: Momentum coefficient
            beta_2: Second moment coefficient  
            epsilon: Numerical stability constant
            tau: Server learning rate
        """
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.tau = tau
        
        # Momentum buffers
        self.m = None  # First moment
        self.v = None  # Second moment
        self.t = 0     # Time step
    
    def aggregate(self, client_updates: List[Dict], global_weights: Dict) -> Dict:
        """
        FedAdam aggregation with adaptive learning rates
        
        Args:
            client_updates: List of client model weights
            global_weights: Current global model weights
        
        Returns:
            Aggregated model weights
        """
        # Get pseudo-gradient (difference from global model)
        avg_update = WeightedFedAvgAggregator.aggregate(client_updates)
        
        keys = avg_update.keys()
        
        # Initialize momentum buffers if needed
        if self.m is None:
            self.m = {key: torch.zeros_like(avg_update[key]) for key in keys}
            self.v = {key: torch.zeros_like(avg_update[key]) for key in keys}
        
        self.t += 1
        
        # Compute pseudo-gradient
        delta = {}
        for key in keys:
            delta[key] = avg_update[key] - global_weights[key]
        
        # Update biased first and second moments
        for key in keys:
            self.m[key] = self.beta_1 * self.m[key] + (1 - self.beta_1) * delta[key]
            self.v[key] = self.beta_2 * self.v[key] + (1 - self.beta_2) * (delta[key] ** 2)
        
        # Bias correction
        m_hat = {key: self.m[key] / (1 - self.beta_1 ** self.t) for key in keys}
        v_hat = {key: self.v[key] / (1 - self.beta_2 ** self.t) for key in keys}
        
        # Update global model
        updated_weights = {}
        for key in keys:
            updated_weights[key] = global_weights[key] + self.tau * m_hat[key] / (torch.sqrt(v_hat[key]) + self.epsilon)
        
        return updated_weights


class MedianAggregator:
    """
    Coordinate-wise Median Aggregation
    Robust to Byzantine attacks (malicious clients)
    Yin et al., 2018
    """
    
    @staticmethod
    def aggregate(client_updates: List[Dict]) -> Dict:
        """
        Take coordinate-wise median of client weights
        More robust to outliers/attacks than averaging
        
        Args:
            client_updates: List of client model weights
        
        Returns:
            Aggregated model weights using median
        """
        if not client_updates:
            raise ValueError("No client updates provided")
        
        keys = client_updates[0]['weights'].keys()
        aggregated_weights = {}
        
        for key in keys:
            # Stack all client weights for this parameter
            stacked = torch.stack([
                update['weights'][key] for update in client_updates
            ])
            
            # Take median along client dimension
            aggregated_weights[key] = torch.median(stacked, dim=0)[0]
        
        return aggregated_weights


class TrimmedMeanAggregator:
    """
    Trimmed Mean Aggregation
    Remove top/bottom β fraction of values before averaging
    Robust to Byzantine attacks
    """
    
    def __init__(self, beta: float = 0.1):
        """
        Initialize trimmed mean aggregator
        
        Args:
            beta: Fraction of extreme values to trim (0 < beta < 0.5)
        """
        if not 0 < beta < 0.5:
            raise ValueError("Beta must be between 0 and 0.5")
        self.beta = beta
    
    def aggregate(self, client_updates: List[Dict]) -> Dict:
        """
        Compute trimmed mean of client weights
        
        Args:
            client_updates: List of client model weights
        
        Returns:
            Aggregated model weights using trimmed mean
        """
        if not client_updates:
            raise ValueError("No client updates provided")
        
        num_clients = len(client_updates)
        num_trim = int(num_clients * self.beta)
        
        keys = client_updates[0]['weights'].keys()
        aggregated_weights = {}
        
        for key in keys:
            # Stack all client weights
            stacked = torch.stack([
                update['weights'][key] for update in client_updates
            ])
            
            # Sort and trim
            sorted_weights, _ = torch.sort(stacked, dim=0)
            trimmed = sorted_weights[num_trim : num_clients - num_trim]
            
            # Average remaining values
            aggregated_weights[key] = torch.mean(trimmed, dim=0)
        
        return aggregated_weights


def get_aggregator(strategy: str, **kwargs):
    """
    Factory function to get aggregator by name
    
    Args:
        strategy: Aggregation strategy name
        **kwargs: Additional arguments for aggregator
    
    Returns:
        Aggregator instance
    """
    aggregators = {
        'fedavg': FedAvgAggregator(),
        'weighted': WeightedFedAvgAggregator(),
        'fedprox': FedProxAggregator(**kwargs),
        'fedadam': FedAdamAggregator(**kwargs),
        'median': MedianAggregator(),
        'trimmed_mean': TrimmedMeanAggregator(**kwargs)
    }
    
    if strategy not in aggregators:
        raise ValueError(f"Unknown aggregation strategy: {strategy}")
    
    return aggregators[strategy]


if __name__ == '__main__':
    print("Federated Aggregation Algorithms module loaded successfully!")
    print("\nAvailable strategies:")
    print("  - fedavg: Simple averaging")
    print("  - weighted: Sample-weighted averaging")
    print("  - fedprox: Proximal term regularization")
    print("  - fedadam: Adaptive learning rates")
    print("  - median: Byzantine-robust median")
    print("  - trimmed_mean: Byzantine-robust trimmed mean")
