"""
🔐 Privacy-Preserving Mechanisms for Federated Learning
Implements differential privacy and secure aggregation
"""

import torch
import numpy as np
from typing import Dict, Optional
import copy

class DifferentialPrivacy:
    """
    Differential Privacy (DP) for Federated Learning
    Adds calibrated noise to model updates to prevent information leakage
    
    Guarantees: ε-differential privacy
    - Lower ε = stronger privacy (more noise)
    - Higher ε = weaker privacy (less noise)
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        noise_multiplier: Optional[float] = None
    ):
        """
        Initialize differential privacy mechanism
        
        Args:
            epsilon: Privacy budget (lower = more private)
            delta: Privacy parameter (typically 1/num_samples)
            max_grad_norm: Maximum L2 norm for gradient clipping
            noise_multiplier: Noise scale (auto-calculated if None)
        """
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        
        # Calculate noise multiplier if not provided
        if noise_multiplier is None:
            self.noise_multiplier = self._calculate_noise_multiplier()
        else:
            self.noise_multiplier = noise_multiplier
        
        print(f"\n🔐 Differential Privacy Initialized")
        print(f"   Epsilon (ε): {epsilon}")
        print(f"   Delta (δ): {delta}")
        print(f"   Max Gradient Norm: {max_grad_norm}")
        print(f"   Noise Multiplier: {self.noise_multiplier:.4f}\n")
    
    def _calculate_noise_multiplier(self) -> float:
        """
        Calculate noise multiplier from privacy parameters
        Uses simplified formula (for exact, use privacy accounting libraries)
        """
        # Simplified: σ ≈ sqrt(2 * ln(1.25/δ)) / ε
        sigma = np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        return sigma
    
    def clip_gradients(self, weights: Dict, clip_norm: Optional[float] = None) -> Dict:
        """
        Clip gradients/weights to have bounded L2 norm
        Prevents any single sample from having too much influence
        
        Args:
            weights: Model weights dictionary
            clip_norm: Clipping threshold (uses max_grad_norm if None)
        
        Returns:
            Clipped weights
        """
        if clip_norm is None:
            clip_norm = self.max_grad_norm
        
        clipped_weights = copy.deepcopy(weights)
        
        # Calculate total L2 norm
        total_norm = 0.0
        for key in weights.keys():
            total_norm += torch.sum(weights[key] ** 2).item()
        total_norm = np.sqrt(total_norm)
        
        # Clip if necessary
        if total_norm > clip_norm:
            clip_coef = clip_norm / (total_norm + 1e-6)
            for key in clipped_weights.keys():
                clipped_weights[key] = clipped_weights[key] * clip_coef
        
        return clipped_weights
    
    def add_noise(self, weights: Dict, sensitivity: Optional[float] = None) -> Dict:
        """
        Add Gaussian noise to weights for differential privacy
        
        Args:
            weights: Model weights dictionary
            sensitivity: Sensitivity of the function (uses max_grad_norm if None)
        
        Returns:
            Noised weights
        """
        if sensitivity is None:
            sensitivity = self.max_grad_norm
        
        noised_weights = copy.deepcopy(weights)
        
        # Noise scale: σ = sensitivity * noise_multiplier
        noise_scale = sensitivity * self.noise_multiplier
        
        for key in noised_weights.keys():
            # Generate Gaussian noise with same shape as weights
            noise = torch.randn_like(noised_weights[key]) * noise_scale
            noised_weights[key] = noised_weights[key] + noise
        
        return noised_weights
    
    def privatize_update(self, weights: Dict) -> Dict:
        """
        Apply full DP mechanism: clip + noise
        
        Args:
            weights: Model weights
        
        Returns:
            Privatized weights (clipped + noised)
        """
        # Step 1: Clip gradients
        clipped = self.clip_gradients(weights)
        
        # Step 2: Add noise
        privatized = self.add_noise(clipped)
        
        return privatized
    
    def get_privacy_spent(self, num_rounds: int, sampling_rate: float = 1.0) -> Dict:
        """
        Calculate cumulative privacy budget spent
        
        Args:
            num_rounds: Number of training rounds
            sampling_rate: Fraction of clients participating per round
        
        Returns:
            Privacy accounting information
        """
        # Simplified composition (for exact, use Opacus or TF Privacy)
        # ε_total ≈ ε * sqrt(num_rounds)  (strong composition)
        epsilon_spent = self.epsilon * np.sqrt(num_rounds * sampling_rate)
        
        return {
            'initial_epsilon': self.epsilon,
            'rounds': num_rounds,
            'sampling_rate': sampling_rate,
            'epsilon_spent': epsilon_spent,
            'delta': self.delta,
            'privacy_level': 'Strong' if epsilon_spent < 1.0 else 'Moderate' if epsilon_spent < 10.0 else 'Weak'
        }


class SecureAggregation:
    """
    Secure Aggregation Protocol
    Server cannot see individual client updates, only the aggregated result
    
    Simplified implementation (production would use cryptographic protocols)
    """
    
    def __init__(self, num_clients: int):
        """
        Initialize secure aggregation
        
        Args:
            num_clients: Number of participating clients
        """
        self.num_clients = num_clients
        self.client_masks = {}
        
        print(f"🔒 Secure Aggregation Initialized ({num_clients} clients)")
    
    def generate_pairwise_masks(self, client_id: str, weight_shapes: Dict) -> Dict:
        """
        Generate random masks for client
        In real implementation, these would be shared pairwise with other clients
        
        Args:
            client_id: Client identifier
            weight_shapes: Dictionary of parameter shapes
        
        Returns:
            Random masks for this client
        """
        masks = {}
        for key, shape in weight_shapes.items():
            # Generate random mask
            masks[key] = torch.randn(shape) * 0.1  # Small random values
        
        self.client_masks[client_id] = masks
        return masks
    
    def mask_update(self, client_id: str, weights: Dict) -> Dict:
        """
        Mask client update before sending to server
        
        Args:
            client_id: Client identifier
            weights: Client model weights
        
        Returns:
            Masked weights
        """
        if client_id not in self.client_masks:
            # Generate masks based on weight shapes
            shapes = {key: val.shape for key, val in weights.items()}
            self.generate_pairwise_masks(client_id, shapes)
        
        masked_weights = {}
        for key in weights.keys():
            masked_weights[key] = weights[key] + self.client_masks[client_id][key]
        
        return masked_weights
    
    def aggregate_masked_updates(self, masked_updates: list) -> Dict:
        """
        Aggregate masked updates - masks cancel out
        Sum of (w_i + mask_i) = Sum(w_i) + Sum(mask_i)
        
        In proper implementation, Sum(mask_i) = 0 by construction
        
        Args:
            masked_updates: List of masked weight dictionaries
        
        Returns:
            Aggregated weights (masks canceled)
        """
        if not masked_updates:
            raise ValueError("No masked updates provided")
        
        keys = masked_updates[0].keys()
        aggregated = {}
        
        for key in keys:
            aggregated[key] = torch.zeros_like(masked_updates[0][key])
            for update in masked_updates:
                aggregated[key] += update[key]
        
        # In simplified version, subtract all masks
        # In real implementation, masks would cancel automatically
        for client_id in self.client_masks:
            for key in keys:
                aggregated[key] -= self.client_masks[client_id][key]
        
        # Average
        aggregated = {key: val / len(masked_updates) for key, val in aggregated.items()}
        
        return aggregated


class HomomorphicEncryption:
    """
    Simplified Homomorphic Encryption simulation
    Allows computations on encrypted data
    
    NOTE: This is a SIMULATION for demonstration
    Production systems should use libraries like:
    - PySEAL (Microsoft SEAL)
    - TenSEAL
    - Paillier encryption
    """
    
    def __init__(self, key_size: int = 2048):
        """
        Initialize encryption scheme
        
        Args:
            key_size: Encryption key size (bits)
        """
        self.key_size = key_size
        self.public_key = self._generate_public_key()
        self.private_key = self._generate_private_key()
        
        print(f"🔑 Homomorphic Encryption Initialized (Simulated)")
        print(f"   Key Size: {key_size} bits\n")
    
    def _generate_public_key(self):
        """Generate public key (simulated)"""
        return np.random.randint(0, 1000)
    
    def _generate_private_key(self):
        """Generate private key (simulated)"""
        return np.random.randint(0, 1000)
    
    def encrypt(self, weights: Dict) -> Dict:
        """
        Encrypt model weights (simulated)
        
        Args:
            weights: Model weights
        
        Returns:
            Encrypted weights
        """
        encrypted = {}
        for key, value in weights.items():
            # Simulated encryption: add public key
            encrypted[key] = value + self.public_key
        
        return encrypted
    
    def decrypt(self, encrypted_weights: Dict) -> Dict:
        """
        Decrypt model weights (simulated)
        
        Args:
            encrypted_weights: Encrypted weights
        
        Returns:
            Decrypted weights
        """
        decrypted = {}
        for key, value in encrypted_weights.items():
            # Simulated decryption: subtract public key
            decrypted[key] = value - self.public_key
        
        return decrypted
    
    def homomorphic_add(self, enc1: Dict, enc2: Dict) -> Dict:
        """
        Add two encrypted weight dictionaries
        Result is encryption of (weights1 + weights2)
        
        Args:
            enc1: First encrypted weights
            enc2: Second encrypted weights
        
        Returns:
            Encrypted sum
        """
        result = {}
        for key in enc1.keys():
            result[key] = enc1[key] + enc2[key]
        
        return result


if __name__ == '__main__':
    print("Privacy-Preserving Mechanisms module loaded successfully!")
    print("\nAvailable mechanisms:")
    print("  - DifferentialPrivacy: ε-DP with gradient clipping and noise")
    print("  - SecureAggregation: Mask-based secure aggregation")
    print("  - HomomorphicEncryption: Computation on encrypted data (simulated)")
