"""
🌐 Federated Learning Server - Central Aggregation Node
Manages global model, aggregates updates from hospitals, and coordinates training rounds
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime
import copy
import numpy as np
from pathlib import Path

class FederatedServer:
    """
    Central aggregation server for federated learning
    
    Responsibilities:
    - Store and manage global model
    - Accept weight updates from clients (hospitals)
    - Aggregate updates using FedAvg algorithm
    - Track training progress across rounds
    - Evaluate global model performance
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_clients: int = 3,
        min_clients: int = 2,
        aggregation_strategy: str = 'fedavg',
        save_dir: str = 'federated_models'
    ):
        """
        Initialize federated server
        
        Args:
            model: PyTorch model (your ensemble predictor)
            device: CPU or GPU device
            num_clients: Expected number of participating hospitals
            min_clients: Minimum clients required for aggregation
            aggregation_strategy: 'fedavg', 'fedprox', or 'weighted'
            save_dir: Directory to save global model checkpoints
        """
        self.device = device
        self.num_clients = num_clients
        self.min_clients = min_clients
        self.aggregation_strategy = aggregation_strategy
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Global model
        self.global_model = model.to(device)
        self.global_model.eval()
        
        # Training state
        self.current_round = 0
        self.client_updates = {}
        self.registered_clients = {}
        self.training_history = {
            'rounds': [],
            'global_accuracy': [],
            'global_loss': [],
            'participating_clients': [],
            'aggregation_time': []
        }
        
        print(f"\n{'='*80}")
        print("🌐 FEDERATED LEARNING SERVER INITIALIZED")
        print(f"{'='*80}")
        print(f"Expected Clients: {num_clients}")
        print(f"Minimum Clients: {min_clients}")
        print(f"Aggregation Strategy: {aggregation_strategy}")
        print(f"Device: {device}")
        print(f"Save Directory: {save_dir}")
        print(f"{'='*80}\n")
    
    def register_client(self, client_id: str, metadata: Optional[Dict] = None) -> Dict:
        """
        Register a new client (hospital) with the server
        
        Args:
            client_id: Unique identifier for the client
            metadata: Optional metadata (location, data size, etc.)
        
        Returns:
            Registration confirmation with global model version
        """
        if client_id in self.registered_clients:
            print(f"⚠️  Client {client_id} already registered. Updating metadata.")
        else:
            print(f"✅ Registering new client: {client_id}")
        
        self.registered_clients[client_id] = {
            'id': client_id,
            'registered_at': datetime.now().isoformat(),
            'metadata': metadata or {},
            'rounds_participated': 0,
            'last_update': None
        }
        
        return {
            'status': 'registered',
            'client_id': client_id,
            'global_round': self.current_round,
            'message': f'Successfully registered with server'
        }
    
    def get_global_model(self) -> Dict:
        """
        Provide global model weights to clients
        
        Returns:
            Dictionary containing model state and metadata
        """
        return {
            'model_state_dict': copy.deepcopy(self.global_model.state_dict()),
            'round': self.current_round,
            'timestamp': datetime.now().isoformat(),
            'num_clients': len(self.registered_clients)
        }
    
    def receive_client_update(
        self,
        client_id: str,
        model_weights: Dict,
        num_samples: int,
        metrics: Optional[Dict] = None
    ) -> Dict:
        """
        Receive model update from a client
        
        Args:
            client_id: ID of the client sending update
            model_weights: Trained model weights from client
            num_samples: Number of training samples used
            metrics: Optional training metrics (loss, accuracy)
        
        Returns:
            Acknowledgment with current status
        """
        if client_id not in self.registered_clients:
            return {
                'status': 'error',
                'message': f'Client {client_id} not registered. Please register first.'
            }
        
        print(f"📥 Received update from {client_id}")
        print(f"   Samples: {num_samples}")
        if metrics:
            print(f"   Local Accuracy: {metrics.get('accuracy', 'N/A')}")
            print(f"   Local Loss: {metrics.get('loss', 'N/A')}")
        
        # Store update
        self.client_updates[client_id] = {
            'weights': model_weights,
            'num_samples': num_samples,
            'metrics': metrics or {},
            'received_at': datetime.now().isoformat()
        }
        
        # Update client info
        self.registered_clients[client_id]['rounds_participated'] += 1
        self.registered_clients[client_id]['last_update'] = datetime.now().isoformat()
        
        return {
            'status': 'received',
            'round': self.current_round,
            'clients_received': len(self.client_updates),
            'clients_pending': self.num_clients - len(self.client_updates)
        }
    
    def aggregate_updates(self) -> bool:
        """
        Aggregate client updates using specified strategy
        
        Returns:
            True if aggregation successful, False otherwise
        """
        if len(self.client_updates) < self.min_clients:
            print(f"⚠️  Not enough clients for aggregation")
            print(f"   Received: {len(self.client_updates)}, Required: {self.min_clients}")
            return False
        
        print(f"\n{'='*80}")
        print(f"🔄 AGGREGATING UPDATES - Round {self.current_round + 1}")
        print(f"{'='*80}")
        print(f"Participating Clients: {len(self.client_updates)}")
        
        start_time = datetime.now()
        
        if self.aggregation_strategy == 'fedavg':
            self._federated_averaging()
        elif self.aggregation_strategy == 'weighted':
            self._weighted_averaging()
        else:
            raise ValueError(f"Unknown aggregation strategy: {self.aggregation_strategy}")
        
        aggregation_time = (datetime.now() - start_time).total_seconds()
        
        # Update training history
        self.training_history['rounds'].append(self.current_round + 1)
        self.training_history['participating_clients'].append(len(self.client_updates))
        self.training_history['aggregation_time'].append(aggregation_time)
        
        # Clear updates for next round
        self.client_updates.clear()
        self.current_round += 1
        
        print(f"✅ Aggregation completed in {aggregation_time:.2f}s")
        print(f"{'='*80}\n")
        
        return True
    
    def _federated_averaging(self):
        """
        FedAvg: Simple averaging of client weights
        W_global = (W_1 + W_2 + ... + W_n) / n
        """
        print("📊 Using FedAvg (Simple Average)")
        
        global_dict = self.global_model.state_dict()
        
        # Initialize aggregated weights
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key], dtype=torch.float32)
        
        # Sum all client weights
        for client_id, update in self.client_updates.items():
            client_weights = update['weights']
            for key in global_dict.keys():
                # Handle integer types (like batch norm counters)
                if global_dict[key].dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                    global_dict[key] = client_weights[key]
                else:
                    global_dict[key] = global_dict[key] + client_weights[key].float()
        
        # Average
        num_clients = len(self.client_updates)
        for key in global_dict.keys():
            if global_dict[key].dtype not in [torch.long, torch.int, torch.int32, torch.int64]:
                global_dict[key] = global_dict[key] / num_clients
        
        # Update global model
        self.global_model.load_state_dict(global_dict, strict=False)
    
    def _weighted_averaging(self):
        """
        Weighted FedAvg: Weight by number of training samples
        W_global = (n_1*W_1 + n_2*W_2 + ... + n_k*W_k) / (n_1 + n_2 + ... + n_k)
        """
        print("📊 Using Weighted FedAvg (Sample-based)")
        
        global_dict = self.global_model.state_dict()
        
        # Calculate total samples
        total_samples = sum(update['num_samples'] for update in self.client_updates.values())
        
        # Initialize aggregated weights
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key], dtype=torch.float32)
        
        # Weighted sum
        for client_id, update in self.client_updates.items():
            client_weights = update['weights']
            weight = update['num_samples'] / total_samples
            print(f"   {client_id}: weight = {weight:.3f}")
            
            for key in global_dict.keys():
                # Convert to float for computation, then back to original dtype
                if global_dict[key].dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                    # For integer types (like batch norm num_batches_tracked), just take first client's value
                    if key not in ['dummy']:  # First iteration
                        global_dict[key] = client_weights[key]
                else:
                    global_dict[key] = global_dict[key] + weight * client_weights[key].float()
        
        # Update global model
        self.global_model.load_state_dict(global_dict, strict=False)
    
    def evaluate_global_model(self, test_loader, criterion) -> Dict:
        """
        Evaluate global model on test set
        
        Args:
            test_loader: PyTorch DataLoader for test data
            criterion: Loss function
        
        Returns:
            Evaluation metrics
        """
        self.global_model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.global_model(inputs)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = total_loss / len(test_loader)
        
        # Update history
        self.training_history['global_accuracy'].append(accuracy)
        self.training_history['global_loss'].append(avg_loss)
        
        metrics = {
            'round': self.current_round,
            'accuracy': accuracy,
            'loss': avg_loss,
            'correct': correct,
            'total': total
        }
        
        print(f"\n📊 Global Model Evaluation - Round {self.current_round}")
        print(f"   Accuracy: {accuracy:.2f}%")
        print(f"   Loss: {avg_loss:.4f}")
        print(f"   Correct: {correct}/{total}\n")
        
        return metrics
    
    def save_checkpoint(self, filename: Optional[str] = None):
        """Save global model checkpoint"""
        if filename is None:
            filename = f"global_model_round_{self.current_round}.pth"
        
        filepath = self.save_dir / filename
        
        checkpoint = {
            'round': self.current_round,
            'model_state_dict': self.global_model.state_dict(),
            'training_history': self.training_history,
            'registered_clients': self.registered_clients,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(checkpoint, filepath)
        print(f"💾 Checkpoint saved: {filepath}")
        
        return str(filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load global model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.current_round = checkpoint['round']
        self.global_model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint['training_history']
        self.registered_clients = checkpoint.get('registered_clients', {})
        
        print(f"📂 Checkpoint loaded: {filepath}")
        print(f"   Round: {self.current_round}")
    
    def get_server_status(self) -> Dict:
        """Get current server status"""
        return {
            'current_round': self.current_round,
            'registered_clients': len(self.registered_clients),
            'pending_updates': len(self.client_updates),
            'total_rounds': len(self.training_history['rounds']),
            'latest_accuracy': self.training_history['global_accuracy'][-1] if self.training_history['global_accuracy'] else None,
            'aggregation_strategy': self.aggregation_strategy
        }
    
    def export_training_history(self, filename: str = 'training_history.json'):
        """Export training history to JSON"""
        filepath = self.save_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        print(f"📊 Training history exported: {filepath}")
        return str(filepath)


if __name__ == '__main__':
    print("Federated Server module loaded successfully!")
