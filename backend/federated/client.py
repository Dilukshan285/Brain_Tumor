"""
🏥 Federated Learning Client - Hospital Node
Trains models locally on hospital data and communicates with central server
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import copy
from datetime import datetime
from pathlib import Path

class FederatedClient:
    """
    Client node for federated learning (represents a hospital)
    
    Responsibilities:
    - Download global model from server
    - Train on local hospital data
    - Upload only model weights (NOT patient data)
    - Track local performance metrics
    """
    
    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        learning_rate: float = 0.001,
        local_epochs: int = 5,
        metadata: Optional[Dict] = None
    ):
        """
        Initialize federated client
        
        Args:
            client_id: Unique identifier (e.g., "Hospital_A_India")
            model: PyTorch model architecture (same as server)
            train_loader: Local training data
            test_loader: Local test data
            device: CPU or GPU device
            learning_rate: Learning rate for local training
            local_epochs: Number of epochs to train locally
            metadata: Optional client metadata (location, num_patients, etc.)
        """
        self.client_id = client_id
        self.device = device
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.metadata = metadata or {}
        
        # Local model
        self.model = model.to(device)
        
        # Data loaders
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training history
        self.training_history = {
            'rounds': [],
            'local_accuracy': [],
            'local_loss': [],
            'training_time': [],
            'samples_used': []
        }
        
        # State
        self.current_round = 0
        self.is_registered = False
        
        print(f"\n{'='*80}")
        print(f"🏥 FEDERATED CLIENT INITIALIZED: {client_id}")
        print(f"{'='*80}")
        print(f"Training Samples: {len(train_loader.dataset)}")
        print(f"Test Samples: {len(test_loader.dataset)}")
        print(f"Local Epochs: {local_epochs}")
        print(f"Learning Rate: {learning_rate}")
        print(f"Device: {device}")
        if metadata:
            print(f"Metadata: {metadata}")
        print(f"{'='*80}\n")
    
    def set_global_model(self, global_weights: Dict):
        """
        Update local model with global model weights from server
        
        Args:
            global_weights: State dict from server's global model
        """
        self.model.load_state_dict(global_weights)
        print(f"✅ {self.client_id}: Global model weights loaded")
    
    def local_training(self, verbose: bool = True) -> Tuple[Dict, Dict]:
        """
        Train model on local data for specified epochs
        
        Args:
            verbose: Print training progress
        
        Returns:
            Tuple of (model_weights, training_metrics)
        """
        print(f"\n{'='*80}")
        print(f"🔧 {self.client_id}: Starting Local Training - Round {self.current_round + 1}")
        print(f"{'='*80}")
        
        self.model.train()
        start_time = datetime.now()
        
        epoch_losses = []
        epoch_accuracies = []
        
        for epoch in range(self.local_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            epoch_loss = running_loss / len(self.train_loader)
            epoch_accuracy = 100 * correct / total
            
            epoch_losses.append(epoch_loss)
            epoch_accuracies.append(epoch_accuracy)
            
            if verbose:
                print(f"   Epoch {epoch+1}/{self.local_epochs}: "
                      f"Loss={epoch_loss:.4f}, Accuracy={epoch_accuracy:.2f}%")
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Get final weights
        model_weights = copy.deepcopy(self.model.state_dict())
        
        # Training metrics
        metrics = {
            'client_id': self.client_id,
            'round': self.current_round + 1,
            'loss': epoch_losses[-1],
            'accuracy': epoch_accuracies[-1],
            'num_samples': len(self.train_loader.dataset),
            'training_time': training_time,
            'local_epochs': self.local_epochs
        }
        
        # Update history
        self.training_history['rounds'].append(self.current_round + 1)
        self.training_history['local_accuracy'].append(epoch_accuracies[-1])
        self.training_history['local_loss'].append(epoch_losses[-1])
        self.training_history['training_time'].append(training_time)
        self.training_history['samples_used'].append(len(self.train_loader.dataset))
        
        print(f"✅ Training completed in {training_time:.2f}s")
        print(f"   Final Accuracy: {epoch_accuracies[-1]:.2f}%")
        print(f"   Final Loss: {epoch_losses[-1]:.4f}")
        print(f"{'='*80}\n")
        
        self.current_round += 1
        
        return model_weights, metrics
    
    def local_evaluation(self) -> Dict:
        """
        Evaluate local model on local test set
        
        Returns:
            Evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = total_loss / len(self.test_loader)
        
        metrics = {
            'client_id': self.client_id,
            'accuracy': accuracy,
            'loss': avg_loss,
            'correct': correct,
            'total': total
        }
        
        print(f"📊 {self.client_id}: Local Evaluation")
        print(f"   Accuracy: {accuracy:.2f}%")
        print(f"   Loss: {avg_loss:.4f}\n")
        
        return metrics
    
    def calculate_weight_difference(self, initial_weights: Dict) -> Dict:
        """
        Calculate difference between current and initial weights
        (Used for some federated algorithms like FedProx)
        
        Args:
            initial_weights: Model weights before local training
        
        Returns:
            Weight differences
        """
        current_weights = self.model.state_dict()
        weight_diff = {}
        
        for key in current_weights.keys():
            weight_diff[key] = current_weights[key] - initial_weights[key]
        
        return weight_diff
    
    def get_num_samples(self) -> int:
        """Get number of training samples"""
        return len(self.train_loader.dataset)
    
    def get_client_info(self) -> Dict:
        """Get client information"""
        return {
            'client_id': self.client_id,
            'num_train_samples': len(self.train_loader.dataset),
            'num_test_samples': len(self.test_loader.dataset),
            'local_epochs': self.local_epochs,
            'learning_rate': self.learning_rate,
            'current_round': self.current_round,
            'metadata': self.metadata,
            'training_history': self.training_history
        }
    
    def save_local_model(self, save_dir: str = 'local_models'):
        """Save local model checkpoint"""
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        filename = f"{self.client_id}_round_{self.current_round}.pth"
        filepath = save_path / filename
        
        checkpoint = {
            'client_id': self.client_id,
            'round': self.current_round,
            'model_state_dict': self.model.state_dict(),
            'training_history': self.training_history,
            'metadata': self.metadata,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(checkpoint, filepath)
        print(f"💾 {self.client_id}: Model saved to {filepath}")
        
        return str(filepath)


class FederatedClientSimulator:
    """
    Simulates multiple hospitals on the same machine for testing
    """
    
    def __init__(
        self,
        num_clients: int,
        model_fn,
        data_loaders: list,
        device: torch.device
    ):
        """
        Initialize client simulator
        
        Args:
            num_clients: Number of simulated hospitals
            model_fn: Function that creates a fresh model instance
            data_loaders: List of (train_loader, test_loader) tuples
            device: CPU or GPU device
        """
        self.num_clients = num_clients
        self.device = device
        self.clients = []
        
        # Create clients
        for i in range(num_clients):
            client_id = f"Hospital_{chr(65+i)}"  # Hospital_A, Hospital_B, etc.
            train_loader, test_loader = data_loaders[i]
            
            client = FederatedClient(
                client_id=client_id,
                model=model_fn(),
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                metadata={
                    'location': ['India', 'USA', 'Europe'][i % 3],
                    'num_patients': len(train_loader.dataset)
                }
            )
            
            self.clients.append(client)
        
        print(f"\n🏥 Created {num_clients} simulated hospital clients")
    
    def get_client(self, index: int) -> FederatedClient:
        """Get client by index"""
        return self.clients[index]
    
    def get_all_clients(self) -> list:
        """Get all clients"""
        return self.clients


if __name__ == '__main__':
    print("Federated Client module loaded successfully!")
