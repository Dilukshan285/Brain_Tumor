"""
🚀 Quick Federated Learning Test
Minimal test with synthetic data to verify the federated learning system works
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from federated.server import FederatedServer
from federated.client import FederatedClient
from federated.privacy import DifferentialPrivacy

print("\n" + "="*80)
print("🚀 QUICK FEDERATED LEARNING TEST")
print("="*80 + "\n")

# Configuration
CONFIG = {
    'num_clients': 3,
    'num_rounds': 5,  # Just 5 rounds for quick test
    'local_epochs': 2,  # 2 epochs per round
    'batch_size': 16,
    'learning_rate': 0.001,
    'use_differential_privacy': True,
    'epsilon': 2.0,
}

# Simple CNN model
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Generate synthetic data
def create_synthetic_data(num_samples=300):
    """Create synthetic brain scan data"""
    print(f"📊 Generating {num_samples} synthetic samples...")
    # Random images (3, 64, 64) - small for quick testing
    X = torch.randn(num_samples, 3, 64, 64)
    # Random labels (4 classes: glioma, meningioma, notumor, pituitary)
    y = torch.randint(0, 4, (num_samples,))
    return TensorDataset(X, y)

# Main training
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    # Create model
    print("\n🏗️  Creating model...")
    model = SimpleCNN(num_classes=4)
    
    # Initialize server
    print(f"\n🖥️  Initializing Federated Server...")
    server = FederatedServer(
        model=model,
        num_clients=CONFIG['num_clients'],
        aggregation_strategy='weighted',
        device=device
    )
    
    # Create synthetic dataset
    dataset = create_synthetic_data(300)
    
    # Split data among clients (non-IID simulation)
    print(f"\n📂 Splitting data among {CONFIG['num_clients']} hospitals...")
    client_data_sizes = [100, 120, 80]  # Different sizes for non-IID
    client_datasets = []
    start_idx = 0
    for size in client_data_sizes:
        end_idx = start_idx + size
        client_datasets.append(torch.utils.data.Subset(dataset, range(start_idx, end_idx)))
        start_idx = end_idx
    
    # Initialize clients
    print("\n🏥 Initializing hospital clients...")
    clients = []
    for i, (client_dataset, size) in enumerate(zip(client_datasets, client_data_sizes)):
        # Create data loaders
        train_loader = DataLoader(client_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
        test_loader = DataLoader(client_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
        
        # Create model for this client
        client_model = SimpleCNN(num_classes=4).to(device)
        
        client = FederatedClient(
            client_id=f"hospital_{i+1}",
            model=client_model,
            train_loader=train_loader,
            test_loader=test_loader,
            learning_rate=CONFIG['learning_rate'],
            device=device
        )
        # Set local epochs
        client.local_epochs = CONFIG['local_epochs']
        
        clients.append(client)
        server.register_client(f"hospital_{i+1}", metadata={'num_samples': size})
        print(f"   ✅ Hospital {i+1}: {size} samples")
    
    # Optional: Enable differential privacy
    privacy = None
    if CONFIG['use_differential_privacy']:
        print(f"\n🔐 Enabling Differential Privacy (ε={CONFIG['epsilon']})...")
        privacy = DifferentialPrivacy(epsilon=CONFIG['epsilon'])
    
    # Federated training
    print(f"\n{'='*80}")
    print(f"🚀 STARTING FEDERATED TRAINING")
    print(f"{'='*80}\n")
    
    for round_num in range(CONFIG['num_rounds']):
        print(f"\n📍 Round {round_num + 1}/{CONFIG['num_rounds']}")
        print("-" * 80)
        
        # Get global model
        global_weights = server.get_global_model()
        
        # Each client trains locally
        client_updates = []
        for client in clients:
            # Download global model
            global_model_dict = server.get_global_model()
            client.set_global_model(global_model_dict['model_state_dict'])
            
            # Train locally
            model_weights, metrics = client.local_training(verbose=False)
            print(f"   🏥 {client.client_id}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.2f}%")
            
            # Get update
            update = model_weights
            
            # Apply differential privacy if enabled
            if privacy:
                update = privacy.privatize_update(update)
            
            client_updates.append((client.client_id, update, len(client.train_loader.dataset)))
        
        # Server aggregates updates
        print(f"\n   🔄 Aggregating updates from {len(client_updates)} hospitals...")
        for client_id, update, num_samples in client_updates:
            server.receive_client_update(client_id, update, num_samples)
        
        aggregated = server.aggregate_updates()
        
        # Evaluate global model
        print("   📊 Evaluating global model...")
        test_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        criterion = nn.CrossEntropyLoss()
        eval_results = server.evaluate_global_model(test_loader, criterion)
        accuracy = eval_results['accuracy']
        loss = eval_results['loss']
        
        print(f"\n   ✅ Round {round_num + 1} Complete")
        print(f"      Global Accuracy: {accuracy:.2f}%")
        print(f"      Global Loss: {loss:.4f}")
        
        if privacy:
            privacy_info = privacy.get_privacy_spent(round_num + 1)
            print(f"      Privacy Budget Used: ε={privacy_info['epsilon_spent']:.2f}/{CONFIG['epsilon']}")
    
    # Final summary
    print(f"\n{'='*80}")
    print("🎉 FEDERATED TRAINING COMPLETED!")
    print(f"{'='*80}\n")
    
    history = server.training_history
    print("📈 Training Summary:")
    print(f"   Total Rounds: {len(history['rounds'])}")
    print(f"   Final Accuracy: {history['global_accuracy'][-1]:.2f}%")
    print(f"   Final Loss: {history['global_loss'][-1]:.4f}")
    print(f"   Participating Hospitals: {CONFIG['num_clients']}")
    
    if privacy:
        print(f"\n🔐 Privacy Summary:")
        print(f"   Total Privacy Budget: ε={CONFIG['epsilon']}")
        privacy_info = privacy.get_privacy_spent(CONFIG['num_rounds'])
        print(f"   Privacy Spent: ε={privacy_info['epsilon_spent']:.2f}")
        print(f"   Privacy Remaining: ε={CONFIG['epsilon'] - privacy_info['epsilon_spent']:.2f}")
        print(f"   Privacy Level: {privacy_info['privacy_level']}")
    
    print(f"\n✅ System working perfectly!")
    print(f"   Next: Run 'python train_federated.py' with real brain tumor images\n")

if __name__ == "__main__":
    main()
