"""
🚀 Federated Learning Training Script
Complete end-to-end federated learning simulation for brain tumor detection
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import numpy as np
from datetime import datetime
import json

from federated.server import FederatedServer
from federated.client import FederatedClient
from federated.aggregators import get_aggregator
from federated.privacy import DifferentialPrivacy

# Configuration
CONFIG = {
    'num_clients': 3,  # Simulate 3 hospitals
    'num_rounds': 20,  # 20 federated training rounds
    'local_epochs': 5,  # Each hospital trains for 5 epochs locally
    'batch_size': 32,
    'learning_rate': 0.001,
    'aggregation_strategy': 'weighted',  # 'fedavg', 'weighted', 'fedprox'
    'use_differential_privacy': False,  # Set True for DP
    'dp_epsilon': 1.0,
    'dp_delta': 1e-5,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'resume_from_checkpoint': True,  # Auto-resume from last checkpoint
    'checkpoint_path': 'latest_checkpoint.pth'  # Path to resume from (relative to save_dir)
}

# Data paths
TRAIN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'Training')
TEST_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'Testing')

def create_model():
    """Create a fresh model instance (EfficientNet-B4)"""
    from torchvision import models
    
    model = models.efficientnet_b4(weights=None)
    num_features = model.classifier[1].in_features
    
    # Custom classifier matching your ensemble
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, 4)  # 4 classes: glioma, meningioma, pituitary, notumor
    )
    
    return model

def split_data_federated(train_dataset, num_clients, iid=True):
    """
    Split training data across clients (hospitals)
    
    Args:
        train_dataset: Full training dataset
        num_clients: Number of hospitals to simulate
        iid: If True, data is IID (identical distribution)
             If False, data is non-IID (different distributions per hospital)
    
    Returns:
        List of dataset subsets for each client
    """
    total_size = len(train_dataset)
    
    if iid:
        # IID: Random split
        print(f"📊 Splitting data (IID mode)")
        sizes = [total_size // num_clients] * num_clients
        sizes[-1] += total_size % num_clients  # Add remainder to last client
        
        client_datasets = random_split(train_dataset, sizes)
    else:
        # Non-IID: Different class distributions per hospital
        print(f"📊 Splitting data (Non-IID mode)")
        
        # Get indices for each class
        class_indices = {i: [] for i in range(4)}
        for idx, (_, label) in enumerate(train_dataset):
            class_indices[label].append(idx)
        
        # Distribute classes unevenly
        client_indices = [[] for _ in range(num_clients)]
        
        # Hospital A: More glioma and meningioma
        client_indices[0] = (class_indices[0][:len(class_indices[0])//2] +  # 50% glioma
                            class_indices[1][:len(class_indices[1])//2])   # 50% meningioma
        
        # Hospital B: More pituitary and notumor
        client_indices[1] = (class_indices[2][:len(class_indices[2])//2] +  # 50% pituitary
                            class_indices[3][:len(class_indices[3])//2])   # 50% notumor
        
        # Hospital C: Balanced
        client_indices[2] = (class_indices[0][len(class_indices[0])//2:] +
                            class_indices[1][len(class_indices[1])//2:] +
                            class_indices[2][len(class_indices[2])//2:] +
                            class_indices[3][len(class_indices[3])//2:])
        
        client_datasets = [Subset(train_dataset, indices) for indices in client_indices]
    
    # Print distribution
    for i, dataset in enumerate(client_datasets):
        print(f"   Hospital {chr(65+i)}: {len(dataset)} samples")
    
    return client_datasets

def main():
    """Main federated learning training loop"""
    
    print(f"\n{'='*100}")
    print("🌐 FEDERATED LEARNING - BRAIN TUMOR DETECTION")
    print(f"{'='*100}\n")
    
    # Print configuration
    print("📋 Configuration:")
    for key, value in CONFIG.items():
        print(f"   {key}: {value}")
    print()
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load full datasets
    print("📂 Loading datasets...")
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
    
    print(f"✅ Total training samples: {len(train_dataset)}")
    print(f"✅ Total test samples: {len(test_dataset)}")
    print(f"✅ Classes: {train_dataset.classes}\n")
    
    # Split data across hospitals
    client_datasets = split_data_federated(
        train_dataset,
        CONFIG['num_clients'],
        iid=True  # Set to False for non-IID simulation
    )
    
    # Create data loaders for each hospital
    client_loaders = []
    for i, client_data in enumerate(client_datasets):
        train_loader = DataLoader(
            client_data,
            batch_size=CONFIG['batch_size'],
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        # All hospitals share same test set (or could split it too)
        test_loader = DataLoader(
            test_dataset,
            batch_size=CONFIG['batch_size'],
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        client_loaders.append((train_loader, test_loader))
    
    # Initialize federated server
    print(f"\n{'='*100}")
    print("🖥️  INITIALIZING FEDERATED SERVER")
    print(f"{'='*100}\n")
    
    device = torch.device(CONFIG['device'])
    global_model = create_model()
    
    server = FederatedServer(
        model=global_model,
        device=device,
        num_clients=CONFIG['num_clients'],
        min_clients=2,
        aggregation_strategy=CONFIG['aggregation_strategy'],
        save_dir='federated_models'
    )
    
    # Initialize clients (hospitals)
    print(f"\n{'='*100}")
    print("🏥 INITIALIZING HOSPITAL CLIENTS")
    print(f"{'='*100}\n")
    
    clients = []
    hospital_names = ['India', 'USA', 'Europe']
    
    for i in range(CONFIG['num_clients']):
        client_id = f"Hospital_{chr(65+i)}_{hospital_names[i]}"
        train_loader, test_loader = client_loaders[i]
        
        client = FederatedClient(
            client_id=client_id,
            model=create_model(),
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            learning_rate=CONFIG['learning_rate'],
            local_epochs=CONFIG['local_epochs'],
            metadata={
                'location': hospital_names[i],
                'num_patients': len(train_loader.dataset)
            }
        )
        
        # Register with server
        server.register_client(client_id, client.metadata)
        
        clients.append(client)
    
    # Initialize differential privacy (optional)
    dp_mechanism = None
    if CONFIG['use_differential_privacy']:
        print(f"\n{'='*100}")
        print("🔐 INITIALIZING DIFFERENTIAL PRIVACY")
        print(f"{'='*100}\n")
        
        dp_mechanism = DifferentialPrivacy(
            epsilon=CONFIG['dp_epsilon'],
            delta=CONFIG['dp_delta'],
            max_grad_norm=1.0
        )
    
    # Check for existing checkpoint and resume
    start_round = 0
    checkpoint_full_path = os.path.join('federated_models', CONFIG['checkpoint_path'])
    if CONFIG['resume_from_checkpoint'] and os.path.exists(checkpoint_full_path):
        print(f"\n{'='*100}")
        print("🔄 RESUMING FROM CHECKPOINT")
        print(f"{'='*100}\n")
        
        try:
            checkpoint_data = server.load_checkpoint(checkpoint_full_path)
            start_round = checkpoint_data['round'] + 1  # Start from next round
            print(f"✅ Loaded checkpoint from round {checkpoint_data['round']}")
            print(f"📊 Previous accuracy: {checkpoint_data['training_history']['global_accuracy'][-1]:.2f}%")
            print(f"🚀 Resuming from round {start_round + 1}/{CONFIG['num_rounds']}\n")
        except Exception as e:
            print(f"⚠️  Could not load checkpoint: {e}")
            print(f"🆕 Starting fresh training from round 1\n")
            start_round = 0
    else:
        print(f"\n{'='*100}")
        print("🆕 STARTING FRESH TRAINING")
        print(f"{'='*100}\n")
    
    # Federated training loop
    print(f"\n{'='*100}")
    print("🚀 FEDERATED TRAINING")
    print(f"{'='*100}\n")
    
    test_loader_global = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False
    )
    
    criterion = nn.CrossEntropyLoss()
    
    for round_num in range(start_round, CONFIG['num_rounds']):
        print(f"\n{'='*100}")
        print(f"📡 FEDERATED ROUND {round_num + 1}/{CONFIG['num_rounds']}")
        print(f"{'='*100}\n")
        
        # Get global model
        global_weights = server.get_global_model()['model_state_dict']
        
        # Each hospital trains locally
        client_updates = []
        
        for client in clients:
            # Download global model
            client.set_global_model(global_weights)
            
            # Local training
            local_weights, metrics = client.local_training(verbose=True)
            
            # Apply differential privacy if enabled
            if dp_mechanism:
                print(f"🔐 Applying differential privacy to {client.client_id}")
                local_weights = dp_mechanism.privatize_update(local_weights)
            
            # Send update to server
            server.receive_client_update(
                client_id=client.client_id,
                model_weights=local_weights,
                num_samples=metrics['num_samples'],
                metrics=metrics
            )
        
        # Server aggregates updates
        success = server.aggregate_updates()
        
        if success:
            # Evaluate global model
            metrics = server.evaluate_global_model(test_loader_global, criterion)
            
            # Save "latest" checkpoint after every round (for resume)
            server.save_checkpoint(CONFIG['checkpoint_path'])
            
            # Save numbered checkpoint every 5 rounds (for history)
            if (round_num + 1) % 5 == 0:
                server.save_checkpoint(f"checkpoint_round_{round_num + 1}.pth")
                print(f"💾 Saved checkpoint: checkpoint_round_{round_num + 1}.pth")
        
        # Print privacy budget if using DP
        if dp_mechanism:
            privacy_spent = dp_mechanism.get_privacy_spent(round_num + 1)
            print(f"\n🔐 Privacy Budget Spent:")
            print(f"   Epsilon: {privacy_spent['epsilon_spent']:.2f}")
            print(f"   Privacy Level: {privacy_spent['privacy_level']}\n")
    
    # Final results
    print(f"\n{'='*100}")
    print("🎉 FEDERATED TRAINING COMPLETED")
    print(f"{'='*100}\n")
    
    # Save final model
    final_checkpoint = server.save_checkpoint('final_federated_model.pth')
    
    # Export training history
    history_file = server.export_training_history()
    
    # Print final statistics
    status = server.get_server_status()
    print("📊 Final Statistics:")
    print(f"   Total Rounds: {status['total_rounds']}")
    print(f"   Final Accuracy: {status['latest_accuracy']:.2f}%")
    print(f"   Registered Hospitals: {status['registered_clients']}")
    print(f"   Model Saved: {final_checkpoint}")
    print(f"   History Saved: {history_file}\n")
    
    # Local vs Global comparison
    print(f"\n{'='*100}")
    print("📈 LOCAL vs GLOBAL MODEL COMPARISON")
    print(f"{'='*100}\n")
    
    for client in clients:
        local_metrics = client.local_evaluation()
        print(f"{client.client_id}:")
        print(f"   Local Model: {local_metrics['accuracy']:.2f}%")
        print(f"   Global Model: {status['latest_accuracy']:.2f}%")
        print(f"   Improvement: {status['latest_accuracy'] - local_metrics['accuracy']:.2f}%\n")
    
    print(f"{'='*100}")
    print("✅ Federated learning successfully converted your project!")
    print(f"{'='*100}\n")

if __name__ == '__main__':
    main()
