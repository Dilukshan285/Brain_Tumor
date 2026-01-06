"""
🚀 Federated Learning - Quick Demo
Minimal example to test federated learning setup
"""

import sys
import os
import torch
import torch.nn as nn
from torchvision import models

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("\n" + "="*80)
print("🌐 FEDERATED LEARNING - QUICK DEMO")
print("="*80 + "\n")

# Test imports
print("📦 Testing imports...")
try:
    from federated.server import FederatedServer
    from federated.client import FederatedClient
    from federated.aggregators import get_aggregator
    from federated.privacy import DifferentialPrivacy
    print("✅ All federated modules imported successfully!\n")
except Exception as e:
    print(f"❌ Import error: {e}\n")
    exit(1)

# Create a simple model
print("🏗️  Creating model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Device: {device}\n")

model = models.efficientnet_b4(weights=None)
num_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.BatchNorm1d(512),
    nn.Dropout(p=0.3),
    nn.Linear(512, 4)
)

# Initialize server
print("🖥️  Initializing Federated Server...")
server = FederatedServer(
    model=model,
    device=device,
    num_clients=3,
    aggregation_strategy='fedavg'
)

# Test aggregation algorithms
print("\n📊 Testing Aggregation Algorithms...")
aggregators = ['fedavg', 'weighted', 'median']
for agg in aggregators:
    try:
        aggregator = get_aggregator(agg)
        print(f"   ✅ {agg}: Available")
    except Exception as e:
        print(f"   ❌ {agg}: {e}")

# Test privacy mechanisms
print("\n🔐 Testing Privacy Mechanisms...")
dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)

# Create dummy weights
dummy_weights = {
    'layer1': torch.randn(10, 10),
    'layer2': torch.randn(5, 5)
}

# Test gradient clipping
print("   Testing gradient clipping...")
clipped = dp.clip_gradients(dummy_weights)
print("   ✅ Gradient clipping works")

# Test noise addition
print("   Testing noise addition...")
noised = dp.add_noise(dummy_weights)
print("   ✅ Noise addition works")

# Test full privatization
print("   Testing full DP mechanism...")
privatized = dp.privatize_update(dummy_weights)
print("   ✅ Differential privacy works\n")

# Server status
print("📊 Server Status:")
status = server.get_server_status()
for key, value in status.items():
    print(f"   {key}: {value}")

print("\n" + "="*80)
print("✅ FEDERATED LEARNING DEMO COMPLETED SUCCESSFULLY!")
print("="*80)
print("\n🎯 Next Steps:")
print("   1. Run full training: python train_federated.py")
print("   2. Check README.md for detailed documentation")
print("   3. Customize CONFIG in train_federated.py")
print("\n")
