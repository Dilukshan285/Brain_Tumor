"""
Quick test to demonstrate auto-resume functionality
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from federated.server import FederatedServer
import torch.nn as nn

print("\n" + "="*80)
print("🔄 TESTING AUTO-RESUME FUNCTIONALITY")
print("="*80 + "\n")

# Check if checkpoint exists
checkpoint_path = 'federated_models/latest_checkpoint.pth'

if os.path.exists(checkpoint_path):
    print(f"✅ Found checkpoint: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    
    print(f"\n📊 Checkpoint Information:")
    print(f"   Round: {checkpoint['round']}")
    print(f"   Timestamp: {checkpoint['timestamp']}")
    print(f"   Registered Clients: {checkpoint['registered_clients']}")
    
    if checkpoint['training_history']['global_accuracy']:
        print(f"\n📈 Training Progress:")
        print(f"   Completed Rounds: {len(checkpoint['training_history']['rounds'])}")
        print(f"   Latest Accuracy: {checkpoint['training_history']['global_accuracy'][-1]:.2f}%")
        print(f"   Latest Loss: {checkpoint['training_history']['global_loss'][-1]:.4f}")
        
        print(f"\n📊 Accuracy History:")
        for i, (round_num, acc) in enumerate(zip(
            checkpoint['training_history']['rounds'][-5:],
            checkpoint['training_history']['global_accuracy'][-5:]
        )):
            print(f"   Round {round_num}: {acc:.2f}%")
    
    print(f"\n🚀 When you restart training, it will resume from Round {checkpoint['round'] + 1}")
    
else:
    print(f"❌ No checkpoint found at: {checkpoint_path}")
    print(f"🆕 Training will start fresh from Round 1")

print("\n" + "="*80)
print("💡 To resume training, simply run:")
print("   python federated/train_federated.py")
print("="*80 + "\n")
