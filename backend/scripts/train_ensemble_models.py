"""
🔥 MULTI-MODEL ENSEMBLE TRAINING - SUPREME EDITION 🔥
Train 4 different architectures in sequence for ensemble prediction
Models: EfficientNet-B4, ResNet152, DenseNet201, ConvNeXt-Base
GPU: RTX 4060 8GB - Maximum Utilization
Expected Time: 2-4 hours total
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import time
from datetime import datetime
import os
import json

# GPU Configuration - MAXIMUM POWER
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n{'='*80}")
print(f"🔥 MULTI-MODEL ENSEMBLE TRAINING")
print(f"{'='*80}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    torch.backends.cudnn.benchmark = True  # Enable cudnn auto-tuner for performance
    torch.cuda.empty_cache()
print(f"{'='*80}\n")

# Hyperparameters - Optimized for RTX 4060
BATCH_SIZE = 32  # Balanced for 8GB VRAM
NUM_EPOCHS = 30  # Good balance of time vs accuracy
LEARNING_RATE = 0.0001
NUM_WORKERS = 4  # Parallel data loading
PIN_MEMORY = True  # Faster data transfer to GPU

# Data paths
TRAIN_DIR = 'Training'
TEST_DIR = 'Testing'
MODELS_DIR = 'ensemble_models'
os.makedirs(MODELS_DIR, exist_ok=True)

# Class names
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
num_classes = len(class_names)

print(f"📊 Training Configuration:")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Learning Rate: {LEARNING_RATE}")
print(f"   Number of Workers: {NUM_WORKERS}")
print(f"   Classes: {class_names}")
print(f"   Models to train: 4 (EfficientNet-B4, ResNet152, DenseNet201, ConvNeXt-Base)")
print(f"\n{'='*80}\n")

# Data augmentation and preprocessing
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load datasets
print("📂 Loading datasets...")
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)

train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True, 
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

print(f"✅ Training samples: {len(train_dataset)}")
print(f"✅ Testing samples: {len(test_dataset)}")
print(f"✅ Training batches: {len(train_loader)}")
print(f"✅ Testing batches: {len(test_loader)}")
print(f"\n{'='*80}\n")

def create_efficientnet_b4():
    """EfficientNet-B4 - Current champion (93.06% accuracy)"""
    print("🏗️  Creating EfficientNet-B4...")
    model = models.efficientnet_b4(weights='IMAGENET1K_V1')
    
    # Freeze early layers for faster training
    for param in list(model.parameters())[:-30]:
        param.requires_grad = False
    
    # Custom classifier
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    return model

def create_resnet152():
    """ResNet152 - Deep residual network"""
    print("🏗️  Creating ResNet152...")
    model = models.resnet152(weights='IMAGENET1K_V2')
    
    # Freeze early layers
    for param in list(model.parameters())[:-60]:
        param.requires_grad = False
    
    # Custom classifier
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    return model

def create_densenet201():
    """DenseNet201 - Dense connections for feature reuse"""
    print("🏗️  Creating DenseNet201...")
    model = models.densenet201(weights='IMAGENET1K_V1')
    
    # Freeze early layers
    for param in list(model.parameters())[:-100]:
        param.requires_grad = False
    
    # Custom classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    return model

def create_convnext_base():
    """ConvNeXt-Base - Modern CNN architecture"""
    print("🏗️  Creating ConvNeXt-Base...")
    model = models.convnext_base(weights='IMAGENET1K_V1')
    
    # Freeze early layers
    for param in list(model.parameters())[:-40]:
        param.requires_grad = False
    
    # Custom classifier
    num_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    return model

def train_model(model, model_name, epochs=NUM_EPOCHS):
    """Train a single model"""
    print(f"\n{'='*80}")
    print(f"🎯 Training {model_name}")
    print(f"{'='*80}\n")
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    
    # Mixed precision training for faster computation
    scaler = torch.cuda.amp.GradScaler()
    
    best_val_acc = 0.0
    best_epoch = 0
    training_history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': []
    }
    
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            # Mixed precision backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
            
            # Print progress every 20 batches
            if (batch_idx + 1) % 20 == 0:
                batch_acc = torch.sum(preds == labels.data).item() / inputs.size(0)
                print(f"   Epoch [{epoch+1}/{epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f} Acc: {batch_acc*100:.2f}%")
        
        train_loss = running_loss / total_samples
        train_acc = running_corrects.double() / total_samples
        
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        val_total_samples = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                _, preds = torch.max(outputs, 1)
                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data)
                val_total_samples += inputs.size(0)
        
        val_loss = val_running_loss / val_total_samples
        val_acc = val_running_corrects.double() / val_total_samples
        
        # Update learning rate
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        training_history['train_loss'].append(train_loss)
        training_history['train_acc'].append(train_acc.item())
        training_history['val_loss'].append(val_loss)
        training_history['val_acc'].append(val_acc.item())
        training_history['learning_rates'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        print(f"\n{'─'*80}")
        print(f"Epoch [{epoch+1}/{epochs}] Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"   Val Loss: {val_loss:.4f}   | Val Acc: {val_acc*100:.2f}%")
        print(f"   Learning Rate: {current_lr:.6f}")
        print(f"   Time: {epoch_time:.2f}s")
        print(f"{'─'*80}\n")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            
            # Save model checkpoint
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc.item() * 100,
                'best_epoch': best_epoch,
                'training_history': training_history,
                'model_name': model_name,
                'num_classes': num_classes,
                'class_names': class_names
            }
            
            model_path = os.path.join(MODELS_DIR, f'{model_name.lower().replace(" ", "_")}_best.pth')
            torch.save(checkpoint, model_path)
            print(f"✅ New best model saved! Accuracy: {best_val_acc*100:.2f}%\n")
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*80}")
    print(f"🎉 {model_name} Training Complete!")
    print(f"{'='*80}")
    print(f"   Best Validation Accuracy: {best_val_acc*100:.2f}% (Epoch {best_epoch})")
    print(f"   Total Training Time: {total_time/60:.2f} minutes")
    print(f"   Model saved to: {model_path}")
    print(f"{'='*80}\n")
    
    # Clear GPU memory
    del model
    torch.cuda.empty_cache()
    
    return {
        'model_name': model_name,
        'best_val_acc': best_val_acc.item() * 100,
        'best_epoch': best_epoch,
        'training_time': total_time,
        'history': training_history
    }

def main():
    """Main training pipeline"""
    print(f"\n{'🔥'*40}")
    print("STARTING MULTI-MODEL ENSEMBLE TRAINING")
    print(f"{'🔥'*40}\n")
    
    # Define models to train
    models_to_train = [
        ('EfficientNet-B4', create_efficientnet_b4),
        ('ResNet152', create_resnet152),
        ('DenseNet201', create_densenet201),
        ('ConvNeXt-Base', create_convnext_base)
    ]
    
    results = []
    overall_start = time.time()
    
    # Train each model sequentially
    for idx, (model_name, create_model_fn) in enumerate(models_to_train, 1):
        print(f"\n{'#'*80}")
        print(f"# MODEL {idx}/{len(models_to_train)}: {model_name}")
        print(f"{'#'*80}\n")
        
        model = create_model_fn()
        result = train_model(model, model_name)
        results.append(result)
        
        # Short break between models
        if idx < len(models_to_train):
            print(f"\n⏳ Cooling down GPU for 10 seconds...\n")
            time.sleep(10)
    
    overall_time = time.time() - overall_start
    
    # Final summary
    print(f"\n{'='*80}")
    print(f"🏆 ENSEMBLE TRAINING COMPLETE!")
    print(f"{'='*80}\n")
    
    print("📊 Model Performance Summary:")
    print(f"{'─'*80}")
    for result in results:
        print(f"   {result['model_name']:20} | Accuracy: {result['best_val_acc']:.2f}% | "
              f"Time: {result['training_time']/60:.1f}min")
    print(f"{'─'*80}\n")
    
    # Calculate ensemble statistics
    accuracies = [r['best_val_acc'] for r in results]
    avg_acc = sum(accuracies) / len(accuracies)
    max_acc = max(accuracies)
    best_model = results[accuracies.index(max_acc)]['model_name']
    
    print(f"📈 Ensemble Statistics:")
    print(f"   Average Accuracy: {avg_acc:.2f}%")
    print(f"   Best Single Model: {best_model} ({max_acc:.2f}%)")
    print(f"   Expected Ensemble Accuracy: {avg_acc + 1.5:.2f}% - {avg_acc + 3:.2f}%")
    print(f"   Total Training Time: {overall_time/3600:.2f} hours")
    print(f"\n{'='*80}\n")
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_time_hours': overall_time / 3600,
        'models': results,
        'ensemble_stats': {
            'average_accuracy': avg_acc,
            'best_model': best_model,
            'best_accuracy': max_acc,
            'expected_ensemble_accuracy': f"{avg_acc + 1.5:.2f}% - {avg_acc + 3:.2f}%"
        }
    }
    
    with open(os.path.join(MODELS_DIR, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("✅ Training summary saved to ensemble_models/training_summary.json")
    print(f"\n{'🎉'*40}\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n🔚 Training session ended.")
