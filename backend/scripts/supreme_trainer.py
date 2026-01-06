"""
🔥 SUPREME LEVEL MODEL TRAINER 🔥
Enhanced training with better data augmentation and regularization
For maximum accuracy and generalization on real-world MRI images
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import time
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

# 🎯 SUPREME LEVEL GPU CONFIGURATION
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Training Device: {device}")
if torch.cuda.is_available():
    print(f"💎 GPU: {torch.cuda.get_device_name(0)}")
    print(f"⚡ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    torch.backends.cudnn.benchmark = True
    print("🚀 CUDNN Benchmark Mode: ENABLED")

class SupremeBrainTumorDataset(Dataset):
    """Enhanced Dataset with Albumentations for better augmentation"""
    
    def __init__(self, root_dir, transform=None, is_train=True):
        self.root_dir = root_dir
        self.is_train = is_train
        self.classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.images = []
        self.labels = []
        
        for class_name in self.classes:
            class_path = os.path.join(root_dir, class_name)
            if os.path.exists(class_path):
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.images.append(os.path.join(class_path, img_name))
                        self.labels.append(self.class_to_idx[class_name])
        
        print(f"📊 Loaded {len(self.images)} images from {root_dir}")
        
        # Enhanced augmentation with Albumentations
        if is_train:
            self.transform = A.Compose([
                A.Resize(256, 256),
                A.RandomCrop(224, 224),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=30, p=0.7),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.7),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=1),
                    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1),
                ], p=0.5),
                A.OneOf([
                    A.OpticalDistortion(distort_limit=0.5, p=1),
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=1),
                    A.ElasticTransform(alpha=1, sigma=50, p=1),
                ], p=0.3),
                A.CLAHE(clip_limit=2.0, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label

def create_supreme_model(num_classes=4, model_type='efficientnet_b4'):
    """
    🔥 Create SUPREME LEVEL Model
    Using EfficientNet-B4 for better accuracy
    """
    print(f"🎯 Creating SUPREME LEVEL {model_type.upper()} Model...")
    
    if model_type == 'efficientnet_b4':
        model = models.efficientnet_b4(weights='IMAGENET1K_V1')
        num_features = model.classifier[1].in_features
        
        # Unfreeze more layers for better learning
        for param in list(model.parameters())[:-30]:
            param.requires_grad = False
        
        # Enhanced classifier with more capacity
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(p=0.4),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )
    
    model = model.to(device)
    print(f"✅ Model moved to {device}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Total Parameters: {total_params:,}")
    print(f"🔥 Trainable Parameters: {trainable_params:,}")
    
    return model

def train_epoch(model, dataloader, criterion, optimizer, scaler, epoch, scheduler=None):
    """Train one epoch with enhanced techniques"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f'🔥 Epoch {epoch} [TRAINING]')
    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%',
            'GPU': f'{torch.cuda.memory_allocated()/1024**3:.1f}GB'
        })
        
        if scheduler and isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, epoch):
    """Validate one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'💎 Epoch {epoch} [VALIDATION]')
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def train_supreme_model(train_dir, test_dir, epochs=40, batch_size=24, learning_rate=0.001):
    """
    🔥 SUPREME LEVEL TRAINING FUNCTION 🔥
    Enhanced with better techniques for maximum accuracy
    """
    print("="*80)
    print("🔥🔥🔥 SUPREME LEVEL GPU TRAINING INITIATED 🔥🔥🔥")
    print("="*80)
    
    start_time = time.time()
    
    # Create datasets
    print("\n📂 Loading Datasets with Enhanced Augmentation...")
    train_dataset = SupremeBrainTumorDataset(train_dir, is_train=True)
    test_dataset = SupremeBrainTumorDataset(test_dir, is_train=False)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True
    )
    
    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Testing samples: {len(test_dataset)}")
    print(f"✅ Batch size: {batch_size}")
    print(f"✅ Number of epochs: {epochs}")
    
    # Create model
    model = create_supreme_model(num_classes=4, model_type='efficientnet_b4')
    
    # Enhanced loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # OneCycleLR scheduler for better convergence
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda')
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_acc = 0.0
    patience = 0
    max_patience = 10
    
    print("\n" + "="*80)
    print("🚀 STARTING SUPREME LEVEL TRAINING 🚀")
    print("="*80 + "\n")
    
    for epoch in range(1, epochs + 1):
        print(f"\n{'='*80}")
        print(f"📍 EPOCH {epoch}/{epochs}")
        print(f"{'='*80}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, epoch, scheduler)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, test_loader, criterion, epoch)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"\n📊 EPOCH {epoch} SUMMARY:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"   Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'history': history,
                'model_type': 'efficientnet_b4'
            }, 'supreme_brain_tumor_model.pth')
            print(f"   🌟 NEW BEST MODEL SAVED! Accuracy: {best_acc:.2f}%")
        else:
            patience += 1
            if patience >= max_patience:
                print(f"\n⚠️  Early stopping triggered after {epoch} epochs")
                break
    
    total_time = time.time() - start_time
    print("\n" + "="*80)
    print("🎉🎉🎉 TRAINING COMPLETE! 🎉🎉🎉")
    print("="*80)
    print(f"⏱️  Total Training Time: {total_time/60:.2f} minutes")
    print(f"🏆 Best Validation Accuracy: {best_acc:.2f}%")
    print(f"💾 Model saved as: supreme_brain_tumor_model.pth")
    print("="*80)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate on test set
    evaluate_model(model, test_loader, test_dataset.classes)
    
    return model, history

def plot_training_history(history):
    """Plot training and validation metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('SUPREME Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('SUPREME Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('supreme_training_history.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Training history saved as: supreme_training_history.png")
    plt.close()

def evaluate_model(model, test_loader, class_names):
    """Evaluate model and show detailed metrics"""
    print("\n" + "="*80)
    print("🎯 EVALUATING SUPREME MODEL ON TEST SET")
    print("="*80)
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Evaluating'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    print("\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('SUPREME Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('supreme_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"📊 Confusion matrix saved as: supreme_confusion_matrix.png")
    plt.close()

if __name__ == "__main__":
    print("\n" + "🔥"*40)
    print("SUPREME LEVEL BRAIN TUMOR DETECTION - GOD TIER TRAINING")
    print("Powered by RTX 4060 8GB + PyTorch CUDA + EfficientNet-B4")
    print("🔥"*40 + "\n")
    
    if not torch.cuda.is_available():
        print("⚠️  WARNING: CUDA not available!")
        exit()
    
    train_dir = "Training"
    test_dir = "Testing"

if __name__ == '__main__':
    EPOCHS = 40
    BATCH_SIZE = 24
    LEARNING_RATE = 0.001
    
    print(f"\n⚙️  SUPREME CONFIGURATION:")
    print(f"   Model: EfficientNet-B4 (Larger & More Powerful)")
    print(f"   Training Directory: {train_dir}")
    print(f"   Testing Directory: {test_dir}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Learning Rate: {LEARNING_RATE}")
    print(f"   Enhanced Augmentation: ✅")
    print(f"   Label Smoothing: ✅")
    print(f"   Gradient Clipping: ✅")
    print(f"   Early Stopping: ✅")
    
    model, history = train_supreme_model(
        train_dir=train_dir,
        test_dir=test_dir,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )
    
    print("\n✅ SUPREME LEVEL TRAINING COMPLETE! 🎉")
