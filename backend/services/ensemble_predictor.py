"""
🔥 ENSEMBLE PREDICTION ENGINE 🔥
Load and combine 4 trained models for superior accuracy
Target: 98-100% ensemble accuracy
Models: EfficientNet-B4 (92.45%), ResNet152 (98.70%), DenseNet201 (99.16%), ConvNeXt-Base (99.24%)
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os

class EnsemblePredictor:
    """Ensemble model combining 4 trained architectures with weighted voting"""
    
    def __init__(self, models_dir='ensemble_models', device=None):
        self.models_dir = models_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.num_classes = len(self.class_names)
        
        # Model weights based on actual validation accuracy
        self.model_weights = {
            'efficientnet-b4': 0.9245,
            'resnet152': 0.9870,
            'densenet201': 0.9916,
            'convnext-base': 0.9924
        }
        
        # Normalize weights to sum to 1
        total_weight = sum(self.model_weights.values())
        self.model_weights = {k: v/total_weight for k, v in self.model_weights.items()}
        
        self.models = {}
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        print(f"\n{'='*80}")
        print("🔥 ENSEMBLE PREDICTOR INITIALIZATION")
        print(f"{'='*80}")
        print(f"Device: {self.device}")
        print(f"Models directory: {self.models_dir}")
        print(f"\n📊 Model Weights (based on validation accuracy):")
        for name, weight in self.model_weights.items():
            print(f"   {name:20} : {weight:.4f} ({weight*100:.2f}%)")
        print(f"{'='*80}\n")
    
    def create_efficientnet_b4(self):
        """Create EfficientNet-B4 architecture"""
        model = models.efficientnet_b4(weights=None)
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def create_resnet152(self):
        """Create ResNet152 architecture"""
        model = models.resnet152(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def create_densenet201(self):
        """Create DenseNet201 architecture"""
        model = models.densenet201(weights=None)
        num_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def create_convnext_base(self):
        """Create ConvNeXt-Base architecture"""
        model = models.convnext_base(weights=None)
        num_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def load_model(self, model_name, create_model_fn):
        """Load a single model from checkpoint"""
        model_path = os.path.join(self.models_dir, f'{model_name}_best.pth')
        
        if not os.path.exists(model_path):
            print(f"⚠️  Model not found: {model_path}")
            return None
        
        print(f"📂 Loading {model_name}...")
        
        # Create model architecture
        model = create_model_fn()
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model = model.to(self.device)
        model.eval()
        
        accuracy = checkpoint.get('best_val_acc', 0)
        print(f"✅ {model_name} loaded! Validation Accuracy: {accuracy:.2f}%")
        
        return model
    
    def load_all_models(self):
        """Load all ensemble models"""
        print("🔄 Loading all ensemble models...\n")
        
        model_configs = [
            ('efficientnet-b4', self.create_efficientnet_b4),
            ('resnet152', self.create_resnet152),
            ('densenet201', self.create_densenet201),
            ('convnext-base', self.create_convnext_base)
        ]
        
        for model_name, create_fn in model_configs:
            model = self.load_model(model_name, create_fn)
            if model is not None:
                self.models[model_name] = model
        
        print(f"\n✅ Loaded {len(self.models)}/4 models successfully!")
        
        if len(self.models) == 0:
            raise ValueError("No models loaded! Check if model files exist in ensemble_models/")
        
        return len(self.models)
    
    def predict(self, image):
        """Ensemble prediction with weighted average"""
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Preprocess
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get weighted predictions from all models
        ensemble_probs = torch.zeros(1, self.num_classes).to(self.device)
        individual_predictions = {}
        
        with torch.no_grad():
            for model_name, model in self.models.items():
                outputs = model(image_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                
                # Store individual prediction
                individual_predictions[model_name] = probs.cpu().numpy()[0]
                
                # Add weighted prediction
                weight = self.model_weights.get(model_name, 1.0 / len(self.models))
                ensemble_probs += probs * weight
        
        # Get final ensemble prediction
        predicted_idx = torch.argmax(ensemble_probs, dim=1).item()
        confidence = ensemble_probs[0][predicted_idx].item()
        predicted_class = self.class_names[predicted_idx]
        
        # Convert probabilities to dict
        probs_dict = {
            self.class_names[i]: float(ensemble_probs[0][i].cpu().numpy())
            for i in range(self.num_classes)
        }
        
        return predicted_class, confidence, probs_dict, individual_predictions


if __name__ == '__main__':
    # Test ensemble predictor
    print("\n🧪 Testing Ensemble Predictor...\n")
    
    predictor = EnsemblePredictor()
    num_loaded = predictor.load_all_models()
    
    print(f"\n{'='*80}")
    print("✅ Ensemble Predictor Ready!")
    print(f"{'='*80}")
    print(f"Models loaded: {num_loaded}/4")
    print(f"Device: {predictor.device}")
    print(f"Classes: {predictor.class_names}")
    print(f"{'='*80}\n")
    
    # Test with a sample image if available
    test_image_path = "Testing/glioma/Te-gl_0000.jpg"
    if os.path.exists(test_image_path):
        print(f"🧪 Testing with sample image: {test_image_path}\n")
        predicted_class, confidence, probs, individual = predictor.predict(test_image_path)
        
        print("📊 ENSEMBLE PREDICTION:")
        print(f"   Class: {predicted_class}")
        print(f"   Confidence: {confidence*100:.2f}%")
        print(f"\n   Probabilities:")
        for cls, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            print(f"      {cls:15} : {prob*100:.2f}%")
        
        print(f"\n📋 INDIVIDUAL MODEL PREDICTIONS:")
        for model_name, model_probs in individual.items():
            pred_idx = np.argmax(model_probs)
            pred_class = predictor.class_names[pred_idx]
            pred_conf = model_probs[pred_idx]
            print(f"   {model_name:20} : {pred_class:15} ({pred_conf*100:.2f}%)")
        print()
    else:
        print(f"⚠️  Test image not found: {test_image_path}")
        print("Ensemble predictor is ready for use!")
