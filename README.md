# 🧠 Supreme Brain Tumor Detection System# Brain Tumor Detection using Deep Learning with GPU



AI-powered brain tumor detection system achieving **99.39% accuracy** using ensemble deep learning with explainable AI (XAI) visualization.This project implements a brain tumor classification system using deep learning with GPU acceleration. It can classify brain MRI images into 4 categories: Glioma, Meningioma, No Tumor, and Pituitary tumor.

C:\Users\dviya\Downloads\BrainTumor\backend



[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)## 🚀 Features

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

[![React](https://img.shields.io/badge/React-19.1.1-61DAFB.svg)](https://reactjs.org/)- **GPU Acceleration**: Optimized for NVIDIA GPUs with CUDA support

[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)- **Multiple Model Architectures**: EfficientNetB3, ResNet50, VGG16, and Custom CNN

[![Accuracy](https://img.shields.io/badge/Accuracy-99.39%25-brightgreen.svg)](/)- **Data Augmentation**: Advanced image augmentation for better generalization

- **Web Interface**: Flask-based web app for easy predictions

## 🎯 Key Features- **Comprehensive Evaluation**: Detailed metrics and visualizations

- **Transfer Learning**: Pre-trained models with fine-tuning capabilities

### 🔬 Advanced AI Detection

- **Ensemble Learning**: 4 state-of-the-art models working together## 📁 Project Structure

- **99.39% Accuracy**: Highest precision brain tumor classification

- **4 Tumor Types**: Glioma, Meningioma, Pituitary, No Tumor```

- **Real-time Analysis**: 2-3 seconds per scanBrainTumor/

├── Training/

### 🎨 Explainable AI (XAI)│   ├── glioma/

- **6 Visualization Methods**: Complete transparency in AI decisions│   ├── meningioma/

  - Grad-CAM, Grad-CAM++, Score-CAM│   ├── notumor/

  - Eigen-CAM, Layer-CAM, XGrad-CAM│   └── pituitary/

- **Side-by-side Comparison**: Analyze all methods simultaneously├── Testing/

- **Clinical Insights**: Understand what the AI "sees"│   ├── glioma/

│   ├── meningioma/

### 💼 Clinical-Ready Features│   ├── notumor/

- **Single Image Analysis**: Quick diagnostic support│   └── pituitary/

- **Batch Processing**: Analyze multiple scans efficiently├── templates/

- **AI Medical Reports**: Gemini 2.0 Flash powered clinical documentation│   └── index.html

- **PDF Export**: Professional medical reports├── brain_tumor_classifier.py    # Main classifier class

- **Analytics Dashboard**: Track performance and trends├── train_model.py              # Training examples and utilities

├── app.py                      # Flask web application

### 🏆 Ensemble System├── requirements.txt            # Python dependencies

- **EfficientNet-B4**: 92.45% baseline accuracy└── README.md

- **ResNet152**: 98.70% deep residual learning```

- **DenseNet201**: 99.16% dense connections

- **ConvNeXt-Base**: 99.24% modern architecture## 🛠️ Installation

- **Combined**: 99.39% supreme accuracy

1. **Clone or download the project files**

## 📁 Project Structure

2. **Install Python dependencies:**

``````bash

BrainTumor/pip install -r requirements.txt

├── backend/                # Python Flask API```

│   ├── api/               # API routes

│   ├── models/            # Trained AI models3. **For GPU support (recommended):**

│   ├── services/          # Business logic   - Install CUDA 11.8 and cuDNN 8.6

│   ├── config/            # Configuration   - Verify GPU setup:

│   ├── data/              # Uploads & reports   ```python

│   ├── scripts/           # Training scripts   import tensorflow as tf

│   ├── tests/             # Unit tests   print("GPU Available:", tf.config.list_physical_devices('GPU'))

│   └── app.py            # Main application   ```

├── brain-tumor-frontend/   # React frontend

│   ├── src/## 🏋️ Training the Model

│   │   ├── pages/        # Page components

│   │   ├── components/   # Reusable components### Option 1: Quick Training (for testing)

│   │   └── utils/        # Utilities```bash

│   └── package.jsonpython train_model.py

├── Training/              # Training dataset# Choose option 1 for quick 5-epoch training

│   ├── glioma/           # 1321 images```

│   ├── meningioma/       # 1339 images

│   ├── notumor/          # 1595 images### Option 2: Full Training (for production)

│   └── pituitary/        # 1457 images```bash

├── Testing/               # Testing datasetpython train_model.py

│   ├── glioma/           # 300 images# Choose option 2 for complete training with fine-tuning

│   ├── meningioma/       # 306 images```

│   ├── notumor/          # 405 images

│   └── pituitary/        # 300 images### Option 3: Custom Training

├── docs/                  # Documentation```python

├── scripts/               # Automation scriptsfrom brain_tumor_classifier import BrainTumorClassifier

└── archive/               # Legacy code

# Initialize classifier

```classifier = BrainTumorClassifier(

    dataset_path=r"c:\Users\dviya\Downloads\BrainTumor",

## 🚀 Quick Start    img_size=(224, 224),

    batch_size=16

### Prerequisites)

- Python 3.11+

- Node.js 18+# Create data generators

- CUDA-capable GPU (8GB+ VRAM recommended)train_gen, val_gen, test_gen = classifier.create_data_generators()

- MongoDB Atlas account

- Google Gemini API key# Create and train model

model = classifier.create_cnn_model(model_type='efficientnet')

### 1. Backend Setupclassifier.compile_model(learning_rate=0.001)

history = classifier.train_model(train_gen, val_gen, epochs=50)

```bash

cd backend# Evaluate and save

pip install -r requirements.txtreport, cm, _, _, _ = classifier.evaluate_model(test_gen)

cp config/.env.example config/.envclassifier.save_model('my_brain_tumor_model.h5')

# Edit config/.env with your credentials```

python app.py

```## 🌐 Running the Web Application



Backend runs on: `http://localhost:5000`1. **Train a model first** (see training section above)



### 2. Frontend Setup2. **Start the Flask server:**

```bash

```bashpython app.py

cd brain-tumor-frontend```

npm install

npm run dev3. **Open your browser** and go to: `http://localhost:5000`

```

4. **Upload a brain MRI image** and get instant predictions!

Frontend runs on: `http://localhost:5173`

## 📊 Model Architectures

### 3. Access the Application

### 1. EfficientNetB3 (Recommended)

Open browser: `http://localhost:5173`- **Best performance** with optimal efficiency

- Pre-trained on ImageNet

## 🎮 Usage- Fine-tuning capability

- Mixed precision training

### Single Image Analysis

1. Navigate to **Single Analysis** page### 2. ResNet50

2. Upload brain MRI scan (PNG/JPG)- Deep residual learning

3. Choose model (Single or Ensemble)- Excellent for medical imaging

4. View prediction with Grad-CAM visualization- Skip connections prevent vanishing gradients

5. Generate AI medical report (optional)

### 3. VGG16

### Batch Processing- Simple and reliable architecture

1. Navigate to **Batch Analysis** page- Good baseline performance

2. Upload multiple MRI scans- Easy to understand and modify

3. Choose model type

4. View batch results with statistics### 4. Custom CNN

5. Generate PDF report- Lightweight custom architecture

- Fast training and inference

### XAI Comparison- Good for resource-constrained environments

1. Navigate to **XAI Comparison** page

2. Upload MRI scan## 🎯 Performance Optimization

3. Toggle Ensemble mode (optional)

4. Compare all 6 XAI visualization methods### GPU Configuration

```python

### Analytics Dashboard# The classifier automatically sets up:

1. Navigate to **Analytics** page- Memory growth for efficient GPU usage

2. View prediction history- Mixed precision (float16) for faster training

3. Analyze trends and statistics- Optimal batch sizes for your GPU memory

4. Export data```



## 📊 Dataset### Training Optimizations

- **Data Augmentation**: Rotation, shifting, zoom, brightness

**Total Images: 7,023**- **Callbacks**: Early stopping, learning rate reduction, model checkpointing

- Training: 5,712 images- **Transfer Learning**: Pre-trained weights + fine-tuning

- Testing: 1,311 images- **Batch Normalization**: Stable and faster convergence



**Distribution:**## 📈 Evaluation Metrics

- Glioma: 1,621 images (23%)

- Meningioma: 1,645 images (23.4%)The system provides comprehensive evaluation:

- No Tumor: 2,000 images (28.5%)

- Pituitary: 1,757 images (25.1%)- **Accuracy**: Overall and per-class accuracy

- **Precision & Recall**: For each tumor type

## 🏗️ Technology Stack- **Confusion Matrix**: Visual performance analysis

- **Training History**: Loss and accuracy curves

### Backend- **Confidence Scores**: Prediction certainty

- **Framework**: Flask 3.0+

- **Deep Learning**: PyTorch 2.0+## 🔮 Making Predictions

- **XAI**: pytorch-grad-cam

- **Database**: MongoDB Atlas### Web Interface

- **AI API**: Google Gemini 2.0 Flash1. Upload image through the web interface

- **Image Processing**: Pillow, OpenCV, NumPy2. Get instant predictions with confidence scores

- **PDF**: ReportLab3. View probability distribution for all classes



### Frontend### Programmatic API

- **Framework**: React 19.1.1```python

- **Build Tool**: Vite 6.0# Load trained model

- **Routing**: React Router 7.0classifier = BrainTumorClassifier(dataset_path)

- **HTTP**: Axiosclassifier.load_model('brain_tumor_final_model.h5')

- **Styling**: Tailwind CSS

- **Icons**: Lucide React# Predict single image

result = classifier.predict_single_image('path/to/image.jpg')

## 🔬 Model Performanceprint(f"Predicted: {result['class']}")

print(f"Confidence: {result['confidence']:.2f}")

| Model | Accuracy | Parameters | Speed |```

|-------|----------|------------|-------|

| EfficientNet-B4 | 92.45% | 19.9M | 1.8s |### REST API

| ResNet152 | 98.70% | 60.2M | 2.1s |```bash

| DenseNet201 | 99.16% | 20.0M | 2.2s |# Send POST request to /api/predict with image file

| ConvNeXt-Base | 99.24% | 88.6M | 2.4s |curl -X POST -F "image=@brain_scan.jpg" http://localhost:5000/api/predict

| **Ensemble** | **99.39%** | **188.7M** | **2.3s** |```



## 📈 Performance Metrics## 🧠 Tumor Types



- **Precision**: 99.2%### Glioma

- **Recall**: 99.1%- Originates in glial cells

- **F1-Score**: 99.15%- Can be low-grade or high-grade

- **Processing Time**: 2.3s average- Most common primary brain tumor

- **Batch Throughput**: ~25 images/minute

### Meningioma

## 🛡️ Security & Privacy- Arises from meninges (brain coverings)

- Usually benign

- ✅ Secure MongoDB connection- Slow-growing

- ✅ Environment variable protection

- ✅ CORS configuration### No Tumor

- ✅ Input validation- Normal brain tissue

- ✅ File type restrictions- No abnormal growth detected

- ✅ No patient data persistence (optional)- Healthy brain scan



## 📝 API Documentation### Pituitary

- Forms in pituitary gland

See [Backend README](backend/README.md) for complete API documentation.- Can affect hormone production

- Usually benign but may require treatment

### Quick Reference

## ⚙️ Configuration Options

**Prediction:**

- `POST /api/predict` - Single image### Image Processing

- `POST /api/batch-predict` - Multiple images```python

- `POST /api/ensemble-predict` - Ensemble modeimg_size = (224, 224)  # Input image dimensions

batch_size = 16        # Training batch size

**XAI:**```

- `POST /api/compare-xai` - Compare methods

- `POST /api/ensemble-xai` - Ensemble XAI### Training Parameters

```python

**Reports:**learning_rate = 0.001   # Initial learning rate

- `POST /api/generate-ai-report` - AI reportepochs = 50            # Training epochs

- `POST /api/generate-pdf` - PDF exportpatience = 15          # Early stopping patience

```

## 🔄 Development

### Data Augmentation

### Training Models```python

rotation_range = 20         # Random rotation

```bashwidth_shift_range = 0.2     # Horizontal shift

cd backend/scriptsheight_shift_range = 0.2    # Vertical shift

python supreme_trainer.py           # Train main modelzoom_range = 0.2           # Random zoom

python train_ensemble_models.py     # Train ensemblehorizontal_flip = True      # Random horizontal flip

``````



### Running Tests## 🐛 Troubleshooting



```bash### Common Issues

cd backend/tests

python test_ai_report_api.py1. **GPU Not Detected**

python test_gemini.py   ```bash

```   # Check CUDA installation

   nvidia-smi

## 📚 Documentation   # Verify TensorFlow GPU support

   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

- [Backend Documentation](backend/README.md)   ```

- [Implementation Summary](docs/IMPLEMENTATION_SUMMARY.md)

- [Analytics Setup](docs/SETUP_ANALYTICS.md)2. **Out of Memory Error**

- [Ensemble Integration](docs/ENSEMBLE_INTEGRATION.md)   ```python

   # Reduce batch size

## 🤝 Contributing   classifier = BrainTumorClassifier(batch_size=8)

   # Or reduce image size

This is a proprietary project. Please contact the development team for contribution guidelines.   classifier = BrainTumorClassifier(img_size=(128, 128))

   ```

## 📄 License

3. **Model Not Loading**

Proprietary - All Rights Reserved   ```bash

   # Check if model file exists

## 👨‍💻 Authors   ls *.h5

   # Train a new model if needed

Brain Tumor Detection Development Team   python train_model.py

   ```

## 🆘 Support

4. **Web App Not Starting**

For support, please contact the development team or open an issue.   ```bash

   # Check if Flask is installed

## 🙏 Acknowledgments   pip install flask flask-cors

   # Ensure model is trained

- PyTorch team for the deep learning framework   python train_model.py

- pytorch-grad-cam for XAI implementations   ```

- Google for Gemini AI API

- Medical imaging community for datasets and research## 📚 Technical Details



---### Dependencies

- **TensorFlow 2.12+**: Deep learning framework

**Built with ❤️ for better brain tumor detection**- **Keras**: High-level neural network API

- **NumPy**: Numerical computing
- **Pillow**: Image processing
- **OpenCV**: Computer vision operations
- **Matplotlib/Seaborn**: Visualization
- **Flask**: Web framework
- **Scikit-learn**: Machine learning utilities

### System Requirements
- **Python 3.8+**
- **NVIDIA GPU** (recommended): GTX 1060+ or RTX series
- **RAM**: 8GB+ (16GB+ recommended)
- **Storage**: 5GB+ free space
- **CUDA**: 11.8+ with cuDNN 8.6+

## 🚀 Advanced Usage

### Ensemble Predictions
```python
# Train multiple models and combine predictions
models = ['efficientnet', 'resnet50', 'custom']
ensemble_predictions = []

for model_type in models:
    classifier = BrainTumorClassifier(dataset_path)
    classifier.load_model(f'brain_tumor_{model_type}_final.h5')
    pred = classifier.predict_single_image('test_image.jpg')
    ensemble_predictions.append(pred)

# Combine predictions (averaging)
final_prediction = average_predictions(ensemble_predictions)
```

### Custom Callbacks
```python
# Add custom training callbacks
from tensorflow.keras.callbacks import TensorBoard, CSVLogger

custom_callbacks = [
    TensorBoard(log_dir='./logs'),
    CSVLogger('training_log.csv'),
    # ... other callbacks
]

history = classifier.train_model(
    train_gen, val_gen, 
    epochs=50,
    custom_callbacks=custom_callbacks
)
```

### Hyperparameter Tuning
```python
# Grid search for best parameters
learning_rates = [0.001, 0.0001, 0.00001]
batch_sizes = [8, 16, 32]

best_accuracy = 0
best_params = {}

for lr in learning_rates:
    for batch in batch_sizes:
        # Train model with these parameters
        # Evaluate and keep track of best performance
        pass
```

## 📄 License

This project is for educational and research purposes. Please ensure you have proper permissions to use medical imaging data.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the code comments
3. Create an issue with detailed description

---

**⚠️ Medical Disclaimer**: This tool is for educational and research purposes only. It should not be used for actual medical diagnosis. Always consult qualified medical professionals for medical advice.