# 🔄 Resume Training Guide

## ✅ Auto-Resume Feature Enabled!

Your federated learning now **automatically saves progress** and **resumes from where you stopped**.

---

## 🎯 How It Works

### **Automatic Checkpoint Saving:**
- ✅ **After EVERY round**: Saves `latest_checkpoint.pth` (for resume)
- ✅ **Every 5 rounds**: Saves `checkpoint_round_5.pth`, `checkpoint_round_10.pth`, etc. (for history)

### **Automatic Resume:**
- When you restart training, it **automatically detects** the latest checkpoint
- **Loads model state** from where you stopped
- **Continues training** from the next round

---

## 📝 Usage Examples

### **Example 1: Stop and Resume (Automatic)**

**Start Training:**
```powershell
cd c:\Users\dviya\Downloads\BrainTumor\backend
python federated/train_federated.py
```

**Output:**
```
🆕 STARTING FRESH TRAINING
Round 1/20 ✅
Round 2/20 ✅
Round 3/20 ✅
💾 Saved checkpoint: latest_checkpoint.pth
```

**Press Ctrl+C to stop**

**Restart Training (Same Command):**
```powershell
python federated/train_federated.py
```

**Output:**
```
🔄 RESUMING FROM CHECKPOINT
✅ Loaded checkpoint from round 3
📊 Previous accuracy: 82.50%
🚀 Resuming from round 4/20

Round 4/20 ✅
Round 5/20 ✅
...
```

---

### **Example 2: Disable Auto-Resume**

Edit `train_federated.py` - Line 36:
```python
'resume_from_checkpoint': False,  # Disable auto-resume
```

Then run:
```powershell
python federated/train_federated.py
```

**Output:**
```
🆕 STARTING FRESH TRAINING
Round 1/20 ✅
Round 2/20 ✅
...
```

---

### **Example 3: Resume from Specific Checkpoint**

Edit `train_federated.py` - Line 37:
```python
'checkpoint_path': 'federated_models/checkpoint_round_10.pth'
```

Then run:
```powershell
python federated/train_federated.py
```

**Output:**
```
🔄 RESUMING FROM CHECKPOINT
✅ Loaded checkpoint from round 10
🚀 Resuming from round 11/20
```

---

## 📁 Checkpoint Files

### **Location:**
```
backend/federated/federated_models/
├── latest_checkpoint.pth          # Auto-saved every round (for resume)
├── checkpoint_round_5.pth          # Saved at round 5
├── checkpoint_round_10.pth         # Saved at round 10
├── checkpoint_round_15.pth         # Saved at round 15
├── checkpoint_round_20.pth         # Saved at round 20
└── final_federated_model.pth       # Final model after completion
```

### **What's Saved:**
- ✅ Global model weights
- ✅ Current round number
- ✅ Training history (accuracy/loss per round)
- ✅ Registered clients
- ✅ Timestamp

---

## 🔧 Advanced Usage

### **1. Check Checkpoint Content:**

```python
import torch

checkpoint = torch.load('federated_models/latest_checkpoint.pth')
print(f"Round: {checkpoint['round']}")
print(f"Accuracy: {checkpoint['training_history']['global_accuracy'][-1]:.2f}%")
print(f"Clients: {checkpoint['registered_clients']}")
```

### **2. Manual Resume:**

```python
from federated.server import FederatedServer

# Create server
server = FederatedServer(...)

# Load checkpoint
checkpoint = server.load_checkpoint('federated_models/checkpoint_round_5.pth')

# Check what round we're at
print(f"Resuming from round {checkpoint['round']}")

# Continue training from round 6
for round_num in range(checkpoint['round'] + 1, 20):
    # ... training code ...
```

### **3. Delete Checkpoints (Start Fresh):**

```powershell
# Delete all checkpoints
Remove-Item backend\federated\federated_models\*.pth

# Or delete just the latest
Remove-Item backend\federated\federated_models\latest_checkpoint.pth
```

---

## ⚠️ Important Notes

### **When Resume Works:**
✅ Same number of clients (3 hospitals)  
✅ Same model architecture (EfficientNet-B4)  
✅ Same data split (IID/Non-IID mode)  

### **When Resume Fails:**
❌ Changed number of hospitals (e.g., 3 → 5)  
❌ Changed model architecture  
❌ Deleted/moved training data  
❌ Changed aggregation strategy  

**Solution:** Delete checkpoint and start fresh:
```powershell
Remove-Item backend\federated\federated_models\latest_checkpoint.pth
python federated/train_federated.py
```

---

## 🎯 Best Practices

### **1. Regular Backups:**
```powershell
# Backup checkpoints
Copy-Item backend\federated\federated_models\*.pth backup\
```

### **2. Monitor Progress:**
```python
# Check training history
import json
with open('federated_models/training_history.json', 'r') as f:
    history = json.load(f)
    print(f"Rounds completed: {len(history['rounds'])}")
    print(f"Best accuracy: {max(history['global_accuracy']):.2f}%")
```

### **3. Long Training Sessions:**
```powershell
# Run in background (Windows)
Start-Process python -ArgumentList "federated/train_federated.py" -NoNewWindow

# Or use screen/tmux on Linux
screen -S federated_training
python federated/train_federated.py
# Ctrl+A, D to detach
```

---

## 🚀 Quick Commands

### **Start/Resume Training:**
```powershell
cd c:\Users\dviya\Downloads\BrainTumor\backend
python federated/train_federated.py
```

### **Start Fresh (Ignore Checkpoints):**
```powershell
# Delete latest checkpoint
Remove-Item federated\federated_models\latest_checkpoint.pth -ErrorAction SilentlyContinue
python federated/train_federated.py
```

### **Resume from Round 10:**
```powershell
# Copy checkpoint_round_10 to latest
Copy-Item federated\federated_models\checkpoint_round_10.pth federated\federated_models\latest_checkpoint.pth
python federated/train_federated.py
```

---

## 📊 Example Workflow

**Day 1:**
```powershell
# Start training (Rounds 1-8 complete before you stop)
python federated/train_federated.py
# Press Ctrl+C after round 8
```

**Day 2:**
```powershell
# Auto-resumes from round 9
python federated/train_federated.py
# Completes rounds 9-20
```

**Result:**
```
✅ Training completed across 2 sessions
✅ All 20 rounds finished
✅ Model saved as final_federated_model.pth
```

---

## 💡 Pro Tips

1. **Save Checkpoints Externally:**
   ```powershell
   # Copy to external drive
   Copy-Item federated\federated_models\*.pth E:\backup\
   ```

2. **Resume on Different Machine:**
   ```powershell
   # Copy checkpoint to new machine
   # Place in: backend/federated/federated_models/
   python federated/train_federated.py
   ```

3. **Experiment with Different Strategies:**
   ```python
   # Train rounds 1-10 with FedAvg
   CONFIG['aggregation_strategy'] = 'fedavg'
   # ... run training ...
   
   # Resume rounds 11-20 with FedProx
   CONFIG['aggregation_strategy'] = 'fedprox'
   # ... resume training ...
   ```

---

## 🎉 Summary

✅ **Auto-saves** every round to `latest_checkpoint.pth`  
✅ **Auto-resumes** when you restart training  
✅ **Keeps history** with checkpoint_round_N.pth files  
✅ **Safe to stop** anytime with Ctrl+C  
✅ **No data loss** - training continues seamlessly  

**You can now stop and resume training anytime without losing progress!** 🚀
