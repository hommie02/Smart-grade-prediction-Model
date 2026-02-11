# 🛠️ Setup Guide - Smart Grade Prediction Model

Complete setup instructions for running the Student Performance Prediction System.

## 📋 Table of Contents
- [System Requirements](#system-requirements)
- [Installation Steps](#installation-steps)
- [Running the Application](#running-the-application)
- [Troubleshooting](#troubleshooting)
- [Configuration](#configuration)

## 💻 System Requirements

### Minimum Requirements
- **Operating System:** Windows 10/11, macOS 10.14+, or Linux
- **Python:** 3.8 or higher
- **RAM:** 4GB minimum (8GB recommended)
- **Disk Space:** 500MB free space
- **Browser:** Chrome, Firefox, Safari, or Edge (latest versions)

### Check Python Version
```bash
python --version
```
Should output: `Python 3.8.x` or higher

## 📦 Installation Steps

### Step 1: Clone the Repository
```bash
git clone https://github.com/hommie02/Smart-grade-prediction-Model.git
cd Smart-grade-prediction-Model
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- Flask (web framework)
- scikit-learn (machine learning)
- pandas (data processing)
- numpy (numerical computing)
- matplotlib & seaborn (visualization)
- And other required packages

### Step 4: Verify Installation
```bash
python -c "import flask, sklearn, pandas; print('All packages installed successfully!')"
```

## 🚀 Running the Application

### Option 1: Run Prediction Web App Only
```bash
python app.py
```
Then open your browser and go to: `http://localhost:5000`

### Option 2: Run Both Applications

**Terminal 1 - Prediction App:**
```bash
python app.py
```

**Terminal 2 - Analytics Dashboard:**
```bash
python dashboard.py
```

Access:
- Prediction App: `http://localhost:5000`
- Dashboard: `http://localhost:5001`

### Option 3: Run in Background (Linux/macOS)
```bash
nohup python app.py > app.log 2>&1 &
nohup python dashboard.py > dashboard.log 2>&1 &
```

## 🔧 Troubleshooting

### Issue: Port Already in Use
**Error:** `Address already in use`

**Solution:**
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS/Linux
lsof -ti:5000 | xargs kill -9
```

### Issue: Module Not Found
**Error:** `ModuleNotFoundError: No module named 'flask'`

**Solution:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Issue: Model File Not Found
**Error:** `FileNotFoundError: random_forest_model_fixed.joblib`

**Solution:**
Make sure you're in the correct directory:
```bash
ls -la  # Should show random_forest_model_fixed.joblib
```

### Issue: Permission Denied
**Error:** `PermissionError`

**Solution (Windows):**
Run Command Prompt as Administrator

**Solution (macOS/Linux):**
```bash
chmod +x app.py dashboard.py
```

### Issue: Slow Loading
**Solution:**
- Check your internet connection (for CDN resources)
- Clear browser cache
- Restart the application

## ⚙️ Configuration

### Change Port Numbers

**Edit app.py (line at bottom):**
```python
app.run(debug=True, host='0.0.0.0', port=5000)  # Change 5000 to your port
```

**Edit dashboard.py (line at bottom):**
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Change 5001 to your port
```

### Enable/Disable Debug Mode

**For Production:**
```python
app.run(debug=False, host='0.0.0.0', port=5000)
```

### Customize School Names

**Edit templates/index.html:**
Find the school dropdown and change names:
```html
<option value="GP">Your School Name 1</option>
<option value="MS">Your School Name 2</option>
```

## 🧪 Testing the Application

### Test Prediction with Sample Data

**Excellent Student (Should PASS):**
- G1: 18, G2: 19
- Study Time: > 10 hours
- Absences: 0
- Family Support: Yes

**Failing Student (Should FAIL):**
- G1: 3, G2: 4
- Study Time: < 2 hours
- Absences: 30+
- Family Support: No

## 📊 Model Information

### Model Files
- `random_forest_model_fixed.joblib` - Trained Random Forest model
- `feature_columns.joblib` - Feature column names for preprocessing
- `student-mat.csv` - Training dataset

### Model Performance
- **Accuracy:** 91.6% R² score
- **Pass/Fail Accuracy:** 92.9%
- **Average Error:** ±0.8 grade points

## 🔒 Security Notes

### For Production Deployment:
1. Set `debug=False` in app.py and dashboard.py
2. Use environment variables for sensitive data
3. Enable HTTPS
4. Add authentication if needed
5. Use a production WSGI server (gunicorn, waitress)

### Example Production Setup:
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## 📱 Accessing from Other Devices

### On Same Network:
1. Find your computer's IP address:
   - Windows: `ipconfig`
   - macOS/Linux: `ifconfig` or `ip addr`

2. Access from other devices:
   - `http://YOUR_IP:5000` (Prediction App)
   - `http://YOUR_IP:5001` (Dashboard)

### Firewall Settings:
Make sure ports 5000 and 5001 are allowed through your firewall.

## 🆘 Getting Help

If you encounter issues:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review error messages in the terminal
3. Open an issue on GitHub with:
   - Error message
   - Python version
   - Operating system
   - Steps to reproduce

## ✅ Verification Checklist

- [ ] Python 3.8+ installed
- [ ] All dependencies installed
- [ ] Model files present
- [ ] Application starts without errors
- [ ] Can access web interface
- [ ] Predictions working correctly
- [ ] Dashboard displays charts

---

**Need more help?** Open an issue on GitHub: https://github.com/hommie02/Smart-grade-prediction-Model/issues