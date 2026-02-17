# 📖 Quick Reference Guide

## 🚀 Quick Start Commands

```bash
# Start prediction app
python app.py

# Start dashboard
python dashboard.py

# Test model
python quick_test_model.py

# Install dependencies
pip install -r requirements.txt
```

## 🌐 URLs

- **Prediction App:** http://localhost:5000
- **Dashboard:** http://localhost:5001

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Accuracy (R²) | 91.6% |
| Pass/Fail Accuracy | 92.9% |
| Average Error | ±0.8 points |
| Confidence | Very High |

## 🎯 Prediction Thresholds

- **< 9/20:** ❌ FAIL
- **9-12/20:** ⚠️ BARELY PASS
- **12-16/20:** ✅ GOOD PASS
- **> 16/20:** 🏆 EXCELLENT

## 📝 Required Input Fields

### Minimum Required:
- School, Gender, Age
- G1, G2 (grades)
- Study time, Absences
- Family support

### Optional (have defaults):
- Parent jobs, Guardian
- Activities, Nursery
- Romantic relationship

## 🔧 Common Commands

### Git Commands
```bash
git add .
git commit -m "message"
git push origin main
```

### Python Commands
```bash
# Check Python version
python --version

# Create virtual environment
python -m venv venv

# Activate venv (Windows)
venv\Scripts\activate

# Activate venv (Mac/Linux)
source venv/bin/activate
```

## 🐛 Troubleshooting

### Port in use:
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Mac/Linux
lsof -ti:5000 | xargs kill -9
```

### Module not found:
```bash
pip install -r requirements.txt
```

### Model not loading:
- Check file exists: `ls *.joblib`
- Verify in correct directory

## 📁 Important Files

- `app.py` - Main application
- `dashboard.py` - Analytics
- `random_forest_model_fixed.joblib` - Model
- `feature_columns.joblib` - Features
- `student-mat.csv` - Training data
- `templates/index.html` - UI
- `requirements.txt` - Dependencies

## 🎨 Customization Quick Tips

### Change school names:
Edit `templates/index.html` line ~50

### Change pass/fail threshold:
Edit `app.py` line ~70

### Change colors:
Edit `templates/index.html` CSS section

### Change port:
Edit `app.py` last line: `port=5000`

## 📊 Feature Importance (Top 5)

1. **G2** - 78.8% (Second period grade)
2. **Absences** - 12.7% (School absences)
3. **Age** - 0.8% (Student age)
4. **G1** - 0.6% (First period grade)
5. **Family Relationship** - 0.5%

## 🧪 Test Cases

### Excellent Student:
- G1: 18, G2: 19
- Absences: 0
- Study: > 10 hours
- Expected: ~18-19/20

### Failing Student:
- G1: 3, G2: 4
- Absences: 30+
- Study: < 2 hours
- Expected: ~5-6/20

### Average Student:
- G1: 12, G2: 13
- Absences: 5
- Study: 2-5 hours
- Expected: ~12-13/20

## 🔗 Useful Links

- **GitHub:** https://github.com/hommie02/Smart-grade-prediction-Model
- **Documentation:** DOCUMENTATION.md
- **Setup Guide:** SETUP.md
- **README:** README.md

## 💡 Tips

- Always use G2 as primary indicator (78.8% importance)
- Monitor absences closely (2nd most important)
- Predictions within ±2.6 points (95% confidence)
- Use for early intervention, not final decisions
- Test with known students to validate

## 🆘 Getting Help

1. Check DOCUMENTATION.md
2. Review SETUP.md
3. Check GitHub issues
4. Open new issue with details

---

**Quick Reference v1.0** | Last Updated: Feb 17, 2026