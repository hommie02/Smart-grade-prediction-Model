# 🎓 Smart Grade Prediction Model

A machine learning-powered web application that predicts student final grades (G3) based on academic performance, family background, and social factors. Built with Flask, scikit-learn, and modern UI/UX design.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-91.6%25-brightgreen.svg)

## 🌟 Features

### 🔮 Prediction Web App
- **Modern UI/UX** with smooth animations and gradient effects
- **Real-time predictions** with instant feedback
- **Pass/Fail classification** with visual effects
- **92.9% classification accuracy** for pass/fail decisions
- **Interactive form** with comprehensive student data input

### 📊 Analytics Dashboard
- **Real-time statistics** and performance metrics
- **Interactive charts** using Chart.js
- **Grade distribution** visualization
- **Feature importance** analysis
- **School performance** comparison

### 🧠 Machine Learning Model
- **Random Forest Regressor** with 100 estimators
- **91.6% R² score** (explains 91.6% of grade variance)
- **±0.8 grade points** average prediction error
- **Very high confidence** with low variance
- **Cross-validated** for reliability

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **R² Score** | 91.6% |
| **Mean Absolute Error** | ±0.8 points |
| **Pass/Fail Accuracy** | 92.9% |
| **Confidence Level** | Very High |
| **Prediction Reliability** | 95% within ±2.6 points |

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/hommie02/Smart-grade-prediction-Model.git
cd Smart-grade-prediction-Model
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the prediction web app**
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`

4. **Run the analytics dashboard** (optional, in a new terminal)
```bash
python dashboard.py
```
Open your browser and navigate to `http://localhost:5001`

## 📁 Project Structure

```
Smart-grade-prediction-Model/
├── app.py                          # Main prediction web application
├── dashboard.py                    # Analytics dashboard application
├── random_forest_model_fixed.joblib # Trained ML model
├── feature_columns.joblib          # Feature column names
├── student-mat.csv                 # Training dataset
├── templates/
│   ├── index.html                  # Prediction interface
│   └── dashboard.html              # Analytics dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
└── .gitignore                      # Git ignore file
```

## 🎯 How It Works

### Input Features
The model uses 41 features across multiple categories:

**📚 Academic Performance**
- First Period Grade (G1)
- Second Period Grade (G2)
- Study time per week
- Past failures
- School absences

**👨‍👩‍👧‍👦 Family Background**
- Mother's education level
- Father's education level
- Family relationship quality
- Family support

**🎯 Social Factors**
- Free time after school
- Going out with friends
- Health status
- Higher education goals
- Internet access

### Prediction Logic
- **< 9/20:** ❌ FAIL (Red alert with fail effects)
- **9-12/20:** ⚠️ BARELY PASS (Warning with caution message)
- **12-16/20:** ✅ GOOD PASS (Success with check marks)
- **> 16/20:** 🏆 EXCELLENT (Celebration with confetti)

## 📈 Model Training

The model was trained using:
- **Algorithm:** Random Forest Regressor
- **Dataset:** 395 students from Portuguese schools
- **Features:** 41 preprocessed features
- **Validation:** 5-fold cross-validation
- **Train/Test Split:** 80/20 stratified split

### Feature Importance
1. **G2 (Second Period Grade)** - 78.8%
2. **Absences** - 12.7%
3. **Age** - 0.8%
4. **G1 (First Period Grade)** - 0.6%
5. Other factors - 7.1%

## 🎨 UI/UX Features

- **Gradient backgrounds** with glass morphism effects
- **Smooth animations** on hover and interactions
- **Responsive design** for all screen sizes
- **Visual feedback** with different effects for each result
- **Sound effects** for excellent and failing predictions
- **Confetti celebration** for excellent grades
- **Floating elements** for depth and modern feel

## 🔧 Technologies Used

- **Backend:** Flask (Python web framework)
- **Machine Learning:** scikit-learn, pandas, numpy
- **Frontend:** HTML5, CSS3, JavaScript
- **Charts:** Chart.js
- **UI Framework:** Bootstrap 5
- **Icons:** Font Awesome

## 📊 Use Cases

- **Early intervention** for at-risk students
- **Academic counseling** and guidance
- **Resource allocation** for schools
- **Student performance** monitoring
- **Predictive analytics** for education

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Hommie02**
- GitHub: [@hommie02](https://github.com/hommie02)

## 🙏 Acknowledgments

- Dataset: UCI Machine Learning Repository - Student Performance Dataset
- Inspiration: Educational data mining and predictive analytics

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

⭐ **Star this repository if you find it helpful!**