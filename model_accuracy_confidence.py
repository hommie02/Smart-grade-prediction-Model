import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

# Load the fixed model and data
try:
    model = joblib.load('random_forest_model_fixed.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    print("Using fixed model")
except:
    model = joblib.load('random_forest_model.joblib')
    feature_columns = list(model.feature_names_in_)
    print("Using original model")

df = pd.read_csv('student-mat.csv', sep=';')

def prepare_features(student_data):
    """Convert student data to model format"""
    df_student = pd.DataFrame([student_data])
    categorical_cols = df_student.select_dtypes(include=['object']).columns
    df_processed = pd.get_dummies(df_student, columns=categorical_cols, drop_first=True)
    
    missing_cols = set(feature_columns) - set(df_processed.columns)
    for col in missing_cols:
        df_processed[col] = 0
    
    df_processed = df_processed[feature_columns]
    return df_processed

print("📊 MODEL ACCURACY & CONFIDENCE ANALYSIS")
print("="*55)

# Prepare all data for evaluation
print("Preparing data for comprehensive evaluation...")
X_processed = []
y_true = []

for i in range(len(df)):
    student = df.iloc[i].to_dict()
    
    # Convert numeric fields to proper types
    numeric_fields = ['age', 'studytime', 'failures', 'absences', 'G1', 'G2', 
                     'Medu', 'Fedu', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'traveltime']
    
    for field in numeric_fields:
        if field in student and isinstance(student[field], str):
            try:
                student[field] = int(student[field])
            except:
                student[field] = 0
    
    # Add defaults
    defaults = {
        'traveltime': 1, 'schoolsup': 'no', 'paid': 'no', 'activities': 'yes',
        'nursery': 'yes', 'romantic': 'no', 'famsize': 'GT3', 'Pstatus': 'T',
        'Mjob': 'other', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother',
        'Dalc': 1, 'Walc': 1
    }
    
    for key, value in defaults.items():
        if key not in student:
            student[key] = value
    
    try:
        processed_data = prepare_features(student)
        X_processed.append(processed_data.iloc[0].values)
        y_true.append(student['G3'])
    except Exception as e:
        print(f"Error processing student {i}: {e}")
        continue

X_processed = np.array(X_processed)
y_true = np.array(y_true)

print(f"Successfully processed {len(X_processed)} students")

# Make predictions on entire dataset
print("Making predictions on entire dataset...")
y_pred = model.predict(X_processed)

print(f"\n🎯 REGRESSION ACCURACY METRICS:")
print("="*40)

# Regression metrics
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"Mean Absolute Error (MAE):     {mae:.3f} points")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f} points")
print(f"R² Score (Coefficient of Determination): {r2:.3f}")

# Interpretation
print(f"\n📈 ACCURACY INTERPRETATION:")
print("="*35)
print(f"• Average prediction error: ±{mae:.1f} grade points")
print(f"• Model explains {r2*100:.1f}% of grade variance")

if r2 > 0.9:
    accuracy_level = "Excellent (>90%)"
elif r2 > 0.8:
    accuracy_level = "Very Good (80-90%)"
elif r2 > 0.7:
    accuracy_level = "Good (70-80%)"
elif r2 > 0.6:
    accuracy_level = "Moderate (60-70%)"
else:
    accuracy_level = "Poor (<60%)"

print(f"• Overall Accuracy Level: {accuracy_level}")

# Classification accuracy (Pass/Fail)
print(f"\n🎯 PASS/FAIL CLASSIFICATION ACCURACY:")
print("="*45)

# Convert to pass/fail predictions
y_true_class = (y_true >= 9).astype(int)  # 1 = Pass, 0 = Fail
y_pred_class = (y_pred >= 9).astype(int)

classification_accuracy = accuracy_score(y_true_class, y_pred_class)
print(f"Pass/Fail Classification Accuracy: {classification_accuracy:.3f} ({classification_accuracy*100:.1f}%)")

# Detailed classification analysis
true_pass = np.sum(y_true_class == 1)
true_fail = np.sum(y_true_class == 0)
correct_pass = np.sum((y_true_class == 1) & (y_pred_class == 1))
correct_fail = np.sum((y_true_class == 0) & (y_pred_class == 0))
wrong_pass = np.sum((y_true_class == 0) & (y_pred_class == 1))  # False positive
wrong_fail = np.sum((y_true_class == 1) & (y_pred_class == 0))  # False negative

print(f"\nDetailed Classification Results:")
print(f"• Correctly predicted PASS: {correct_pass}/{true_pass} ({correct_pass/true_pass*100:.1f}%)")
print(f"• Correctly predicted FAIL: {correct_fail}/{true_fail} ({correct_fail/true_fail*100:.1f}%)")
print(f"• Wrongly predicted PASS: {wrong_pass} students")
print(f"• Wrongly predicted FAIL: {wrong_fail} students")

# Cross-validation for confidence
print(f"\n🔄 CROSS-VALIDATION (CONFIDENCE ANALYSIS):")
print("="*50)

print("Performing 5-fold cross-validation...")
cv_r2_scores = cross_val_score(model, X_processed, y_true, cv=5, scoring='r2')
cv_mae_scores = -cross_val_score(model, X_processed, y_true, cv=5, scoring='neg_mean_absolute_error')

print(f"Cross-validation R² scores: {cv_r2_scores}")
print(f"Cross-validation MAE scores: {cv_mae_scores}")

mean_cv_r2 = cv_r2_scores.mean()
std_cv_r2 = cv_r2_scores.std()
mean_cv_mae = cv_mae_scores.mean()
std_cv_mae = cv_mae_scores.std()

print(f"\n📊 CONFIDENCE INTERVALS (95%):")
print("="*35)
print(f"R² Score: {mean_cv_r2:.3f} ± {1.96*std_cv_r2:.3f}")
print(f"MAE: {mean_cv_mae:.3f} ± {1.96*std_cv_mae:.3f}")

# Confidence level assessment
if std_cv_r2 < 0.05:
    confidence_level = "Very High (Low variance)"
elif std_cv_r2 < 0.1:
    confidence_level = "High (Moderate variance)"
elif std_cv_r2 < 0.15:
    confidence_level = "Moderate (Some variance)"
else:
    confidence_level = "Low (High variance)"

print(f"Model Confidence Level: {confidence_level}")

# Prediction intervals
print(f"\n🎯 PREDICTION RELIABILITY:")
print("="*30)

# Calculate prediction intervals
residuals = y_true - y_pred
residual_std = np.std(residuals)

print(f"Standard deviation of residuals: {residual_std:.2f}")
print(f"68% of predictions within: ±{residual_std:.1f} points")
print(f"95% of predictions within: ±{1.96*residual_std:.1f} points")

# Grade range analysis
print(f"\n📈 ACCURACY BY GRADE RANGES:")
print("="*35)

grade_ranges = [(0, 5), (6, 10), (11, 15), (16, 20)]
for low, high in grade_ranges:
    mask = (y_true >= low) & (y_true <= high)
    if mask.sum() > 0:
        range_mae = mean_absolute_error(y_true[mask], y_pred[mask])
        range_r2 = r2_score(y_true[mask], y_pred[mask]) if mask.sum() > 1 else 0
        print(f"Grades {low:2d}-{high:2d}: MAE={range_mae:.2f}, R²={range_r2:.3f} ({mask.sum():3d} students)")

print(f"\n🏆 FINAL MODEL ASSESSMENT:")
print("="*35)
print(f"Overall Accuracy: {accuracy_level}")
print(f"Confidence Level: {confidence_level}")
print(f"Pass/Fail Accuracy: {classification_accuracy*100:.1f}%")
print(f"Average Error: ±{mae:.1f} grade points")
print(f"Reliability: 95% predictions within ±{1.96*residual_std:.1f} points")

# Model reliability rating
if classification_accuracy > 0.9 and r2 > 0.8:
    reliability = "🟢 EXCELLENT - Highly reliable for decision making"
elif classification_accuracy > 0.8 and r2 > 0.7:
    reliability = "🟡 GOOD - Reliable with some caution"
elif classification_accuracy > 0.7 and r2 > 0.6:
    reliability = "🟠 MODERATE - Use with caution"
else:
    reliability = "🔴 POOR - Not recommended for critical decisions"

print(f"\nModel Reliability Rating: {reliability}")

print(f"\n💡 PRACTICAL IMPLICATIONS:")
print("="*30)
print(f"• Model can predict grades within ±{mae:.1f} points on average")
print(f"• {classification_accuracy*100:.0f}% accurate for pass/fail decisions")
print(f"• Confidence interval: ±{1.96*std_cv_mae:.1f} points (95% level)")
print(f"• Best for: Early intervention and risk assessment")
print(f"• Limitations: Individual predictions may vary by ±{1.96*residual_std:.1f} points")