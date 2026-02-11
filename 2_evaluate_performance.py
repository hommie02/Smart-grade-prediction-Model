import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

# Load model and data
print("Loading model and data...")
model = joblib.load('random_forest_model.joblib')
df = pd.read_csv('student-mat.csv', sep=';')

# Get expected features
expected_features = list(model.feature_names_in_)

def prepare_features(student_data):
    """Convert raw student data to model format"""
    features = {feature: 0 for feature in expected_features}
    
    # Numeric features
    numeric_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
                       'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2']
    
    for feature in numeric_features:
        if feature in student_data:
            features[feature] = student_data[feature]
    
    # Categorical mappings
    categorical_mappings = {
        'school': ['MS'], 'sex': ['M'], 'address': ['U'], 'famsize': ['LE3'], 'Pstatus': ['T'],
        'Mjob': ['health', 'other', 'services', 'teacher'],
        'Fjob': ['health', 'other', 'services', 'teacher'],
        'reason': ['home', 'other', 'reputation'], 'guardian': ['mother', 'other'],
        'schoolsup': ['yes'], 'famsup': ['yes'], 'paid': ['yes'], 'activities': ['yes'],
        'nursery': ['yes'], 'higher': ['yes'], 'internet': ['yes'], 'romantic': ['yes']
    }
    
    for category, values in categorical_mappings.items():
        if category in student_data:
            student_value = student_data[category]
            for value in values:
                feature_name = f"{category}_{value}"
                if feature_name in features:
                    features[feature_name] = 1 if student_value == value else 0
    
    return features

print("\n" + "="*60)
print("EVALUATING MODEL PERFORMANCE")
print("="*60)

# Prepare all data for evaluation
print("Preparing data for evaluation...")
X_processed = []
y_true = []

for i in range(len(df)):
    student = df.iloc[i].to_dict()
    features = prepare_features(student)
    feature_vector = [features[f] for f in expected_features]
    X_processed.append(feature_vector)
    y_true.append(student['G3'])

X_processed = np.array(X_processed)
y_true = np.array(y_true)

print(f"Processed data shape: {X_processed.shape}")

# Make predictions on entire dataset
print("Making predictions on entire dataset...")
y_pred = model.predict(X_processed)

# Calculate metrics
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"\n📊 MODEL PERFORMANCE METRICS:")
print(f"{'='*40}")
print(f"Mean Absolute Error (MAE):     {mae:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"R² Score:                      {r2:.3f}")
print(f"{'='*40}")

# Performance interpretation
print(f"\n📈 PERFORMANCE INTERPRETATION:")
print(f"• MAE of {mae:.2f} means predictions are off by ~{mae:.1f} grade points on average")
print(f"• RMSE of {rmse:.2f} penalizes larger errors more heavily")
print(f"• R² of {r2:.3f} means the model explains {r2*100:.1f}% of grade variance")

if r2 > 0.8:
    print("• 🟢 Excellent model performance!")
elif r2 > 0.6:
    print("• 🟡 Good model performance")
elif r2 > 0.4:
    print("• 🟠 Moderate model performance")
else:
    print("• 🔴 Poor model performance - needs improvement")

# Cross-validation
print(f"\n🔄 CROSS-VALIDATION ANALYSIS:")
print("Performing 5-fold cross-validation...")
cv_scores = cross_val_score(model, X_processed, y_true, cv=5, scoring='r2')
cv_mae_scores = cross_val_score(model, X_processed, y_true, cv=5, scoring='neg_mean_absolute_error')

print(f"Cross-validation R² scores: {cv_scores}")
print(f"Mean CV R²: {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})")
print(f"Mean CV MAE: {-cv_mae_scores.mean():.3f} (±{cv_mae_scores.std()*2:.3f})")

# Feature importance
print(f"\n🎯 TOP 10 MOST IMPORTANT FEATURES:")
print("="*50)
feature_importance = model.feature_importances_
feature_names = expected_features
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
    print(f"{i+1:2d}. {row['feature']:<20} {row['importance']:.4f}")

print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# Set up the plotting style
plt.style.use('default')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Student Performance Model Evaluation', fontsize=16, fontweight='bold')

# 1. Actual vs Predicted scatter plot
axes[0, 0].scatter(y_true, y_pred, alpha=0.6, color='blue')
axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Actual Grades')
axes[0, 0].set_ylabel('Predicted Grades')
axes[0, 0].set_title('Actual vs Predicted Grades')
axes[0, 0].grid(True, alpha=0.3)

# Add R² to the plot
axes[0, 0].text(0.05, 0.95, f'R² = {r2:.3f}', transform=axes[0, 0].transAxes, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 2. Residuals plot
residuals = y_true - y_pred
axes[0, 1].scatter(y_pred, residuals, alpha=0.6, color='green')
axes[0, 1].axhline(y=0, color='r', linestyle='--')
axes[0, 1].set_xlabel('Predicted Grades')
axes[0, 1].set_ylabel('Residuals (Actual - Predicted)')
axes[0, 1].set_title('Residuals Plot')
axes[0, 1].grid(True, alpha=0.3)

# 3. Feature importance plot
top_features = importance_df.head(10)
axes[1, 0].barh(range(len(top_features)), top_features['importance'])
axes[1, 0].set_yticks(range(len(top_features)))
axes[1, 0].set_yticklabels(top_features['feature'])
axes[1, 0].set_xlabel('Feature Importance')
axes[1, 0].set_title('Top 10 Feature Importances')
axes[1, 0].grid(True, alpha=0.3)

# 4. Distribution of predictions vs actual
axes[1, 1].hist(y_true, bins=20, alpha=0.7, label='Actual', color='blue')
axes[1, 1].hist(y_pred, bins=20, alpha=0.7, label='Predicted', color='red')
axes[1, 1].set_xlabel('Grade')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Distribution: Actual vs Predicted')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("📊 Saved evaluation plots as 'model_evaluation.png'")

# Grade distribution analysis
print(f"\n📈 GRADE DISTRIBUTION ANALYSIS:")
print("="*40)
print(f"Actual grades - Mean: {y_true.mean():.2f}, Std: {y_true.std():.2f}")
print(f"Predicted grades - Mean: {y_pred.mean():.2f}, Std: {y_pred.std():.2f}")
print(f"Grade range - Actual: {y_true.min():.0f}-{y_true.max():.0f}, Predicted: {y_pred.min():.2f}-{y_pred.max():.2f}")

# Error analysis by grade ranges
print(f"\n🎯 ERROR ANALYSIS BY GRADE RANGES:")
print("="*45)
grade_ranges = [(0, 5), (6, 10), (11, 15), (16, 20)]
for low, high in grade_ranges:
    mask = (y_true >= low) & (y_true <= high)
    if mask.sum() > 0:
        range_mae = mean_absolute_error(y_true[mask], y_pred[mask])
        print(f"Grades {low:2d}-{high:2d}: {mask.sum():3d} students, MAE = {range_mae:.3f}")

plt.show()

print("\n" + "="*60)
print("✅ TASK 2 COMPLETED: MODEL EVALUATION")
print("="*60)
print("✓ Calculated comprehensive performance metrics")
print("✓ Performed cross-validation analysis")
print("✓ Identified most important features")
print("✓ Created visualization plots")
print("✓ Analyzed error patterns across grade ranges")