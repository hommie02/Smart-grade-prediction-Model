import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load the trained model
print("Loading trained Random Forest model...")
model = joblib.load('random_forest_model.joblib')

# Load the original dataset
print("Loading dataset...")
df = pd.read_csv('student-mat.csv', sep=';')

print(f"Dataset shape: {df.shape}")
print(f"Target variable: G3 (Final grade)")

# Prepare the data the same way it was likely prepared for training
def preprocess_data(data, fit_encoders=True):
    """Preprocess data for prediction"""
    data_processed = data.copy()
    
    # Separate numeric and categorical columns
    numeric_cols = data_processed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = data_processed.select_dtypes(exclude=[np.number]).columns.tolist()
    
    print(f"Numeric columns: {numeric_cols}")
    print(f"Categorical columns: {categorical_cols}")
    
    # Handle categorical variables with one-hot encoding
    if categorical_cols:
        data_processed = pd.get_dummies(data_processed, columns=categorical_cols, drop_first=False)
    
    return data_processed

# Prepare training data to understand the expected features
X = df.drop('G3', axis=1)
y = df['G3']

# Preprocess the training data to see expected feature names
X_processed = preprocess_data(X)
expected_features = X_processed.columns.tolist()

print(f"\nExpected features for model ({len(expected_features)}):")
for i, feature in enumerate(expected_features):
    print(f"{i+1:2d}. {feature}")

print("\n" + "="*60)
print("MAKING PREDICTIONS ON SAMPLE DATA")
print("="*60)

# Take first 5 students for prediction
sample_X = X.head(5)
sample_y = y.head(5)

# Preprocess sample data
sample_X_processed = preprocess_data(sample_X)

# Ensure all expected features are present
missing_features = set(expected_features) - set(sample_X_processed.columns)
extra_features = set(sample_X_processed.columns) - set(expected_features)

if missing_features:
    print(f"Missing features: {missing_features}")
    # Add missing features with 0 values
    for feature in missing_features:
        sample_X_processed[feature] = 0

if extra_features:
    print(f"Extra features (will be removed): {extra_features}")
    sample_X_processed = sample_X_processed.drop(columns=extra_features)

# Reorder columns to match expected order
sample_X_processed = sample_X_processed[expected_features]

print(f"\nProcessed sample data shape: {sample_X_processed.shape}")

# Make predictions
try:
    predictions = model.predict(sample_X_processed)
    
    print(f"\nPredictions for 5 sample students:")
    print("-" * 40)
    for i in range(len(predictions)):
        print(f"Student {i+1}: Predicted = {predictions[i]:.2f}, Actual = {sample_y.iloc[i]}")
    
    # Calculate accuracy metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(sample_y, predictions)
    mse = mean_squared_error(sample_y, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(sample_y, predictions)
    
    print(f"\nSample Prediction Accuracy:")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"Root Mean Squared Error: {rmse:.2f}")
    print(f"R² Score: {r2:.3f}")

except Exception as e:
    print(f"Error making predictions: {e}")

print("\n" + "="*60)
print("CREATING PREDICTION FUNCTION")
print("="*60)

def predict_new_student(student_data):
    """
    Predict grade for a new student
    student_data: dictionary with student features
    """
    try:
        # Convert to DataFrame
        student_df = pd.DataFrame([student_data])
        
        # Preprocess
        student_processed = preprocess_data(student_df)
        
        # Handle missing/extra features
        missing_features = set(expected_features) - set(student_processed.columns)
        for feature in missing_features:
            student_processed[feature] = 0
            
        extra_features = set(student_processed.columns) - set(expected_features)
        if extra_features:
            student_processed = student_processed.drop(columns=extra_features)
        
        # Reorder columns
        student_processed = student_processed[expected_features]
        
        # Make prediction
        prediction = model.predict(student_processed)[0]
        return round(prediction, 2)
        
    except Exception as e:
        return f"Error: {e}"

# Example: Create a new student profile
print("\nExample prediction for a new student:")

new_student = {
    'school': 'GP',
    'sex': 'M',
    'age': 17,
    'address': 'U',
    'famsize': 'GT3',
    'Pstatus': 'T',
    'Medu': 3,
    'Fedu': 3,
    'Mjob': 'teacher',
    'Fjob': 'services',
    'reason': 'course',
    'guardian': 'mother',
    'traveltime': 1,
    'studytime': 2,
    'failures': 0,
    'schoolsup': 'no',
    'famsup': 'yes',
    'paid': 'no',
    'activities': 'yes',
    'nursery': 'yes',
    'higher': 'yes',
    'internet': 'yes',
    'romantic': 'no',
    'famrel': 4,
    'freetime': 3,
    'goout': 2,
    'Dalc': 1,
    'Walc': 1,
    'health': 5,
    'absences': 2,
    'G1': 12,
    'G2': 13
}

print("\nNew student profile:")
for key, value in new_student.items():
    print(f"{key}: {value}")

predicted_grade = predict_new_student(new_student)
print(f"\nPredicted final grade (G3): {predicted_grade}")

print("\n" + "="*60)
print("TASK 1 COMPLETE: MAKING PREDICTIONS")
print("="*60)
print("✓ Loaded trained model successfully")
print("✓ Made predictions on sample data")
print("✓ Created prediction function for new students")
print("✓ Demonstrated prediction with example student")