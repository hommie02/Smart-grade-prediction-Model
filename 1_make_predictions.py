import joblib
import pandas as pd
import numpy as np

# Load the trained model
print("Loading trained Random Forest model...")
model = joblib.load('random_forest_model.joblib')

# Load the original dataset to understand the feature structure
print("Loading dataset to understand features...")
df = pd.read_csv('student-mat.csv', sep=';')

# Display basic info about the dataset
print(f"\nDataset shape: {df.shape}")
print(f"Features: {list(df.columns)}")

# Assuming G3 is the target variable (final grade)
if 'G3' in df.columns:
    target_col = 'G3'
    feature_cols = [col for col in df.columns if col != 'G3']
else:
    # If G3 not present, assume last column is target
    target_col = df.columns[-1]
    feature_cols = df.columns[:-1].tolist()

print(f"\nTarget variable: {target_col}")
print(f"Number of features: {len(feature_cols)}")

# Prepare sample data for prediction
print("\n" + "="*50)
print("MAKING PREDICTIONS ON SAMPLE DATA")
print("="*50)

# Take first 5 rows as sample (excluding target)
sample_data = df[feature_cols].head(5)
actual_grades = df[target_col].head(5) if target_col in df.columns else None

print("\nSample student data:")
print(sample_data)

# Make predictions
try:
    predictions = model.predict(sample_data)
    
    print(f"\nPredictions for {len(predictions)} students:")
    for i, pred in enumerate(predictions):
        print(f"Student {i+1}: Predicted grade = {pred:.2f}", end="")
        if actual_grades is not None:
            print(f", Actual grade = {actual_grades.iloc[i]}")
        else:
            print()
    
    if actual_grades is not None:
        # Calculate accuracy metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        mae = mean_absolute_error(actual_grades, predictions)
        mse = mean_squared_error(actual_grades, predictions)
        r2 = r2_score(actual_grades, predictions)
        
        print(f"\nPrediction Accuracy on Sample:")
        print(f"Mean Absolute Error: {mae:.2f}")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"R² Score: {r2:.3f}")

except Exception as e:
    print(f"Error making predictions: {e}")
    print("This might be due to data preprocessing differences.")

print("\n" + "="*50)
print("CREATING NEW STUDENT DATA FOR PREDICTION")
print("="*50)

# Create a function to make predictions on new data
def predict_student_grade(student_data):
    """
    Make prediction for a new student
    student_data should be a dictionary or pandas Series with all required features
    """
    try:
        if isinstance(student_data, dict):
            student_df = pd.DataFrame([student_data])
        else:
            student_df = pd.DataFrame([student_data])
        
        prediction = model.predict(student_df)
        return prediction[0]
    except Exception as e:
        return f"Error: {e}"

# Example: Create a new student profile
print("\nExample: Predicting grade for a new student...")
print("(Using average values from the dataset)")

# Calculate mean values for numerical features and mode for categorical
new_student = {}
for col in feature_cols:
    if df[col].dtype in ['int64', 'float64']:
        new_student[col] = df[col].mean()
    else:
        new_student[col] = df[col].mode()[0]

print("\nNew student profile (using dataset averages):")
for key, value in new_student.items():
    print(f"{key}: {value}")

# Make prediction for new student
new_prediction = predict_student_grade(new_student)
print(f"\nPredicted grade for new student: {new_prediction}")

print("\n" + "="*50)
print("PREDICTION COMPLETE!")
print("="*50)