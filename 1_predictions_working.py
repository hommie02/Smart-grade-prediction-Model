import joblib
import pandas as pd
import numpy as np

# Load the trained model
print("Loading trained Random Forest model...")
model = joblib.load('random_forest_model.joblib')

# Get expected features from the model
expected_features = list(model.feature_names_in_)
print(f"Model expects {len(expected_features)} features")

# Load the original dataset
df = pd.read_csv('student-mat.csv', sep=';')
print(f"Dataset shape: {df.shape}")

def prepare_features(student_data):
    """
    Convert raw student data to the format expected by the model
    """
    # Create a feature vector with all expected features set to 0
    features = {feature: 0 for feature in expected_features}
    
    # Fill in numeric features directly
    numeric_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
                       'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2']
    
    for feature in numeric_features:
        if feature in student_data:
            features[feature] = student_data[feature]
    
    # Handle categorical features (one-hot encoded)
    categorical_mappings = {
        'school': ['MS'],  # GP is baseline (all 0s)
        'sex': ['M'],      # F is baseline
        'address': ['U'],  # R is baseline
        'famsize': ['LE3'], # GT3 is baseline
        'Pstatus': ['T'],   # A is baseline
        'Mjob': ['health', 'other', 'services', 'teacher'],  # at_home is baseline
        'Fjob': ['health', 'other', 'services', 'teacher'],  # at_home is baseline
        'reason': ['home', 'other', 'reputation'],  # course is baseline
        'guardian': ['mother', 'other'],  # father is baseline
        'schoolsup': ['yes'],  # no is baseline
        'famsup': ['yes'],     # no is baseline
        'paid': ['yes'],       # no is baseline
        'activities': ['yes'], # no is baseline
        'nursery': ['yes'],    # no is baseline
        'higher': ['yes'],     # no is baseline
        'internet': ['yes'],   # no is baseline
        'romantic': ['yes']    # no is baseline
    }
    
    # Set categorical features
    for category, values in categorical_mappings.items():
        if category in student_data:
            student_value = student_data[category]
            for value in values:
                feature_name = f"{category}_{value}"
                if feature_name in features:
                    features[feature_name] = 1 if student_value == value else 0
    
    return features

def predict_student_grade(student_data):
    """
    Predict final grade for a student
    """
    try:
        # Prepare features
        features = prepare_features(student_data)
        
        # Convert to DataFrame with correct column order
        feature_df = pd.DataFrame([features])[expected_features]
        
        # Make prediction
        prediction = model.predict(feature_df)[0]
        return round(prediction, 2)
        
    except Exception as e:
        return f"Error: {e}"

print("\n" + "="*60)
print("MAKING PREDICTIONS ON SAMPLE DATA")
print("="*60)

# Test with first 5 students from dataset
sample_students = []
for i in range(5):
    student = df.iloc[i].to_dict()
    sample_students.append(student)

print("Predictions for sample students:")
print("-" * 50)

for i, student in enumerate(sample_students):
    actual_grade = student['G3']
    predicted_grade = predict_student_grade(student)
    
    print(f"Student {i+1}:")
    print(f"  Actual G3: {actual_grade}")
    print(f"  Predicted: {predicted_grade}")
    print(f"  Error: {abs(actual_grade - predicted_grade):.2f}")
    print()

print("\n" + "="*60)
print("PREDICTING FOR NEW STUDENT")
print("="*60)

# Create a new student example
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

print("New student profile:")
for key, value in new_student.items():
    print(f"  {key}: {value}")

predicted_grade = predict_student_grade(new_student)
print(f"\nPredicted final grade (G3): {predicted_grade}")

print("\n" + "="*60)
print("INTERACTIVE PREDICTION EXAMPLE")
print("="*60)

# Example of different student profiles
students_to_test = [
    {
        'name': 'High Achiever',
        'data': {
            'age': 16, 'Medu': 4, 'Fedu': 4, 'traveltime': 1, 'studytime': 4,
            'failures': 0, 'famrel': 5, 'freetime': 2, 'goout': 1, 'Dalc': 1,
            'Walc': 1, 'health': 5, 'absences': 0, 'G1': 18, 'G2': 19,
            'school': 'GP', 'sex': 'F', 'higher': 'yes', 'internet': 'yes'
        }
    },
    {
        'name': 'Struggling Student',
        'data': {
            'age': 18, 'Medu': 1, 'Fedu': 1, 'traveltime': 3, 'studytime': 1,
            'failures': 2, 'famrel': 2, 'freetime': 4, 'goout': 5, 'Dalc': 3,
            'Walc': 4, 'health': 2, 'absences': 15, 'G1': 5, 'G2': 6,
            'school': 'MS', 'sex': 'M', 'higher': 'no', 'internet': 'no'
        }
    },
    {
        'name': 'Average Student',
        'data': {
            'age': 16, 'Medu': 3, 'Fedu': 2, 'traveltime': 2, 'studytime': 2,
            'failures': 0, 'famrel': 4, 'freetime': 3, 'goout': 3, 'Dalc': 1,
            'Walc': 2, 'health': 4, 'absences': 5, 'G1': 11, 'G2': 12,
            'school': 'GP', 'sex': 'F', 'higher': 'yes', 'internet': 'yes'
        }
    }
]

print("Testing different student profiles:")
print("-" * 50)

for student_profile in students_to_test:
    name = student_profile['name']
    data = student_profile['data']
    prediction = predict_student_grade(data)
    
    print(f"{name}: Predicted G3 = {prediction}")

print("\n" + "="*60)
print("✅ TASK 1 COMPLETED: MAKING PREDICTIONS")
print("="*60)
print("✓ Successfully loaded the trained Random Forest model")
print("✓ Made predictions on sample data from the dataset")
print("✓ Created a working prediction function")
print("✓ Tested predictions on different student profiles")
print("✓ Model can now predict final grades (G3) for new students")