from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the fixed model
try:
    model = joblib.load('random_forest_model_fixed.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    print("Fixed model loaded successfully!")
except:
    # Fallback to old model if fixed one doesn't exist
    model = joblib.load('random_forest_model.joblib')
    feature_columns = list(model.feature_names_in_)
    print("Using original model as fallback")

def prepare_features(student_data):
    """Convert student data to model format using proper preprocessing"""
    # Create DataFrame from student data
    df_student = pd.DataFrame([student_data])
    
    # Identify categorical and numerical columns
    categorical_cols = df_student.select_dtypes(include=['object']).columns
    numerical_cols = df_student.select_dtypes(include=['int64', 'float64']).columns
    
    # One-hot encode categorical variables (same as training)
    df_processed = pd.get_dummies(df_student, columns=categorical_cols, drop_first=True)
    
    # Align with training features
    missing_cols = set(feature_columns) - set(df_processed.columns)
    for col in missing_cols:
        df_processed[col] = 0
    
    # Reorder columns to match training
    df_processed = df_processed[feature_columns]
    
    return df_processed

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        student_data = request.form.to_dict()
        
        # Extract student name (not used in prediction, just for display)
        student_name = student_data.get('student_name', 'Student')
        
        # Convert numeric fields from strings to proper numbers
        numeric_fields = ['age', 'studytime', 'failures', 'absences', 'G1', 'G2', 
                         'Medu', 'Fedu', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'traveltime']
        
        for field in numeric_fields:
            if field in student_data:
                try:
                    student_data[field] = int(student_data[field])
                except (ValueError, TypeError):
                    student_data[field] = 0  # Default value if conversion fails
        
        # Add default values for missing fields
        defaults = {
            'Mjob': 'other', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother',
            'paid': 'no', 'activities': 'yes', 'nursery': 'yes', 'romantic': 'no',
            'traveltime': 1, 'Dalc': 1, 'Walc': 1, 'famsize': 'GT3', 'Pstatus': 'T',
            'schoolsup': 'no'
        }
        
        for key, value in defaults.items():
            if key not in student_data:
                student_data[key] = value
        
        # Prepare features using proper preprocessing
        processed_data = prepare_features(student_data)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        prediction = round(prediction, 2)
        
        # Determine pass/fail and category with proper logic
        if prediction < 9:
            category = "FAIL"
            color = "danger"
            message = f"❌ {student_name} is likely to FAIL"
            effect = "fail"
        elif prediction < 12:
            category = "PASS (Barely)"
            color = "warning"
            message = f"⚠️ {student_name} will barely PASS - needs improvement"
            effect = "barely_pass"
        elif prediction < 16:
            category = "PASS (Good)"
            color = "info"
            message = f"✅ {student_name} will PASS with good grades"
            effect = "pass"
        else:
            category = "PASS (Excellent)"
            color = "success"
            message = f"🏆 {student_name} will PASS with excellent grades!"
            effect = "excellent"
        
        return jsonify({
            'success': True,
            'student_name': student_name,
            'prediction': prediction,
            'category': category,
            'color': color,
            'message': message,
            'effect': effect
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)