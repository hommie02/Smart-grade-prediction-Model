import joblib
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

class StudentGradePredictor:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Performance Predictor")
        self.root.geometry("800x600")
        
        # Load the model
        try:
            self.model = joblib.load('random_forest_model.joblib')
            self.expected_features = list(self.model.feature_names_in_)
            print("Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Could not load model: {e}")
            return
        
        self.setup_ui()
    
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Student Performance Predictor", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Tab 1: Basic Info
        basic_frame = ttk.Frame(notebook, padding="10")
        notebook.add(basic_frame, text="Basic Info")
        
        # Tab 2: Academic Info
        academic_frame = ttk.Frame(notebook, padding="10")
        notebook.add(academic_frame, text="Academic Info")
        
        # Tab 3: Social Info
        social_frame = ttk.Frame(notebook, padding="10")
        notebook.add(social_frame, text="Social Info")
        
        # Initialize variables
        self.vars = {}
        
        # Basic Info Tab
        self.create_basic_info_tab(basic_frame)
        
        # Academic Info Tab
        self.create_academic_info_tab(academic_frame)
        
        # Social Info Tab
        self.create_social_info_tab(social_frame)
        
        # Prediction button and result
        predict_frame = ttk.Frame(main_frame)
        predict_frame.grid(row=2, column=0, columnspan=2, pady=20)
        
        predict_btn = ttk.Button(predict_frame, text="Predict Final Grade", 
                                command=self.predict_grade, style='Accent.TButton')
        predict_btn.pack(pady=10)
        
        self.result_label = ttk.Label(predict_frame, text="", font=('Arial', 14, 'bold'))
        self.result_label.pack(pady=10)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
    
    def create_basic_info_tab(self, parent):
        row = 0
        
        # School
        ttk.Label(parent, text="School:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['school'] = tk.StringVar(value="GP")
        school_combo = ttk.Combobox(parent, textvariable=self.vars['school'], 
                                   values=["GP", "MS"], state="readonly")
        school_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Sex
        ttk.Label(parent, text="Sex:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['sex'] = tk.StringVar(value="F")
        sex_combo = ttk.Combobox(parent, textvariable=self.vars['sex'], 
                                values=["F", "M"], state="readonly")
        sex_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Age
        ttk.Label(parent, text="Age:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['age'] = tk.IntVar(value=16)
        age_spin = ttk.Spinbox(parent, from_=15, to=22, textvariable=self.vars['age'])
        age_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Address
        ttk.Label(parent, text="Address:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['address'] = tk.StringVar(value="U")
        address_combo = ttk.Combobox(parent, textvariable=self.vars['address'], 
                                    values=["U", "R"], state="readonly")
        address_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Family size
        ttk.Label(parent, text="Family Size:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['famsize'] = tk.StringVar(value="GT3")
        famsize_combo = ttk.Combobox(parent, textvariable=self.vars['famsize'], 
                                    values=["LE3", "GT3"], state="readonly")
        famsize_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Parent status
        ttk.Label(parent, text="Parent Status:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['Pstatus'] = tk.StringVar(value="T")
        pstatus_combo = ttk.Combobox(parent, textvariable=self.vars['Pstatus'], 
                                    values=["T", "A"], state="readonly")
        pstatus_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Mother's education
        ttk.Label(parent, text="Mother's Education:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['Medu'] = tk.IntVar(value=3)
        medu_spin = ttk.Spinbox(parent, from_=0, to=4, textvariable=self.vars['Medu'])
        medu_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Father's education
        ttk.Label(parent, text="Father's Education:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['Fedu'] = tk.IntVar(value=3)
        fedu_spin = ttk.Spinbox(parent, from_=0, to=4, textvariable=self.vars['Fedu'])
        fedu_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        
        parent.columnconfigure(1, weight=1)
    
    def create_academic_info_tab(self, parent):
        row = 0
        
        # Travel time
        ttk.Label(parent, text="Travel Time:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['traveltime'] = tk.IntVar(value=1)
        travel_spin = ttk.Spinbox(parent, from_=1, to=4, textvariable=self.vars['traveltime'])
        travel_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Study time
        ttk.Label(parent, text="Study Time:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['studytime'] = tk.IntVar(value=2)
        study_spin = ttk.Spinbox(parent, from_=1, to=4, textvariable=self.vars['studytime'])
        study_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Failures
        ttk.Label(parent, text="Past Failures:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['failures'] = tk.IntVar(value=0)
        failures_spin = ttk.Spinbox(parent, from_=0, to=3, textvariable=self.vars['failures'])
        failures_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # School support
        ttk.Label(parent, text="School Support:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['schoolsup'] = tk.StringVar(value="no")
        schoolsup_combo = ttk.Combobox(parent, textvariable=self.vars['schoolsup'], 
                                      values=["yes", "no"], state="readonly")
        schoolsup_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Family support
        ttk.Label(parent, text="Family Support:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['famsup'] = tk.StringVar(value="yes")
        famsup_combo = ttk.Combobox(parent, textvariable=self.vars['famsup'], 
                                   values=["yes", "no"], state="readonly")
        famsup_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Absences
        ttk.Label(parent, text="Absences:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['absences'] = tk.IntVar(value=2)
        absences_spin = ttk.Spinbox(parent, from_=0, to=93, textvariable=self.vars['absences'])
        absences_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # G1
        ttk.Label(parent, text="First Period Grade (G1):").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['G1'] = tk.IntVar(value=12)
        g1_spin = ttk.Spinbox(parent, from_=0, to=20, textvariable=self.vars['G1'])
        g1_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # G2
        ttk.Label(parent, text="Second Period Grade (G2):").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['G2'] = tk.IntVar(value=13)
        g2_spin = ttk.Spinbox(parent, from_=0, to=20, textvariable=self.vars['G2'])
        g2_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        
        parent.columnconfigure(1, weight=1)
    
    def create_social_info_tab(self, parent):
        row = 0
        
        # Family relationship
        ttk.Label(parent, text="Family Relationship:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['famrel'] = tk.IntVar(value=4)
        famrel_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['famrel'])
        famrel_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Free time
        ttk.Label(parent, text="Free Time:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['freetime'] = tk.IntVar(value=3)
        freetime_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['freetime'])
        freetime_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Going out
        ttk.Label(parent, text="Going Out:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['goout'] = tk.IntVar(value=2)
        goout_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['goout'])
        goout_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Daily alcohol
        ttk.Label(parent, text="Daily Alcohol:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['Dalc'] = tk.IntVar(value=1)
        dalc_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['Dalc'])
        dalc_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Weekend alcohol
        ttk.Label(parent, text="Weekend Alcohol:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['Walc'] = tk.IntVar(value=1)
        walc_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['Walc'])
        walc_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Health
        ttk.Label(parent, text="Health:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['health'] = tk.IntVar(value=5)
        health_spin = ttk.Spinbox(parent, from_=1, to=5, textvariable=self.vars['health'])
        health_spin.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Higher education
        ttk.Label(parent, text="Higher Education:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['higher'] = tk.StringVar(value="yes")
        higher_combo = ttk.Combobox(parent, textvariable=self.vars['higher'], 
                                   values=["yes", "no"], state="readonly")
        higher_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1
        
        # Internet
        ttk.Label(parent, text="Internet Access:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.vars['internet'] = tk.StringVar(value="yes")
        internet_combo = ttk.Combobox(parent, textvariable=self.vars['internet'], 
                                     values=["yes", "no"], state="readonly")
        internet_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        
        parent.columnconfigure(1, weight=1)
    
    def prepare_features(self, student_data):
        """Convert student data to model format"""
        features = {feature: 0 for feature in self.expected_features}
        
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
    
    def predict_grade(self):
        try:
            # Collect data from UI
            student_data = {}
            for key, var in self.vars.items():
                student_data[key] = var.get()
            
            # Add default values for missing fields
            defaults = {
                'Mjob': 'other', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother',
                'paid': 'no', 'activities': 'yes', 'nursery': 'yes', 'romantic': 'no'
            }
            
            for key, value in defaults.items():
                if key not in student_data:
                    student_data[key] = value
            
            # Prepare features
            features = self.prepare_features(student_data)
            feature_vector = [features[f] for f in self.expected_features]
            
            # Make prediction
            prediction = self.model.predict([feature_vector])[0]
            
            # Display result
            self.result_label.config(text=f"Predicted Final Grade: {prediction:.2f}/20")
            
            # Color code the result
            if prediction >= 16:
                color = "green"
            elif prediction >= 12:
                color = "orange"
            else:
                color = "red"
            
            self.result_label.config(foreground=color)
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")

def main():
    root = tk.Tk()
    app = StudentGradePredictor(root)
    root.mainloop()

if __name__ == "__main__":
    main()