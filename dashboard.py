from flask import Flask, render_template, jsonify
import joblib
import pandas as pd
import numpy as np
import json

app = Flask(__name__)

# Load model and data
model = joblib.load('random_forest_model.joblib')
df = pd.read_csv('student-mat.csv', sep=';')

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/api/stats')
def get_stats():
    """Get basic statistics about the dataset"""
    stats = {
        'total_students': len(df),
        'avg_final_grade': round(df['G3'].mean(), 2),
        'pass_rate': round((df['G3'] >= 10).sum() / len(df) * 100, 1),
        'excellent_rate': round((df['G3'] >= 16).sum() / len(df) * 100, 1)
    }
    return jsonify(stats)

@app.route('/api/grade_distribution')
def grade_distribution():
    """Get grade distribution data"""
    bins = [0, 5, 10, 15, 20]
    labels = ['0-5', '6-10', '11-15', '16-20']
    
    grade_counts = pd.cut(df['G3'], bins=bins, labels=labels, include_lowest=True).value_counts()
    
    data = {
        'labels': labels,
        'data': grade_counts.tolist()
    }
    return jsonify(data)

@app.route('/api/feature_importance')
def feature_importance():
    """Get top 10 feature importance"""
    feature_importance = model.feature_importances_
    feature_names = list(model.feature_names_in_)
    
    # Get top 10
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False).head(10)
    
    data = {
        'labels': importance_df['feature'].tolist(),
        'data': (importance_df['importance'] * 100).round(2).tolist()
    }
    return jsonify(data)

@app.route('/api/performance_by_school')
def performance_by_school():
    """Compare performance by school"""
    school_stats = df.groupby('school')['G3'].agg(['mean', 'count']).round(2)
    
    # Map school codes to new names
    school_names = {
        'GP': 'Kijitonyama Secondary',
        'MS': 'Temeke High School'
    }
    
    labels = [school_names.get(school, school) for school in school_stats.index]
    
    data = {
        'labels': labels,
        'avg_grades': school_stats['mean'].tolist(),
        'student_counts': school_stats['count'].tolist()
    }
    return jsonify(data)

@app.route('/api/correlation_analysis')
def correlation_analysis():
    """Get correlation between key factors and final grade"""
    key_factors = ['G1', 'G2', 'absences', 'studytime', 'failures', 'age']
    correlations = []
    
    for factor in key_factors:
        if factor in df.columns:
            corr = df[factor].corr(df['G3'])
            correlations.append({
                'factor': factor,
                'correlation': round(corr, 3)
            })
    
    return jsonify(correlations)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)