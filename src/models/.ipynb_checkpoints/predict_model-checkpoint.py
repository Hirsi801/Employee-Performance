
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class EmployeePerformancePredictor:
    """Class for predicting employee performance"""
    
    def __init__(self, model_path):
        """Initialize the predictor with trained model"""
        self.model_info = joblib.load(model_path)
        self.model = self.model_info['model']
        self.feature_names = self.model_info['feature_names']
        self.model_name = self.model_info['model_name']
        self.accuracy = self.model_info['accuracy']
        
        print(f"Model loaded: {self.model_name}")
        print(f"Training Accuracy: {self.accuracy:.4f}")
        print(f"Number of features: {len(self.feature_names)}")
    
    def predict_single_employee(self, employee_data):
        """Predict performance for a single employee"""
        
        # Convert to DataFrame and ensure feature alignment
        employee_df = pd.DataFrame([employee_data])
        
        # Align features with training data
        employee_df = self._align_features(employee_df)
        
        # Make prediction
        prediction = self.model.predict(employee_df)[0]
        probability = self.model.predict_proba(employee_df)[0]
        
        return prediction, probability
    
    def predict_batch(self, employee_dataframe):
        """Predict performance for multiple employees"""
        
        # Align features
        aligned_df = self._align_features(employee_dataframe)
        
        # Make predictions
        predictions = self.model.predict(aligned_df)
        probabilities = self.model.predict_proba(aligned_df)
        
        # Create results dataframe
        results_df = employee_dataframe.copy()
        results_df['Predicted_Performance'] = predictions
        results_df['Prediction_Confidence'] = np.max(probabilities, axis=1)
        
        # Add probability for each class
        for i, class_label in enumerate(self.model.classes_):
            results_df[f'Prob_Performance_{class_label}'] = probabilities[:, i]
        
        return results_df
    
    def _align_features(self, df):
        """Align input features with training features"""
        
        # Create a dataframe with all expected features
        aligned_df = pd.DataFrame(columns=self.feature_names)
        
        # Fill in available features
        for feature in self.feature_names:
            if feature in df.columns:
                aligned_df[feature] = df[feature]
            else:
                aligned_df[feature] = 0  # Default value for missing features
        
        return aligned_df
    
    def get_feature_importance(self, top_n=10):
        """Get feature importance if available"""
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            
            return importance_df
        else:
            print("Feature importance not available for this model type")
            return None
    
    def analyze_prediction_factors(self, employee_data):
        """Analyze which factors influenced the prediction"""
        
        prediction, probability = self.predict_single_employee(employee_data)
        
        print(f"Predicted Performance Rating: {prediction}")
        print(f"Prediction Probabilities: {dict(zip(self.model.classes_, probability))}")
        
        # Get feature importance for interpretation
        feat_importance = self.get_feature_importance(15)
        
        if feat_importance is not None:
            print(f"\nTop factors influencing predictions:")
            for _, row in feat_importance.iterrows():
                feature_value = employee_data.get(row['feature'], 'N/A')
                print(f"  {row['feature']}: {row['importance']:.4f} (Value: {feature_value})")

# Load the trained model
try:
    predictor = EmployeePerformancePredictor('../models/random_forest_model.pkl')
except:
    print("Model file not found. Please run train_model.ipynb first.")
    # Create a dummy predictor for demonstration
    print("Creating demo predictor...")
    # This would normally load the actual trained model

# Example: Single Employee Prediction
def predict_example_employee():
    """Example of predicting performance for a single employee"""
    
    print("=== SINGLE EMPLOYEE PREDICTION EXAMPLE ===")
    
    # Example employee data (based on feature names from training)
    example_employee = {
        'Age': 35,
        'Gender': 1,
        'DistanceFromHome': 10,
        'EmpEducationLevel': 3,
        'EmpEnvironmentSatisfaction': 4,
        'EmpHourlyRate': 65,
        'EmpJobInvolvement': 3,
        'EmpJobLevel': 2,
        'EmpJobSatisfaction': 4,
        'NumCompaniesWorked': 2,
        'OverTime': 0,
        'EmpLastSalaryHikePercent': 15,
        'EmpRelationshipSatisfaction': 4,
        'TotalWorkExperienceInYears': 8,
        'TrainingTimesLastYear': 2,
        'EmpWorkLifeBalance': 3,
        'ExperienceYearsAtThisCompany': 5,
        'ExperienceYearsInCurrentRole': 3,
        'YearsSinceLastPromotion': 2,
        'YearsWithCurrManager': 2,
        'Attrition': 0,
        'CareerStagnation': 0.1,
        'OverallSatisfaction': 4.0,
        'ExperienceDiversity': 0.2,
        'WorkPressure': 0
    }
    
    # Add some department and education encodings
    example_employee['EducationBackground_Life Sciences'] = 1
    example_employee['EducationBackground_Medical'] = 0
    example_employee['EducationBackground_Marketing'] = 0
    example_employee['MaritalStatus_Married'] = 1
    example_employee['MaritalStatus_Single'] = 0
    example_employee['EmpDepartment_Sales'] = 1
    example_employee['EmpDepartment_Development'] = 0
    example_employee['BusinessTravelFrequency_Travel_Rarely'] = 1
    
    prediction, probability = predictor.predict_single_employee(example_employee)
    
    print(f"\nPrediction Results:")
    print(f"Performance Rating: {prediction}")
    print(f"Confidence: {max(probability):.2%}")
    
    # Analyze influencing factors
    predictor.analyze_prediction_factors(example_employee)
    
    return example_employee, prediction, probability

# Run example prediction
example_data, pred, prob = predict_example_employee()

# Batch Prediction Example
def batch_prediction_example():
    """Example of batch prediction for multiple employees"""
    
    print("\n=== BATCH PREDICTION EXAMPLE ===")
    
    # Create sample employee data
    num_employees = 10
    sample_employees = []
    
    for i in range(num_employees):
        employee = {
            'EmpNumber': f'E200{2000 + i}',
            'Age': np.random.randint(25, 55),
            'Gender': np.random.choice([0, 1]),
            'EmpEnvironmentSatisfaction': np.random.randint(1, 5),
            'EmpJobSatisfaction': np.random.randint(1, 5),
            'YearsSinceLastPromotion': np.random.randint(0, 8),
            'EmpWorkLifeBalance': np.random.randint(1, 5),
            'OverTime': np.random.choice([0, 1]),
            'EmpLastSalaryHikePercent': np.random.randint(12, 20),
            'TotalWorkExperienceInYears': np.random.randint(2, 20),
            'Attrition': 0
        }
        
        # Add some encoded features
        employee['EducationBackground_Life Sciences'] = 1
        employee['MaritalStatus_Married'] = 1
        employee['EmpDepartment_Sales'] = 1
        employee['BusinessTravelFrequency_Travel_Rarely'] = 1
        
        sample_employees.append(employee)
    
    # Convert to DataFrame
    employees_df = pd.DataFrame(sample_employees)
    
    # Make predictions
    results_df = predictor.predict_batch(employees_df)
    
    print("Batch Prediction Results:")
    print(results_df[['EmpNumber', 'Predicted_Performance', 'Prediction_Confidence']].head())
    
    # Summary statistics
    print(f"\nBatch Prediction Summary:")
    print(f"Average Predicted Performance: {results_df['Predicted_Performance'].mean():.2f}")
    print(f"Average Confidence: {results_df['Prediction_Confidence'].mean():.2%}")
    
    # Performance distribution
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 2, 1)
    results_df['Predicted_Performance'].value_counts().sort_index().plot(kind='bar')
    plt.title('Predicted Performance Distribution')
    plt.xlabel('Performance Rating')
    plt.ylabel('Count')
    
    plt.subplot(1, 2, 2)
    plt.hist(results_df['Prediction_Confidence'], bins=10, edgecolor='black')
    plt.title('Prediction Confidence Distribution')
    plt.xlabel('Confidence Score')
    plt.ylabel('Count')
    
    plt.tight_layout()
    plt.show()
    
    return results_df

# Run batch prediction example
batch_results = batch_prediction_example()

# Feature Importance Visualization
def visualize_feature_importance():
    """Visualize feature importance from the trained model"""
    
    print("\n=== FEATURE IMPORTANCE VISUALIZATION ===")
    
    importance_df = predictor.get_feature_importance(15)
    
    if importance_df is not None:
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, y='feature', x='importance')
        plt.title('Top 15 Feature Importances for Performance Prediction')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.show()
        
        print("Top 5 Most Important Features:")
        for i, row in importance_df.head().iterrows():
            print(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")

visualize_feature_importance()

# Performance Analysis by Department
def analyze_department_performance():
    """Analyze predicted performance across departments"""
    
    print("\n=== DEPARTMENT-WISE PERFORMANCE ANALYSIS ===")
    
    # Create sample data with different departments
    departments = ['Sales', 'Development', 'Research & Development', 'Human Resources']
    dept_data = []
    
    for dept in departments:
        for i in range(5):  # 5 employees per department
            employee = {
                'Age': np.random.randint(25, 50),
                'EmpEnvironmentSatisfaction': np.random.randint(2, 5),
                'EmpJobSatisfaction': np.random.randint(2, 5),
                'YearsSinceLastPromotion': np.random.randint(0, 5),
                'EmpWorkLifeBalance': np.random.randint(2, 5),
                f'EmpDepartment_{dept}': 1
            }
            
            # Set other departments to 0
            for other_dept in departments:
                if other_dept != dept:
                    employee[f'EmpDepartment_{other_dept}'] = 0
            
            dept_data.append(employee)
    
    dept_df = pd.DataFrame(dept_data)
    predictions_df = predictor.predict_batch(dept_df)
    
    # Add department information
    predictions_df['Department'] = ''
    for dept in departments:
        mask = dept_df[f'EmpDepartment_{dept}'] == 1
        predictions_df.loc[mask, 'Department'] = dept
    
    # Analyze by department
    dept_summary = predictions_df.groupby('Department').agg({
        'Predicted_Performance': ['mean', 'std', 'count'],
        'Prediction_Confidence': 'mean'
    }).round(3)
    
    print("Department-wise Performance Summary:")
    print(dept_summary)
    
    # Visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 2, 1)
    dept_performance = predictions_df.groupby('Department')['Predicted_Performance'].mean()
    dept_performance.plot(kind='bar')
    plt.title('Average Predicted Performance by Department')
    plt.ylabel('Performance Rating')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    dept_confidence = predictions_df.groupby('Department')['Prediction_Confidence'].mean()
    dept_confidence.plot(kind='bar', color='orange')
    plt.title('Average Prediction Confidence by Department')
    plt.ylabel('Confidence Score')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    return predictions_df

# Run department analysis
dept_predictions = analyze_department_performance()

print("\n=== PREDICTION SYSTEM READY ===")
print("The employee performance prediction system is successfully loaded and tested.")
print("You can use this system to:")
print("1. Predict performance for individual employees")
print("2. Analyze performance for groups of employees")
print("3. Identify key factors affecting performance")
print("4. Make data-driven hiring and development decisions")