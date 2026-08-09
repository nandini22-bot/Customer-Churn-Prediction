import os
import joblib
import pandas as pd
import numpy as np
import sklearn
from packaging import version
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

# Define Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'customer_churn.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'model')

os.makedirs(MODEL_DIR, exist_ok=True)

def train_pipeline():
    print("Loading dataset for training...")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}. Please run the EDA script first to download it.")
        
    df = pd.read_csv(DATASET_PATH)
    
    # 1. Clean Data
    print("Cleaning dataset...")
    # Convert CustomerID to index or drop it
    df = df.drop(columns=['customerID'], errors='ignore')
    
    # Convert TotalCharges to float, coerce empty spaces to NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
    
    # Drop rows with missing TotalCharges (around 11 rows)
    df = df.dropna(subset=['TotalCharges'])
    
    # 2. Separate target and features
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 3. Identify feature types
    # Ensure SeniorCitizen is treated as categorical (it takes values 0 and 1)
    X['SeniorCitizen'] = X['SeniorCitizen'].astype(str)
    
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_cols = [col for col in X.columns if col not in numerical_cols]
    
    print(f"Features list: {list(X.columns)}")
    print(f"Numerical columns: {numerical_cols}")
    print(f"Categorical columns: {categorical_cols}")
    
    # 4. Stratified Train-Test Split (reproducible with random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Save the test set split to evaluate later or verify
    # To keep things simple and secure, we'll serialize the test sets as well.
    test_data = {'X_test': X_test, 'y_test': y_test}
    joblib.dump(test_data, os.path.join(MODEL_DIR, 'test_dataset.pkl'))
    
    # 5. Build Preprocessing Pipeline
    # Check scikit-learn version for sparse vs sparse_output
    if version.parse(sklearn.__version__) >= version.parse("1.2.0"):
        ohe = OneHotEncoder(drop='first', sparse_output=False)
    else:
        ohe = OneHotEncoder(drop='first', sparse=False)
        
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', ohe, categorical_cols)
        ],
        remainder='drop'
    )
    
    # 6. Fit Preprocessor only on Training Data to avoid leakage
    print("Fitting preprocessor on training data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after transformation (useful for feature importances)
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_cols = cat_encoder.get_feature_names_out(categorical_cols)
    feature_names = list(numerical_cols) + list(encoded_cat_cols)
    
    # Save feature names list
    joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.pkl'))
    
    # 7. Train Models
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_processed, y_train)
    
    print("Training Decision Tree Classifier...")
    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(X_train_processed, y_train)
    
    # 8. Evaluate on Test Set to select the best model
    lr_preds = lr_model.predict(X_test_processed)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_f1 = f1_score(y_test, lr_preds)
    
    dt_preds = dt_model.predict(X_test_processed)
    dt_acc = accuracy_score(y_test, dt_preds)
    dt_f1 = f1_score(y_test, dt_preds)
    
    print("\n--- Initial Model Comparison on Test Set ---")
    print(f"Logistic Regression - Accuracy: {lr_acc:.4f}, F1-score: {lr_f1:.4f}")
    print(f"Decision Tree       - Accuracy: {dt_acc:.4f}, F1-score: {dt_f1:.4f}")
    
    # Select best model based on F1-score (or accuracy as a fallback)
    best_model_name = "Logistic Regression"
    best_model = lr_model
    if dt_f1 > lr_f1:
        best_model_name = "Decision Tree"
        best_model = dt_model
        
    print(f"\nSelected Best Model: {best_model_name}")
    
    # 9. Save preprocessing pipeline and models
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor.pkl'))
    joblib.dump(lr_model, os.path.join(MODEL_DIR, 'logistic_regression.pkl'))
    joblib.dump(dt_model, os.path.join(MODEL_DIR, 'decision_tree.pkl'))
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'churn_model.pkl'))
    
    # Save a small text file with training metadata
    with open(os.path.join(MODEL_DIR, 'model_meta.txt'), 'w') as f:
        f.write(f"best_model:{best_model_name}\n")
        f.write(f"lr_accuracy:{lr_acc:.4f}\n")
        f.write(f"lr_f1:{lr_f1:.4f}\n")
        f.write(f"dt_accuracy:{dt_acc:.4f}\n")
        f.write(f"dt_f1:{dt_f1:.4f}\n")
        
    print(f"Models and preprocessor saved in '{MODEL_DIR}/' successfully.")

if __name__ == "__main__":
    train_pipeline()
