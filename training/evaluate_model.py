import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

# Define Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
VIS_DIR = os.path.join(BASE_DIR, 'visualizations')

os.makedirs(VIS_DIR, exist_ok=True)

def evaluate():
    print("Loading test dataset and serialized models...")
    test_data = joblib.load(os.path.join(MODEL_DIR, 'test_dataset.pkl'))
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    preprocessor = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
    lr_model = joblib.load(os.path.join(MODEL_DIR, 'logistic_regression.pkl'))
    dt_model = joblib.load(os.path.join(MODEL_DIR, 'decision_tree.pkl'))
    best_model = joblib.load(os.path.join(MODEL_DIR, 'churn_model.pkl'))
    feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
    
    # Check meta to know which model is selected
    with open(os.path.join(MODEL_DIR, 'model_meta.txt'), 'r') as f:
        meta_lines = f.readlines()
    meta = {}
    for line in meta_lines:
        k, v = line.strip().split(':')
        meta[k] = v
    best_model_name = meta.get('best_model', 'Logistic Regression')
    
    # Process test data
    X_test_processed = preprocessor.transform(X_test)
    
    # Evaluate models
    metrics = {}
    
    for name, model in [("Logistic Regression", lr_model), ("Decision Tree", dt_model)]:
        preds = model.predict(X_test_processed)
        probs = model.predict_proba(X_test_processed)[:, 1]
        
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds)),
            "recall": float(recall_score(y_test, preds)),
            "f1_score": float(f1_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, probs))
        }
    
    print("\n================ MODEL EVALUATION METRICS ================")
    for model_name, m in metrics.items():
        print(f"\nModel: {model_name}")
        print(f"  Accuracy:  {m['accuracy']:.4f}")
        print(f"  Precision: {m['precision']:.4f}")
        print(f"  Recall:    {m['recall']:.4f}")
        print(f"  F1-Score:  {m['f1_score']:.4f}")
        print(f"  ROC-AUC:   {m['roc_auc']:.4f}")
    print("==========================================================")
    
    # Save metrics to JSON for the Flask dashboard to consume
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved evaluation metrics to '{os.path.join(MODEL_DIR, 'metrics.json')}'")
    
    # Colors for plots
    colors = ["#2b5c8f", "#d95f02"]
    
    # 1. Confusion Matrix for selected best model
    print(f"Generating confusion matrix for {best_model_name}...")
    best_model_processed_preds = best_model.predict(X_test_processed)
    cm = confusion_matrix(y_test, best_model_processed_preds)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Likely to Stay', 'Likely to Churn'],
                yticklabels=['Stayed', 'Churned'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title(f'Confusion Matrix ({best_model_name})', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    
    # 2. ROC Curve comparison
    print("Generating ROC Curve comparison...")
    plt.figure(figsize=(8, 6))
    
    for name, model in [("Logistic Regression", lr_model), ("Decision Tree", dt_model)]:
        probs = model.predict_proba(X_test_processed)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_score = metrics[name]["roc_auc"]
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})", linewidth=2)
        
    plt.plot([0, 1], [0, 1], 'k--', label="Random Guess (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'roc_curve.png'), dpi=150)
    plt.close()
    
    # 3. Feature Importance/Association Plot (top 10 factors)
    print("Generating feature importance/coefficients visualization...")
    if best_model_name == "Logistic Regression":
        # Log odds coefficients
        coefs = best_model.coef_[0]
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Value': coefs,
            'AbsValue': np.abs(coefs)
        })
        # Sort by absolute coefficient size
        importance_df = importance_df.sort_values(by='AbsValue', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        # Color positive coefficients blue/green, negative red/orange
        importance_df['Direction'] = np.where(importance_df['Value'] >= 0, 'Increases Churn Risk', 'Decreases Churn Risk')
        
        palette_map = {'Increases Churn Risk': '#d95f02', 'Decreases Churn Risk': '#2b5c8f'}
        sns.barplot(
            x='Value', y='Feature', data=importance_df,
            hue='Direction', palette=palette_map, dodge=False
        )
        plt.title('Top 10 Predictive Factors (Logistic Regression Coefficients)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Coefficient Value (Impact on Log-Odds of Churn)', fontsize=12)
        plt.ylabel('Feature Name', fontsize=12)
        plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
        plt.legend(title="Churn Impact", loc="lower right")
        
    else:  # Decision Tree
        importances = best_model.feature_importances_
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Value': importances
        })
        importance_df = importance_df.sort_values(by='Value', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Value', y='Feature', data=importance_df, color='#2b5c8f')
        plt.title('Top 10 Feature Importances (Decision Tree)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Relative Importance Score', fontsize=12)
        plt.ylabel('Feature Name', fontsize=12)
        
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'feature_importance.png'), dpi=150)
    plt.close()
    
    print("Evaluation completed. Plots saved successfully in 'visualizations/' folder.")

if __name__ == "__main__":
    evaluate()
