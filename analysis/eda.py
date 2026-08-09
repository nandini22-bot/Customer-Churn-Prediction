import os
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set the backend to Agg to avoid GUI popups in headless environments
import matplotlib.pyplot as plt
import seaborn as sns

# Define Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
DATASET_PATH = os.path.join(DATASET_DIR, 'customer_churn.csv')
VIS_DIR = os.path.join(BASE_DIR, 'visualizations')

# Create directories if they do not exist
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Dataset URL
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def download_dataset():
    """Downloads the IBM Telco Customer Churn dataset if not already present."""
    if not os.path.exists(DATASET_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        response = requests.get(DATASET_URL)
        if response.status_code == 200:
            with open(DATASET_PATH, 'wb') as f:
                f.write(response.content)
            print(f"Dataset downloaded successfully and saved to {DATASET_PATH}")
        else:
            raise Exception(f"Failed to download dataset. HTTP Status: {response.status_code}")
    else:
        print("Dataset already exists locally.")

def perform_eda():
    """Performs Exploratory Data Analysis and generates visualizations."""
    print("Loading dataset for EDA...")
    df = pd.read_csv(DATASET_PATH)
    
    print("\n--- Dataset Info ---")
    print(df.info())
    
    print("\n--- Summary Statistics (Numeric) ---")
    print(df.describe())
    
    print("\n--- Missing Values Check ---")
    print(df.isnull().sum())
    
    # Handle TotalCharges empty strings
    # TotalCharges is object type because it has spaces for new customers (tenure = 0)
    print("\nProcessing TotalCharges field...")
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    num_missing_total_charges = df['TotalCharges'].isnull().sum()
    print(f"Found {num_missing_total_charges} empty spaces in TotalCharges. Converting to float...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Drop rows with null TotalCharges for EDA plotting
    df = df.dropna(subset=['TotalCharges'])
    
    # Core statistics
    churn_counts = df['Churn'].value_counts()
    churn_rate = churn_counts.get('Yes', 0) / len(df) * 100
    print(f"\nOverall Churn Rate: {churn_rate:.2f}% (Yes: {churn_counts.get('Yes', 0)}, No: {churn_counts.get('No', 0)})")
    
    # Palette configuration
    # Blue/White professional analytics theme
    primary_color = "#1f77b4"  # Muted blue
    secondary_color = "#aec7e8"  # Light blue
    accent_color = "#ff7f0e"  # Accent orange (for churned to stand out)
    colors = ["#2b5c8f", "#d95f02"]  # Blue for No, Red/Orange for Yes
    sns.set_theme(style="whitegrid")
    
    # 1. Churn Distribution Plot
    print("Generating Churn Distribution plot...")
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x='Churn', data=df, palette=colors)
    plt.title('Overall Customer Churn Distribution', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Churned (Left Service)', fontsize=12)
    plt.ylabel('Count of Customers', fontsize=12)
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        ax.text(p.get_x() + p.get_width()/2., height + 100, f'{height}\n({height/len(df)*100:.1f}%)',
                ha="center", va="bottom", fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_distribution.png'), dpi=150)
    plt.close()
    
    # 2. Churn by Contract Type
    print("Generating Churn by Contract Type plot...")
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x='Contract', hue='Churn', data=df, palette=colors)
    plt.title('Churn Rate by Contract Type', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Contract Type', fontsize=12)
    plt.ylabel('Count of Customers', fontsize=12)
    plt.legend(title='Churn', labels=['Stayed (No)', 'Churned (Yes)'])
    
    # Calculate percentage annotation for contract types
    contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
    print("\nChurn Rate by Contract Type (%):")
    print(contract_churn)
    
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_by_contract.png'), dpi=150)
    plt.close()
    
    # 3. Churn by Tenure (KDE Plot)
    print("Generating Churn by Tenure plot...")
    plt.figure(figsize=(9, 5))
    sns.kdeplot(data=df, x='tenure', hue='Churn', common_norm=False, fill=True, palette=colors, alpha=0.5, linewidth=2)
    plt.title('Customer Tenure Distribution by Churn Status', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Tenure (Months)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(title='Churn', labels=['Churned (Yes)', 'Stayed (No)'])
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_by_tenure.png'), dpi=150)
    plt.close()

    # 4. Churn by Monthly Charges (KDE Plot)
    print("Generating Churn by Monthly Charges plot...")
    plt.figure(figsize=(9, 5))
    sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', common_norm=False, fill=True, palette=colors, alpha=0.5, linewidth=2)
    plt.title('Monthly Charges Distribution by Churn Status', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Monthly Charges ($)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(title='Churn', labels=['Churned (Yes)', 'Stayed (No)'])
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_by_monthly_charges.png'), dpi=150)
    plt.close()

    # 5. Churn by Internet Service Type
    print("Generating Churn by Internet Service plot...")
    plt.figure(figsize=(8, 5))
    sns.countplot(x='InternetService', hue='Churn', data=df, palette=colors)
    plt.title('Churn by Internet Service Type', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Internet Service Type', fontsize=12)
    plt.ylabel('Count of Customers', fontsize=12)
    plt.legend(title='Churn', labels=['Stayed (No)', 'Churned (Yes)'])
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_by_internet.png'), dpi=150)
    plt.close()

    # 6. Churn by Payment Method
    print("Generating Churn by Payment Method plot...")
    plt.figure(figsize=(10, 5))
    sns.countplot(x='PaymentMethod', hue='Churn', data=df, palette=colors)
    plt.title('Churn by Payment Method', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Payment Method', fontsize=12)
    plt.ylabel('Count of Customers', fontsize=12)
    plt.xticks(rotation=15)
    plt.legend(title='Churn', labels=['Stayed (No)', 'Churned (Yes)'])
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, 'churn_by_payment_method.png'), dpi=150)
    plt.close()

    print("EDA completed. Visualizations saved successfully in 'visualizations/' folder.")

if __name__ == "__main__":
    download_dataset()
    perform_eda()
