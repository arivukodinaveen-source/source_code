
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def get_processed_data(filepath="baldness_dataset.csv"):
    df = pd.read_csv(filepath)
    
    # Identify column types
    categorical_cols = ['Genetics', 'Hormonal Changes', 'Medical Conditions', 
                        'Medications & Treatments', 'Nutritional Deficiencies', 
                        'Poor Hair Care Habits', 'Environmental Factors', 
                        'Smoking', 'Weight Loss', 'Stress'] # Stress is ordinal but treating as cat for TabTransformer
    
    numerical_cols = ['Age']
    target_col = 'Baldness'
    
    # 1. Impute (Mode/Mean) - Simulation
    for col in categorical_cols:
        df[col] = df[col].astype(str).fillna(df[col].mode()[0])
    
    # 2. Label Encoding for Categoricals (Preserve Indices)
    cat_cardinalities = []
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        # Add 1 for unknown class if needed in future, but for now fixed
        cat_cardinalities.append(len(le.classes_))
        
    # 3. Scaling for Numericals
    scaler = MinMaxScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # 4. Return Separate Arrays
    X_cat = df[categorical_cols].values.astype(np.int64)
    X_cont = df[numerical_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    
    return X_cat, X_cont, y, cat_cardinalities, numerical_cols

def build_graph_adjacency(X_cat, X_cont, threshold=0.1):
    # Construct adjacency based on correlation of all features.
    # We need to temporarily combine them to calculate correlation.
    
    # Combine
    X_combined = np.hstack([X_cat, X_cont])
    df_features = pd.DataFrame(X_combined)
    corr_matrix = df_features.corr().abs()
    
    adj = (corr_matrix > threshold).astype(float)
    np.fill_diagonal(adj.values, 1.0)
    
    return torch.tensor(adj.values, dtype=torch.float32)

if __name__ == "__main__":
    X_cat, X_cont, y, cards, nums = get_processed_data()
    print("Categorical Shape:", X_cat.shape)
    print("Continuous Shape:", X_cont.shape)
    print("Cardinalities:", cards)
    adj = build_graph_adjacency(X_cat, X_cont)
    print("Adjacency Matrix Shape:", adj.shape)
