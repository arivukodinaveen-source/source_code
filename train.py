
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import numpy as np

from preprocess import get_processed_data, build_graph_adjacency
from model import TabTransformerMethod

def train_model(config=None):
    # Default Config
    if config is None:
        config = {
            'lr': 0.001,
            'weight_decay': 1e-4,
            'd_model': 32,
            'gnn_hidden': 16,
            'dropout': 0.1,
            'epochs': 10 # Reduced for debugging speed, increase for real training
        }

    # 1. Prepare Data
    print("Loading and Preprocessing Data...")
    # New signature: X_cat, X_cont, y, cards, nums
    X_cat, X_cont, y, cards, num_cols = get_processed_data()
    
    # Split
    # We need to split both X_cat and X_cont
    indices = np.arange(len(y))
    X_cat_train, X_cat_test, X_cont_train, X_cont_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_cat, X_cont, y, indices, test_size=0.2, random_state=42
    )
    
    # Adjacency Matrix
    # We should honestly build the graph only on Training data to prevent leakage, OR build full graph and mask.
    # For simplicity here, we build graph on Training data nodes only.
    print("Building Feature Graph...")
    adj = build_graph_adjacency(X_cat_train, X_cont_train, threshold=0.05)
    
    # Convert to Tensors
    X_cat_train = torch.tensor(X_cat_train, dtype=torch.long)
    X_cont_train = torch.tensor(X_cont_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    
    X_cat_test = torch.tensor(X_cat_test, dtype=torch.long)
    X_cont_test = torch.tensor(X_cont_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # Move to Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    X_cat_train, X_cont_train, y_train = X_cat_train.to(device), X_cont_train.to(device), y_train.to(device)
    X_cat_test, X_cont_test, y_test = X_cat_test.to(device), X_cont_test.to(device), y_test.to(device)
    adj = adj.to(device)
    
    # 2. Initialize Model
    # cards contains cardinalities of cat features
    num_continuous = X_cont_train.shape[1]
    
    # Ensure dimensions are integers
    d_model = int(config.get('d_model', 32))
    gnn_hidden = int(config.get('gnn_hidden', 16))
    
    model = TabTransformerMethod(
        cat_cardinalities=cards, 
        num_continuous=num_continuous, 
        d_model=d_model, 
        nhead=2, 
        gnn_hidden=gnn_hidden
    ).to(device)
    
    criterion = nn.BCELoss()
    lr = config.get('lr', 0.001)
    weight_decay = config.get('weight_decay', 1e-4)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) # AdamW
    
    # 3. Training Loop
    epochs = int(config.get('epochs', 50))
    batch_size = 64
    
    print("Starting Training...")
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(X_cat_train.size(0))
        epoch_loss = 0
        
        for i in range(0, X_cat_train.size(0), batch_size):
            indices = perm[i:i+batch_size]
            
            batch_cat = X_cat_train[indices]
            batch_cont = X_cont_train[indices]
            batch_y = y_train[indices]
            
            optimizer.zero_grad()
            outputs = model(batch_cat, batch_cont, adj)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(X_cat_train)*batch_size:.4f}")

    # 4. Evaluation
    print("Evaluating...")
    model.eval()
    with torch.no_grad():
        outputs = model(X_cat_test, X_cont_test, adj)
        preds = (outputs > 0.5).float()
        
        y_test_np = y_test.cpu().numpy()
        preds_np = preds.cpu().numpy()
        
        acc = accuracy_score(y_test_np, preds_np)
        
    print("-" * 20)
    print(f"Test Accuracy: {acc:.4f}")
    print("-" * 20)
    # After computing test accuracy, save the model
    torch.save(model.state_dict(), "best_model.pth")
    print("Model saved as best_model.pth")
    # Return negative accuracy for minimization (or loss)
    return -acc

if __name__ == "__main__":
    train_model()
