import torch
import numpy as np
import shap
import matplotlib.pyplot as plt

from preprocess import get_processed_data, build_graph_adjacency
from model import TabTransformerMethod

# ----------------------------------------------------------------------
# 1. Load and preprocess data (numpy arrays)
# ----------------------------------------------------------------------
X_cat, X_cont, y, cards, num_cols = get_processed_data()

from sklearn.model_selection import train_test_split
X_cat_train, X_cat_test, X_cont_train, X_cont_test, y_train, y_test = train_test_split(
    X_cat, X_cont, y, test_size=0.2, random_state=42
)

# Build adjacency matrix on training data (returns a torch tensor)
adj = build_graph_adjacency(X_cat_train, X_cont_train, threshold=0.05)
adj = adj.cpu()  # ensure it's on CPU

# ----------------------------------------------------------------------
# 2. Load the trained model on CPU
# ----------------------------------------------------------------------
num_continuous = X_cont_train.shape[1]
d_model = 32      # Must match training
gnn_hidden = 16   # Must match training

model = TabTransformerMethod(
    cat_cardinalities=cards,
    num_continuous=num_continuous,
    d_model=d_model,
    nhead=2,
    gnn_hidden=gnn_hidden
)
# Load state dict with map_location to force CPU
model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
model.eval()

# ----------------------------------------------------------------------
# 3. Prediction function (takes numpy, returns numpy)
# ----------------------------------------------------------------------
def predict_fn(X_combined):
    """
    X_combined: numpy array (n_samples, n_features)
    Returns: numpy array of probabilities (n_samples,)
    """
    num_cat = len(cards)
    X_cat_np = X_combined[:, :num_cat].astype(np.int64)
    X_cont_np = X_combined[:, num_cat:].astype(np.float32)

    # Convert to torch tensors (CPU)
    X_cat_t = torch.tensor(X_cat_np, dtype=torch.long)
    X_cont_t = torch.tensor(X_cont_np, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(X_cat_t, X_cont_t, adj)  # adj is on CPU
    return outputs.numpy().flatten()   # already on CPU

# ----------------------------------------------------------------------
# 4. Prepare background and test datasets (numpy arrays)
# ----------------------------------------------------------------------
X_train_combined = np.hstack([X_cat_train, X_cont_train])
X_test_combined = np.hstack([X_cat_test, X_cont_test])

# Background sample (100 random training points)
bg_size = 100
bg_indices = np.random.choice(len(X_train_combined), bg_size, replace=False)
X_bg = X_train_combined[bg_indices]

# Test subset (200 samples)
n_explain = 200
X_test_sub = X_test_combined[:n_explain]

# ----------------------------------------------------------------------
# 5. Create KernelExplainer and compute SHAP values
# ----------------------------------------------------------------------
explainer = shap.KernelExplainer(predict_fn, X_bg)

# Compute SHAP values (nsamples controls trade‑off speed/accuracy)
shap_values = explainer.shap_values(X_test_sub, nsamples=100)

# ----------------------------------------------------------------------
# 6. Feature names
# ----------------------------------------------------------------------
categorical_cols = ['Genetics', 'Hormonal Changes', 'Medical Conditions',
                    'Medications & Treatments', 'Nutritional Deficiencies',
                    'Poor Hair Care Habits', 'Environmental Factors',
                    'Smoking', 'Weight Loss', 'Stress']
numerical_cols = ['Age']
all_feature_names = categorical_cols + numerical_cols

# ----------------------------------------------------------------------
# 7. Generate and save plots
# ----------------------------------------------------------------------
# Summary plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sub, feature_names=all_feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary_plot.png", dpi=300, bbox_inches='tight')
plt.close()

# Bar plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_sub, feature_names=all_feature_names, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_bar_plot.png", dpi=300, bbox_inches='tight')
plt.close()

# Dependence plot for Age (last feature)
age_idx = len(categorical_cols)
plt.figure(figsize=(8, 6))
shap.dependence_plot(age_idx, shap_values, X_test_sub, feature_names=all_feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_dependence_age.png", dpi=300, bbox_inches='tight')
plt.close()

# Dependence plot for Genetics (first feature)
plt.figure(figsize=(8, 6))
shap.dependence_plot(0, shap_values, X_test_sub, feature_names=all_feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_dependence_genetics.png", dpi=300, bbox_inches='tight')
plt.close()

print("SHAP plots saved: shap_summary_plot.png, shap_bar_plot.png, shap_dependence_*.png")