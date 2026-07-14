from amro_optimizer import AMRO
from train import train_model
import numpy as np

def objective_function(params):
    """
    Mapping parameters to train_model config.
    Params: [lr, weight_decay, d_model, gnn_hidden]
    """
    # Map continuous params to discrete/log scale if needed
    lr = params[0] # Log scale handled by bounds? No, let's just use linear for now or 10**x
    weight_decay = params[1]
    d_model = int(params[2])
    gnn_hidden = int(params[3])
    
    print(f"\nEvaluating with: lr={lr:.5f}, wd={weight_decay:.5f}, d_model={d_model}, gnn_hidden={gnn_hidden}")
    
    config = {
        'lr': lr,
        'weight_decay': weight_decay,
        'd_model': d_model,
        'gnn_hidden': gnn_hidden,
        'epochs': 5, # Low epochs for fast optimization cycle
        'dropout': 0.1
    }
    
    # train_model returns negative accuracy (since we minimize)
    try:
        score = train_model(config)
    except Exception as e:
        print(f"Training failed with params {params}: {e}")
        score = 0.0 # High penalty
        
    print(f"Result: {score}")
    return score

if __name__ == "__main__":
    # Define bounds
    # lr: [1e-4, 1e-2]
    # weight_decay: [1e-5, 1e-3]
    # d_model: [16, 64]
    # gnn_hidden: [8, 32]
    
    bounds = [
        (0.0001, 0.01), # lr
        (0.00001, 0.001), # weight_decay
        (16, 64.99), # d_model (will be int casted)
        (8, 32.99)   # gnn_hidden
    ]
    
    optimizer = AMRO(objective_function, bounds, pop_size=3, max_iter=3)
    
    print("Starting Hyperparameter Optimization with A-MRO...")
    best_params, best_score = optimizer.optimize()
    
    print("\n" + "="*30)
    print("Optimization Completed!")
    print(f"Best Accuracy: {-best_score:.4f}")
    print(f"Best Parameters:")
    print(f"  Learning Rate: {best_params[0]:.6f}")
    print(f"  Weight Decay:  {best_params[1]:.6f}")
    print(f"  d_model:       {int(best_params[2])}")
    print(f"  gnn_hidden:    {int(best_params[3])}")
    print("="*30)
