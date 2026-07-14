
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj):
        # x: [batch, num_nodes, in_features]
        out = self.linear(x)
        out = torch.matmul(adj.unsqueeze(0), out) # Broadcast adj
        return F.relu(out)

class TabTransformerMethod(nn.Module):
    def __init__(self, cat_cardinalities, num_continuous, d_model=32, nhead=4, num_layers=2, gnn_hidden=32):
        super(TabTransformerMethod, self).__init__()
        
        # 1. Embeddings for Categoricals
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, d_model) for card in cat_cardinalities
        ])
        
        # 2. Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=64, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. Continuous Projection (for GNN node consistency)
        # We project each continuous feature to d_model so it can be a node in GNN
        self.cont_projection = nn.Linear(1, d_model)
        
        # 4. GNN Branch
        self.gnn = GCNLayer(d_model, gnn_hidden)
        
        # 5. Fusion & Classifier
        num_cat = len(cat_cardinalities)
        num_features = num_cat + num_continuous
        
        # Fusion dim: (num_features * d_model from transformer/proj) + (num_features * gnn_hidden)
        # Note: Standard TabTransformer only uses Transformer output for cats + raw cont.
        # But we are doing "TransBaldNet" which implies mixing them.
        # We will concatenate:
        # - Transformer Output (Categories) [batch, num_cat, d_model]
        # - Projected Continuous [batch, num_cont, d_model]
        # - GNN Output [batch, num_features, gnn_hidden]
        
        self.fusion_dim = (num_features * d_model) + (num_features * gnn_hidden)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x_cat, x_cont, adj):
        # x_cat: [batch, num_cat]
        # x_cont: [batch, num_cont]
        
        batch_size = x_cat.size(0)
        
        # 1. Embed Categoricals -> [batch, num_cat, d_model]
        cat_embs = []
        for i, emb_layer in enumerate(self.cat_embeddings):
            cat_embs.append(emb_layer(x_cat[:, i]))
        x_cat_emb = torch.stack(cat_embs, dim=1)
        
        # 2. Transformer on Categoricals
        x_cat_trans = self.transformer(x_cat_emb) # [batch, num_cat, d_model]
        
        # 3. Project Continuous -> [batch, num_cont, d_model]
        # x_cont needs unsqueeze to apply linear per feature? 
        # Actually simplest is: [batch, num_cont, 1] -> Linear -> [batch, num_cont, d_model]
        x_cont_reshaped = x_cont.unsqueeze(-1)
        x_cont_emb = self.cont_projection(x_cont_reshaped)
        
        # 4. Prepare GNN Input (All nodes)
        # Nodes = [Cat Features, Cont Features]
        all_nodes_emb = torch.cat([x_cat_trans, x_cont_emb], dim=1) # [batch, num_totals, d_model]
        
        # 5. GNN
        gnn_out = self.gnn(all_nodes_emb, adj) # [batch, num_totals, gnn_hidden]
        
        # 6. Flatten & Fuse
        # We use 'all_nodes_emb' as the "Transformer/Base" branch representation + GNN output
        # (Note: TabTransformer usually doesn't pass continuous through Transformer, so we kept them separate till here)
        
        flat_base = all_nodes_emb.reshape(batch_size, -1)
        flat_gnn = gnn_out.reshape(batch_size, -1)
        
        fused = torch.cat([flat_base, flat_gnn], dim=1)
        
        return self.classifier(fused)
