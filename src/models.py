import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from src import config
except ImportError:
    import config

class TrafficDemandDataset(Dataset):
    """
    Custom PyTorch Dataset for loading categorical embedding features,
    continuous scaled features, and the target demand labels.
    """
    def __init__(self, df, cat_cols, cont_cols, target_col=None):
        self.cat_data  = df[cat_cols].values.astype(np.int64)
        self.cont_data = df[cont_cols].values.astype(np.float32)
        self.labels    = (
            df[target_col].values.astype(np.float32)
            if target_col else np.zeros(len(df), dtype=np.float32)
        )
        
    def __len__(self): 
        return len(self.cat_data)
        
    def __getitem__(self, idx): 
        return self.cat_data[idx], self.cont_data[idx], self.labels[idx]


class EmbeddingTabularNet(nn.Module):
    """
    Tabular Neural Network combining learned categorical embeddings 
    with continuous input features, using GELU activations, batch normalization,
    dropout, and residual projection connections.
    """
    def __init__(self, embed_config, n_continuous):
        super().__init__()
        self.embed_layers = nn.ModuleList(
            [nn.Embedding(vocab, dim) for vocab, dim in embed_config]
        )
        in_dim = sum(d for _, d in embed_config) + n_continuous
        
        self.block1 = nn.Sequential(
            nn.Linear(in_dim, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(0.35)
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.BatchNorm1d(128), nn.Dropout(0.25)
        )
        self.skip_proj = nn.Linear(256, 128)  # Skip/residual projection
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, x_cat, x_cont):
        emb = torch.cat([layer(x_cat[:, i]) for i, layer in enumerate(self.embed_layers)], dim=1)
        x   = torch.cat([emb, x_cont], dim=1)
        b1  = self.block1(x)
        b2  = self.block2(b1) + self.skip_proj(b1)  # Residual connection
        return self.head(b2)


def train_nn_one_fold(train_df, val_df, test_df, cat_cols, cont_cols,
                      embed_config, device, demand_scaler, n_epochs=config.NN_EPOCHS,
                      batch_size=config.NN_BATCH_SIZE, lr=config.NN_LR):
    """
    Trains one fold of the neural network and returns predictions 
    for the validation split and the test dataset.
    """
    tr_ds  = TrafficDemandDataset(train_df, cat_cols, cont_cols, 'demand_scaled')
    val_ds = TrafficDemandDataset(val_df,   cat_cols, cont_cols, 'demand_scaled')
    te_ds  = TrafficDemandDataset(test_df,  cat_cols, cont_cols)
    
    tr_loader  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    te_loader  = DataLoader(te_ds,  batch_size=batch_size, shuffle=False)
    
    model = EmbeddingTabularNet(embed_config, len(cont_cols)).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-5)
    loss_fn = nn.HuberLoss(delta=0.5)
    
    for _ in range(n_epochs):
        model.train()
        for x_cat, x_cont, y in tr_loader:
            x_cat, x_cont, y = x_cat.to(device), x_cont.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x_cat, x_cont).squeeze(), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    
    def predict(loader):
        model.eval()
        preds = []
        with torch.no_grad():
            for x_cat, x_cont, _ in loader:
                # Handle cases where batch size is 1 or empty dimension
                out = model(x_cat.to(device), x_cont.to(device)).squeeze()
                if out.dim() == 0:
                    out = out.unsqueeze(0)
                preds.extend(out.cpu().numpy())
        return demand_scaler.inverse_transform(
            np.array(preds).reshape(-1, 1)
        ).flatten()
    
    return predict(val_loader), predict(te_loader)
