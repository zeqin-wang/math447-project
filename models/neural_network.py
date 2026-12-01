"""Jacob's module. One-hidden-layer ReLU MLP with mini-batch SGD."""
from copy import deepcopy

import torch
from torch import nn


class BinaryMLP(nn.Module):
    def __init__(self, dimension, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dimension, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)

    @torch.inference_mode()
    def predict(self, x):
        return (self(torch.from_numpy(x)) >= 0).long().numpy()


@torch.inference_mode()
def scores(model, x, y, criterion):
    logits = model(x)
    return criterion(logits, y).item(), ((logits >= 0) == y.bool()).float().mean().item()


def fit(x_train, y_train, x_val, y_val, config, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(x_train)
    y = torch.from_numpy(y_train).float()
    vx = torch.from_numpy(x_val)
    vy = torch.from_numpy(y_val).float()
    model = BinaryMLP(x.shape[1], config["width"])
    criterion = nn.BCEWithLogitsLoss()
    weights = [p for p in model.parameters() if p.ndim == 2]
    biases = [p for p in model.parameters() if p.ndim == 1]
    optimizer = torch.optim.SGD(
        [{"params": weights, "weight_decay": config["l2"]}, {"params": biases}],
        lr=0.03, momentum=0.9,
    )
    best_loss = float("inf")
    history = []
    for epoch in range(1, 51):
        model.train()
        for rows in torch.randperm(len(x), generator=generator).split(128):
            optimizer.zero_grad()
            criterion(model(x[rows]), y[rows]).backward()
            optimizer.step()
        model.eval()
        train_bce, train_acc = scores(model, x, y, criterion)
        val_bce, val_acc = scores(model, vx, vy, criterion)
        history.append(dict(epoch=epoch, train_bce=train_bce, val_bce=val_bce,
                            train_acc=train_acc, val_acc=val_acc))
        if val_bce < best_loss:
            best_loss = val_bce
            best_weights, checkpoint = deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_weights)
    model.history, model.checkpoint, model.epochs = history, checkpoint, len(history)
    model.details = {"checkpoint": checkpoint,
                     "parameters": sum(p.numel() for p in model.parameters())}
    return model
