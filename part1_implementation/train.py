import os
import math
import yaml
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import WikiTextDataset
from model import TransformerDecoderLM

# Load config
config = yaml.safe_load(open("part1_implementation/config.yaml"))

# Reproducibility
torch.manual_seed(config["training"]["seed"])

# TensorBoard
writer = SummaryWriter()

# Datasets
train_dataset = WikiTextDataset("train", config["model"]["max_len"])
val_dataset = WikiTextDataset("validation", config["model"]["max_len"])

train_loader = DataLoader(
    train_dataset,
    batch_size=config["training"]["batch_size"],
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config["training"]["batch_size"]
)

# Model
model = TransformerDecoderLM(
    vocab_size=50257,
    d_model=config["model"]["d_model"],
    n_heads=config["model"]["n_heads"],
    n_layers=config["model"]["n_layers"],
    max_len=config["model"]["max_len"]
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config["training"]["lr"]
)

loss_fn = torch.nn.CrossEntropyLoss()

best_val_ppl = float("inf")

# Training loop
for epoch in range(config["training"]["epochs"]):
    model.train()
    total_train_loss = 0.0

    for x, y in train_loader:
        logits = model(x)
        loss = loss_fn(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_train_loss += loss.item()

    train_ppl = math.exp(total_train_loss / len(train_loader))
    writer.add_scalar("Perplexity/Train", train_ppl, epoch)

    # Validation
    model.eval()
    total_val_loss =
