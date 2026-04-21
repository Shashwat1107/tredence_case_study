# Self-Pruning Neural Network for CIFAR-10
# Implementation of learnable gate mechanism for dynamic weight pruning
# Tredence AI Engineering Case Study

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------------------------------
# Requirements:
#   pip install torch torchvision matplotlib numpy
#
# Tested on: Python 3.10+, PyTorch 2.x
# GPU recommended but optional (CPU runs slower on CIFAR-10)
# -------------------------------------------------------


torch.manual_seed(42)  # Fixed seed for reproducibility

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =============================================
# PART 1 - Custom PrunableLinear Layer
# Each weight has an associated gate parameter
# Gate controls whether weight is active or pruned
# =============================================

class PrunableLinear(nn.Module):
    """
    Linear layer with element-wise learnable gates.
    
    Each weight w_ij is multiplied by a gate g_ij = sigmoid(gate_score_ij).
    Gates start near 0.5 and can be pushed to 0 (pruned) or 1 (active)
    through the sparsity regularization term in the loss.
    """
    
    def __init__(self, in_features, out_features):
        super().__init__()
        
        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # Gate scores: learnable parameters that control weight magnitude
        # Initialized at zero so sigmoid(0) = 0.5 (gates half-open initially)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
    
    def forward(self, x):
        """
        Forward pass with gated weights.
        
        Process:
        1. Apply sigmoid to gate_scores to get values in [0, 1]
        2. Multiply element-wise with weights
        3. Perform standard linear transformation
        """
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        output = F.linear(x, pruned_weights, self.bias)
        return output
    
    def get_gates(self):
        """Return current gate values for analysis and sparsity computation."""
        return torch.sigmoid(self.gate_scores).detach()


print("PrunableLinear layer initialized successfully")


# =============================================
# PART 1B - Network Architecture
# Three prunable hidden layers plus output layer
# =============================================

class SelfPruningNet(nn.Module):
    """
    Feed-forward network with prunable hidden layers.
    
    Architecture:
    - Input: 3072 (flattened 32x32x3 CIFAR image)
    - Hidden1: 512 units (prunable)
    - Hidden2: 256 units (prunable)
    - Hidden3: 128 units (prunable)
    - Output: 10 units (standard linear)
    """
    
    def __init__(self):
        super().__init__()
        
        input_dim = 3 * 32 * 32  # CIFAR-10 image size
        
        # Prunable layers - these will be subject to sparsity loss
        self.fc1 = PrunableLinear(input_dim, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        
        # Output layer - standard (no pruning needed for final classification)
        self.fc_out = nn.Linear(128, 10)
        
        # Regularization
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        """Forward pass through network with ReLU activations."""
        # Flatten input
        x = x.view(x.size(0), -1)
        
        # Prunable layers with activations and dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        x = F.relu(self.fc3(x))
        # No dropout on final hidden layer
        
        # Output layer
        x = self.fc_out(x)
        return x
    
    def get_all_gates(self):
        """Collect gate values from all prunable layers for analysis."""
        gate_list = []
        for layer in [self.fc1, self.fc2, self.fc3]:
            gates = layer.get_gates().view(-1)
            gate_list.append(gates)
        return torch.cat(gate_list)


# =============================================
# PART 2 - Sparsity Loss Function
# L1 regularization on gate values
# =============================================

def compute_sparsity_loss(model):
    """
    Calculate L1 norm of all gate values.
    
    L1 regularization encourages exact zeros (sparsity) because:
    - L2 gradient decreases as value approaches zero (weak push to zero)
    - L1 gradient is constant regardless of value (strong push to zero)
    
    Returns: sum of all gate values across all prunable layers
    """
    total_gates = 0.0
    for layer in [model.fc1, model.fc2, model.fc3]:
        gates = torch.sigmoid(layer.gate_scores)
        # Sum all gate values (L1 norm since sigmoid output is always positive)
        total_gates += gates.sum()
    return total_gates


def compute_total_loss(ce_loss, model, lambda_sparse):
    """
    Combine classification loss with sparsity regularization.
    
    Total Loss = CE Loss + λ * Sparsity Loss
    
    lambda_sparse controls pruning aggressiveness:
    - Low lambda: minimal pruning, high accuracy
    - High lambda: aggressive pruning, lower accuracy
    """
    sparsity = compute_sparsity_loss(model)
    return ce_loss + lambda_sparse * sparsity


# =============================================
# PART 2B - Data Loading
# CIFAR-10 with standard normalization
# =============================================

def get_data_loaders(batch_size=128):
    """Load CIFAR-10 training and test sets with appropriate transforms."""
    
    # Standard CIFAR-10 normalization values
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    
    # Training transforms: include augmentation to prevent overfitting
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Test transforms: no augmentation, just normalization
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Download and load datasets
    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False, num_workers=2
    )
    
    return train_loader, test_loader


# =============================================
# PART 3 - Training Loop
# Standard supervised learning with custom loss
# =============================================

def train_epoch(model, train_loader, optimizer, lambda_sparse):
    """
    Train model for one epoch.
    
    Returns: average loss and accuracy over the epoch
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(images)
        ce_loss = F.cross_entropy(logits, labels)
        
        # Combine with sparsity loss
        loss = compute_total_loss(ce_loss, model, lambda_sparse)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100.0 * correct / total_samples
    
    return avg_loss, accuracy


def evaluate(model, test_loader):
    """
    Evaluate model on test set.
    
    Returns: accuracy percentage
    """
    model.eval()
    correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            logits = model(images)
            predictions = logits.argmax(dim=1)
            
            correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)
    
    return 100.0 * correct / total_samples


def compute_sparsity_percentage(model, threshold=1e-2):
    """
    Calculate percentage of pruned weights (gates below threshold).
    
    Parameters:
        threshold: gate value below which weight is considered pruned
    
    Returns: percentage of pruned weights
    """
    gates = model.get_all_gates().cpu().numpy()
    pruned_count = (gates < threshold).sum()
    total_count = len(gates)
    return 100.0 * pruned_count / total_count


# =============================================
# PART 3B - Main Experiment
# Train with three different lambda values
# =============================================

print("\n" + "="*50)
print("Starting main training loop")
print("="*50 + "\n")

# Hyperparameters
lambda_values = [1e-4, 1e-3, 1e-2]  # Low, medium, high pruning pressure
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3

# Load data once for all runs
print("Loading CIFAR-10 dataset...")
train_loader, test_loader = get_data_loaders()
print(f"Training samples: {len(train_loader.dataset)}")
print(f"Test samples: {len(test_loader.dataset)}\n")

# Store results
results = []

# Run experiments with different lambda values
for lambda_sparse in lambda_values:
    print(f"\n{'='*50}")
    print(f"Training with λ = {lambda_sparse}")
    print(f"{'='*50}")
    
    # Initialize model and optimizer
    model = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Learning rate scheduler: reduce by 0.5x every 10 epochs
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=10, gamma=0.5
    )
    
    # Training loop
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, lambda_sparse)
        scheduler.step()
        
        # Print progress every 5 epochs
        if (epoch + 1) % 5 == 0:
            sparsity = compute_sparsity_percentage(model)
            print(
                f"Epoch {epoch+1:2d} | "
                f"Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}% | "
                f"Sparsity: {sparsity:.2f}%"
            )
    
    # Evaluate on test set
    test_accuracy = evaluate(model, test_loader)
    final_sparsity = compute_sparsity_percentage(model)
    
    print(f"\nFinal Results:")
    print(f"  Test Accuracy: {test_accuracy:.2f}%")
    print(f"  Sparsity Level: {final_sparsity:.2f}%")
    
    # Store results
    results.append({
        "lambda": lambda_sparse,
        "test_accuracy": test_accuracy,
        "sparsity": final_sparsity,
        "model": model
    })


# =============================================
# Results Summary Table
# =============================================

print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print(f"{'Lambda':<15} {'Test Accuracy (%)':<20} {'Sparsity (%)':<15}")
print("-"*60)

for result in results:
    print(
        f"{result['lambda']:<15.0e} "
        f"{result['test_accuracy']:<20.2f} "
        f"{result['sparsity']:<15.2f}"
    )


# =============================================
# Gate Distribution Analysis
# =============================================

print("\n" + "="*60)
print("Generating gate distribution visualization")
print("="*60 + "\n")

# Select best model (highest test accuracy)
best_result = max(results, key=lambda r: r["test_accuracy"])
best_model = best_result["model"]

# Extract gate values
gate_values = best_model.get_all_gates().cpu().numpy()

# Create histogram
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(gate_values, bins=80, color="steelblue", edgecolor="white", linewidth=0.5)
ax.axvline(x=0.01, color="red", linestyle="--", linewidth=2, label="Pruning Threshold (0.01)")
ax.set_xlabel("Gate Value", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title(
    f"Gate Distribution (λ={best_result['lambda']:.0e}) | "
    f"Sparsity: {best_result['sparsity']:.1f}%",
    fontsize=13
)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("gate_distribution.png", dpi=150, bbox_inches="tight")
print("Gate distribution plot saved: gate_distribution.png")
plt.show()


# =============================================
# Gate Statistics
# =============================================

print("\nGate Statistics (Best Model):")
print(f"  Minimum gate value: {gate_values.min():.6f}")
print(f"  Maximum gate value: {gate_values.max():.6f}")
print(f"  Mean gate value:    {gate_values.mean():.6f}")
print(f"  Std dev:            {gate_values.std():.6f}")
print(f"\nPruned weights (< 0.01): {(gate_values < 0.01).sum()} / {len(gate_values)}")

print("\n" + "="*60)
print("Training completed successfully")
print("="*60)
