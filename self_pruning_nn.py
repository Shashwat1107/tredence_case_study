# self pruning nn for tredence case study
# shash - started this at like 11pm, will clean up later (maybe)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------------------------------
# tested on: python 3.10, torch 2.x
# gpu optional but recommended, cifar10 is kinda slow on cpu
# -------------------------------------------------------

torch.manual_seed(100)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("using:", device)   # just to confirm, burned myself before thinking cuda was on


# PART 1 - the prunable linear layer
# basically nn.Linear but with gates on every weight
# the gate is sigmoid(gate_score), so it stays 0-1
# if gate -> 0, that weight is effectively dead/pruned

class PrunableLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()

        # normal weights + bias, nothing fancy here
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.01)
        self.bias   = nn.Parameter(torch.zeros(out_f))

        # the magic part - gate_scores, same shape as weight
        # starts near 0 so sigmoid(0) = 0.5, roughly half-open gates initially
        self.gate_scores = nn.Parameter(torch.zeros(out_f, in_f))

    def forward(self, x):
        # squeeze gate scores thru sigmoid to get 0-1 range
        gates = torch.sigmoid(self.gate_scores)

        # multiply gates onto weights element wise
        # this is the pruning mechanism - gate near 0 = weight near 0
        pruned_w = self.weight * gates

        # standard linear op with the pruned weights
        out = F.linear(x, pruned_w, self.bias)
        return out

    def get_gates(self):
        # helper to grab actual gate vals (detached, for analysis)
        return torch.sigmoid(self.gate_scores).detach()


print("works")   # PrunableLinear loaded fine



# the actual network
# cifar10 -> 3x32x32 images, 10 classes
# keeping it simple - 3 hidden layers, nothing crazy


class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()

        # flatten cifar img: 3*32*32 = 3072
        in_dim = 3 * 32 * 32

        # using our custom layers instead of nn.Linear
        self.l1 = PrunableLinear(in_dim, 512)
        self.l2 = PrunableLinear(512, 256)
        self.l3 = PrunableLinear(256, 128)

        # last layer is plain linear, no need to prune output heads imo
        self.out = nn.Linear(128, 10)

        self.drop = nn.Dropout(0.3)   # basic regularization, helps a bit

    def forward(self, x):
        # flatten the image batch
        x = x.view(x.size(0), -1)

        x = F.relu(self.l1(x))
        x = self.drop(x)

        x = F.relu(self.l2(x))
        x = self.drop(x)

        x = F.relu(self.l3(x))

        x = self.out(x)
        return x

    def get_all_gates(self):
        # collect gate tensors from every prunable layer
        # used for computing sparsity loss and analysis
        all_gates = []
        for layer in [self.l1, self.l2, self.l3]:
            all_gates.append(layer.get_gates().view(-1))
        return torch.cat(all_gates)



# PART 2 - sparsity loss
# L1 norm of all gate values across the whole net
# L1 pushes things to exactly zero (unlike L2 which just shrinks them)
# lambda controls how hard we push - higher = more pruning, less accuracy


def sparsity_loss(model):
    total = 0.0
    for layer in [model.l1, model.l2, model.l3]:
        gates = torch.sigmoid(layer.gate_scores)
        # just sum all gate values, thats the L1 norm (gates are always positive)
        total = total + gates.sum()
    return total


# idk why but adding this as a separate func instead of inline
# made debugging 10x easier, keep it

def total_loss(ce_loss, model, lam):
    sp = sparsity_loss(model)
    return ce_loss + lam * sp



# data loading
# standard cifar10 setup, normalize with known mean/std


def get_loaders(batch_size=128):
    # cifar10 mean and std, just standard values everyone uses
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),    # basic augmentation
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_data = torchvision.datasets.CIFAR10(root="./data", train=True,
                                               download=True, transform=train_tf)
    test_data  = torchvision.datasets.CIFAR10(root="./data", train=False,
                                               download=True, transform=test_tf)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_data,  batch_size=256,        shuffle=False, num_workers=2)

    return train_loader, test_loader



# PART 3 - train loop
# nothing exotic here, just adam + our custom loss


def train_one_epoch(model, loader, optimizer, lam):
    model.train()
    running_loss = 0.0
    correct = 0
    total   = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()

        logits = model(imgs)
        ce = F.cross_entropy(logits, labels)

        # total loss = CE + lambda * sparsity
        loss = total_loss(ce, model, lam)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds  = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    avg_loss = running_loss / len(loader)
    acc = 100.0 * correct / total
    return avg_loss, acc


def evaluate(model, loader):
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            preds  = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return 100.0 * correct / total


def compute_sparsity(model, threshold=1e-2):
    gates = model.get_all_gates().cpu().numpy()
    # % of weights where gate < threshold = effectively pruned
    pruned = (gates < threshold).sum()
    return 100.0 * pruned / len(gates)



# run experiments for 3 diff lambda values
# low / medium / high to show the tradeoff


# TODO: maybe try lam=0.5 later, 0.1 already destroys accuracy quite a bit
lambda_vals = [1e-4, 1e-3, 1e-2]

NUM_EPOCHS = 20   # 20 is enough to see the sparsity effect
LR = 1e-3

results = []   # will store dicts per lambda run


train_loader, test_loader = get_loaders()


for lam in lambda_vals:
    print(f"\n========== lambda = {lam} ==========")

    model = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # lr decay helps, simple step scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    for epoch in range(NUM_EPOCHS):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, lam)
        scheduler.step()

        if (epoch + 1) % 5 == 0:
            sp = compute_sparsity(model)
            print(f"  epoch {epoch+1:2d} | loss {tr_loss:.4f} | train_acc {tr_acc:.1f}% | sparsity {sp:.1f}%")

    # final eval on test set
    test_acc = evaluate(model, test_loader)
    sparsity = compute_sparsity(model)

    print(f"  >> final test acc: {test_acc:.2f}%  |  sparsity: {sparsity:.2f}%")

    results.append({
        "lambda": lam,
        "test_acc": test_acc,
        "sparsity": sparsity,
        "model": model   # save ref for plotting later
    })



# results table


print("\n\n========== RESULTS SUMMARY ==========")
print(f"{'Lambda':<12} {'Test Acc (%)':<16} {'Sparsity (%)'}")
print("-" * 42)
for r in results:
    print(f"{r['lambda']:<12} {r['test_acc']:<16.2f} {r['sparsity']:.2f}")



# gate distribution plot
# pick the best model (highest test acc) and plot gate vals
# should show big spike at 0 if pruning worked


# find best model by test acc
best = max(results, key=lambda r: r["test_acc"])
print(f"\nplotting gates for lambda={best['lambda']} (best acc model)")

gate_vals = best["model"].get_all_gates().cpu().numpy()

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(gate_vals, bins=80, color="#4a90d9", edgecolor="white", linewidth=0.4)
ax.set_xlabel("Gate Value (sigmoid output)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title(f"Gate Value Distribution  |  λ = {best['lambda']}  |  Sparsity = {best['sparsity']:.1f}%", fontsize=13)

# add a lil note
ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2, label="prune threshold (0.01)")
ax.legend()

plt.tight_layout()
plt.savefig("gate_distribution.png", dpi=150)
print("plot saved -> gate_distribution.png")
plt.show()



# quick sanity check - print gate stats
# just to double check things look reasonable


print("\n--- gate stats for best model ---")
print(f"  min gate : {gate_vals.min():.6f}")
print(f"  max gate : {gate_vals.max():.6f}")
print(f"  mean gate: {gate_vals.mean():.6f}")
print(f"  gates < 0.01: {(gate_vals < 0.01).sum()} / {len(gate_vals)}")

# debug line from earlier, leaving it in bc why not
# print("here")
