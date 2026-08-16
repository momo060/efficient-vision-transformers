import time
import torch
import torch.nn as nn
import torch.optim as optim
from load_data import get_dataloader
import os


class SimpleViT(nn.Module):  
    def __init__(self, image_size=32, patch_size=4, num_channels=3,
                 num_classes=10, dim=128, depth=4, heads=4, mlp_dim=256): 
        
        super().__init__()

        num_patches = (image_size // patch_size) ** 2
        patch_dim = num_channels * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, dim)

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            batch_first=True,
            dropout=0.1
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

        self.patch_size = patch_size



    def forward(self, x):
        B, C, H, W = x.shape

        x = x.unfold(2, self.patch_size, self.patch_size) \
             .unfold(3, self.patch_size, self.patch_size)
        x = x.contiguous().view(B, C, -1, self.patch_size, self.patch_size)
        x = x.permute(0, 2, 1, 3, 4)
        x = x.flatten(2)

        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding[:, :x.size(1)]

        x = self.transformer(x)

        cls_output = x[:, 0]
        return self.mlp_head(cls_output)


def evaluate(model, loader, device):
    # evaluate
    model.eval()
    correct = 0
    total = 0
    infer_start = time.time()

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (preds == labels).sum().item()

    infer_time = time.time() - infer_start
    acc = 100 * correct / total

    # log = f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.2f}%, TrainTime={train_time:.2f}s, InferTime={infer_time:.2f}s"
    return acc, infer_time
    
    # print(log)
    # f.write(log + "\n")




def train(model, train_loader, test_loader, results_file, epochs=5, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        start_time = time.time()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_time = time.time() - start_time
        avg_loss = total_loss / len(train_loader)

        acc, infer_time = evaluate(model, test_loader, device)

        log = (
            f"Epoch {epoch+1}: "
            f"Loss={avg_loss:.4f}, "
            f"Acc={acc:.2f}%, "
            f"TrainTime={train_time:.2f}s, "
            f"InferTime={infer_time:.2f}s"
        )

        print(log)

        with open(results_file, "a") as f:
            f.write(log + "\n")



if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)

    datasets = ["cifar10", "cifar100", "mnist", "fashion_mnist"]

    patch_size = 1
    dim = 128
    depth = 4
    heads = 4
    mlp_dim = 256
    epochs = 30
    lr = 1e-3

    results_file = (
        f"results/results_vit_patch{patch_size}"
        f"_dim{dim}"
        f"_depth{depth}"
        f"_heads{heads}"
        f"_epoch{epochs}.txt"
    )

    # with open(results_file, "a") as f:

    for dataset_name in datasets:
        print(f"\n===== Running on {dataset_name} =====")

        # 写入文件
        with open(results_file, "a") as f:
            f.write(f"\n===== Dataset: {dataset_name} =====\n")

        train_loader, test_loader, in_channels, num_classes = get_dataloader(
            dataset_name,
            batch_size=64
        )

        model = SimpleViT(
            image_size=32 if "cifar" in dataset_name else 28, # different image size 32 28
            patch_size=patch_size,
            num_channels=in_channels,
            num_classes=num_classes,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim
        )

        # train(model, train_loader, test_loader, epochs=5, lr=1e-3)
        train(
            model,
            train_loader,
            test_loader,
            results_file,
            epochs=epochs,
            lr=lr
        )

        
