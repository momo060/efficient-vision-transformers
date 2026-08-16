"""
This code was changed based on the follwing official code of Performer from google research.:
https://github.com/google-research/google-research/tree/master/performer/fast_attention/tensorflow
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from load_data import get_dataloader


def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_rope(x):

    b, l, h, d = x.shape

    assert d % 2 == 0

    device = x.device

    # frequencies
    theta = 10000 ** (
        -torch.arange(0, d, 2, device=device).float() / d
    )

    positions = torch.arange(l, device=device).float()

    # [L, D/2]
    freqs = torch.einsum("l,d->ld", positions, theta)

    sin = freqs.sin()[None, :, None, :]
    cos = freqs.cos()[None, :, None, :]

    # split even / odd dimensions
    x_even = x[..., ::2]
    x_odd  = x[..., 1::2]

    # rotation
    x_rotated_even = x_even * cos - x_odd * sin
    x_rotated_odd  = x_even * sin + x_odd * cos

    # interleave back
    x_out = torch.stack(
        [x_rotated_even, x_rotated_odd],
        dim=-1
    )

    return x_out.flatten(-2)



def gaussian_orthogonal_random_matrix(m, d, device, dtype): # m = num_features, d = dim_head
    """
    Create the random projection matrix
    """
    
    nb_full_blocks = int(m / d)
    block_list = []

    for _ in range(nb_full_blocks):
        q = torch.randn((d, d), device=device, dtype=dtype)
        q, _ = torch.linalg.qr(q, mode="reduced")
        block_list.append(q.t())

    remaining_rows = m - nb_full_blocks * d

    if remaining_rows > 0:
        q = torch.randn((d, d), device=device, dtype=dtype)
        q, _ = torch.linalg.qr(q, mode="reduced")
        block_list.append(q.t()[:remaining_rows])

    final_matrix = torch.cat(block_list, dim=0)

    multiplier = torch.randn((m, d), device=device, dtype=dtype).norm(dim=1) # scaling = 0 in official code. 

    return torch.diag(multiplier) @ final_matrix



# relu feature map
def relu_feature_map(x,
                     projection_matrix=None,
                     numerical_stabilizer=0.001):
   

    if projection_matrix is None:
        return F.relu(x) + numerical_stabilizer

    
    projected = torch.einsum(
        "blhd,md->blhm",
        x,
        projection_matrix
    )

    ratio = 1.0 / math.sqrt(projection_matrix.shape[0])

    return F.relu(projected * ratio) + numerical_stabilizer


# favor+ feature map
def softmax_feature_map(x, projection_matrix, is_query, numerical_stabilizer=0.000001):
    
    b, l, h, d = x.shape
    m = projection_matrix.shape[0]

    x_normalizer = (d ** -0.25)
    x = x * x_normalizer

    # projection
    projected = torch.einsum("blhd,md->blhm", x, projection_matrix)

    squared_norm = (x ** 2).sum(dim=-1, keepdim=True) / 2.0

    if is_query: 
        
        projected = projected - squared_norm
        projected = projected - projected.amax(dim=-1, keepdim=True)

    else: 
        
        projected = projected - squared_norm
        projected = projected - projected.amax(dim=(1, 3), keepdim=True)

    return torch.exp(projected) + numerical_stabilizer



# pih(q), phi(k)
class FastAttention(nn.Module):
    """
    Non-causal attention
    """
    def __init__(self, dim_head, num_features=256, kernel_type="softmax", use_projection=True):
        super().__init__()
        self.dim_head = dim_head
        self.num_features = num_features
        self.kernel_type = kernel_type
        self.use_projection = use_projection

        self.register_buffer("projection_matrix", None)

    def _create_projection(self, device, dtype):
        proj = gaussian_orthogonal_random_matrix(
            self.num_features,
            self.dim_head,
            device=device,
            dtype=dtype
        )
        self.projection_matrix = proj

    def forward(self, q, k, v):
        device = q.device
        dtype = q.dtype
        
        # create projection if needed
        if self.use_projection:

            if self.projection_matrix is None:
                self._create_projection(device, dtype)

            projection_matrix = self.projection_matrix

        else:
            projection_matrix = None

        
        if self.kernel_type == "softmax":

            q_map = softmax_feature_map(
                q,
                projection_matrix,
                is_query=True
            )

            k_prime = softmax_feature_map(
                k,
                projection_matrix,
                is_query=False
            )

        elif self.kernel_type == "relu":

            proj = projection_matrix if self.use_projection else None

            q_map = relu_feature_map(q, proj)
            k_prime = relu_feature_map(k, proj)

        # numerator
        kv = torch.einsum("blhf,blhd->bhfd", k_prime, v)
        out = torch.einsum("blhf,bhfd->blhd", q_map, kv)


        # denominator
        k_sum = k_prime.sum(dim=1)  

        z = 1.0 / (torch.einsum("blhf,bhf->blh", q_map, k_sum) + 1e-6)

        return out * z.unsqueeze(-1)  



class PerformerAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, num_features=256, dropout=0.1, kernel_type="softmax", use_projection=True):
        super().__init__()
        inner_dim = heads * dim_head

        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

         
        # self.string_proj = nn.Parameter(torch.eye(dim_head))
        self.S = nn.Parameter(torch.randn(dim_head, dim_head))
        self.register_buffer("I", torch.eye(dim_head))

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.fast_attention = FastAttention(dim_head=dim_head, num_features=num_features, kernel_type=kernel_type, use_projection=use_projection)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        b, l, _ = x.shape
        h = self.heads
        d = self.dim_head

        q = self.to_q(x).view(b, l, h, d)
        k = self.to_k(x).view(b, l, h, d)
        v = self.to_v(x).view(b, l, h, d)

        # STRING:
        I = self.I.to(x.device, x.dtype)

        S = self.S - self.S.T   

        P = torch.linalg.solve(I + S, I - S)   

        # apply STRING
        q = torch.einsum("blhd,de->blhe", q, P)
        k = torch.einsum("blhd,de->blhe", k, P)

        q = apply_rope(q)
        k = apply_rope(k)

        q = torch.einsum("blhd,de->blhe", q, P.T)
        k = torch.einsum("blhd,de->blhe", k, P.T)

        q = q * self.scale

        out = self.fast_attention(q, k, v)                
        # out = out.transpose(1, 2).contiguous().view(b, l, h * d)
        out = out.contiguous().view(b, l, h * d)
        return self.to_out(out)




class PerformerEncoderBlock(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, mlp_dim=256, num_features=256, dropout=0.1,  kernel_type="softmax",  use_projection=True ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PerformerAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            num_features=num_features,
            dropout=dropout,
            kernel_type=kernel_type,
            use_projection=use_projection
        )
        self.norm2 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )

        # self.ff = FeedForward(dim, mlp_dim, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x



class PerformerViT(nn.Module):
    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        dim=128,
        depth=4,
        heads=4,
        dim_head=32,
        mlp_dim=256,
        num_features=256,
        dropout=0.1,
        kernel_type="relu",  
        use_projection=True
    ):
        super().__init__()

        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"

        num_patches = (image_size // patch_size) ** 2
        patch_dim = in_channels * patch_size * patch_size

        self.patch_size = patch_size

        self.patch_embed = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            PerformerEncoderBlock(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                mlp_dim=mlp_dim,
                num_features=num_features,
                dropout=dropout,
                kernel_type=kernel_type,
                use_projection=use_projection
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size

        x = x.unfold(2, p, p).unfold(3, p, p)         
        x = x.contiguous().view(b, c, -1, p, p)      
        x = x.permute(0, 2, 1, 3, 4)                 
        x = x.flatten(2)                             
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding[:, :x.size(1)]
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_output = x[:, 0]
        return self.head(cls_output)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    start_time = time.time()

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    infer_time = time.time() - start_time
    acc = 100.0 * correct / total
    print(f"Accuracy: {acc:.2f}%, Inference Time: {infer_time:.2f}s")


def train(model, train_loader, test_loader, epochs=5, lr=1e-3):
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
        print(f"Epoch {epoch + 1}, Avg Loss: {avg_loss:.4f}, Train Time: {train_time:.2f}s")
        evaluate(model, test_loader, device)


if __name__ == "__main__":
    set_seed(42)

    datasets = ["cifar10", "cifar100", "mnist", "fashion_mnist"]

    # results_file = "results_performer_32features_relu_test.txt"

    patch_size = 1
    dim = 128
    num_features = 32
    heads = 4
    depth = 4

    kernel_type = "relu"
    use_projection = False

    if kernel_type == "relu" and use_projection:
        feature_map_name = "relu_projected"

    elif kernel_type == "relu" and not use_projection:
        feature_map_name = "relu_noprojected"

    elif kernel_type == "softmax":
        feature_map_name = "softmax"

    else:
        feature_map_name = kernel_type

    os.makedirs("results_STRING", exist_ok=True)

    results_file = (
        f"results_STRING/"
        f"new_STRING_"
        f"patch{patch_size}_"
        f"dim{dim}_"
        f"heads{heads}_"
        f"depth{depth}_"
        f"feat{num_features}_"
        f"{feature_map_name}.txt"
    )

    with open(results_file, "a") as f:

        for dataset_name in datasets:
            print(f"\n===== Running Performer on {dataset_name} =====")
            f.write(f"\n===== Dataset: {dataset_name} =====\n")

            train_loader, test_loader, in_channels, num_classes = get_dataloader(
                dataset_name,
                batch_size=64
            )

            model = PerformerViT(
                image_size=32 if "cifar" in dataset_name else 28,
                patch_size=patch_size,
                in_channels=in_channels,
                num_classes=num_classes,
                dim=dim,    
                depth=depth,
                heads=heads,
                dim_head= dim // heads,
                mlp_dim=256,
                num_features= num_features,   # ⭐ 
                dropout=0.1,
                kernel_type=kernel_type,
                use_projection=use_projection
            )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-3)

            for epoch in range(30):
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

                # ===== evaluation =====
                model.eval()
                correct = 0
                total = 0
                infer_start = time.time()

                with torch.no_grad():
                    for images, labels in test_loader:
                        images, labels = images.to(device), labels.to(device)
                        outputs = model(images)
                        preds = outputs.argmax(dim=1)

                        total += labels.size(0)
                        correct += (preds == labels).sum().item()

                infer_time = time.time() - infer_start
                acc = 100 * correct / total

                log = (
                    f"Epoch {epoch+1}: "
                    f"Loss={avg_loss:.4f}, "
                    f"Acc={acc:.2f}%, "
                    f"TrainTime={train_time:.2f}s, "
                    f"InferTime={infer_time:.2f}s"
                )

                print(log)
                f.write(log + "\n")