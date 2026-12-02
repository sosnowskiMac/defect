"""PatchCore anomaly detector on top of a pre-made torchvision backbone."""
from __future__ import annotations
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms.functional import gaussian_blur


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def greedy_coreset(x: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0, progress: bool = True) -> torch.Tensor:
    N = x.shape[0]
    if n >= N:
        return torch.arange(N)
    
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(x.shape[1], proj_dim, generator=g) / proj_dim ** 0.5).to(x.device)
    z = x @ proj
    
    idx = [int(torch.randint(N, (1,), generator=g))]
    min_d = (z - z[idx[0]]).norm(dim=1)
    
    for _ in tqdm(range(n - 1), desc="Building Coreset", disable=not progress):
        i = int(torch.argmax(min_d))
        idx.append(i)
        min_d = torch.minimum(min_d, (z - z[i]).norm(dim=1))
        
    return torch.tensor(idx)


class PatchCore:
    def __init__(self, backbone="wide_resnet50_2", size=256, device="auto", pretrained=True, target_dim=1024):
        self.backbone, self.size, self.target_dim = backbone, size, target_dim
        self.device = pick_device(device) if isinstance(device, str) else device
        net = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        self.net = net.eval().to(self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.bank = None
        self.calib = {}

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> (B,h,w,D) patch features from layer2+layer3 with local neighbourhood aggregation."""
        m = self.net
        x = x.to(self.device)
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        f2 = m.layer2(m.layer1(x))
        f3 = m.layer3(f2)
        f2, f3 = F.avg_pool2d(f2, 3, 1, 1), F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)
        B, C, h, w = f.shape
        D = min(self.target_dim, C)
        f = f.permute(0, 2, 3, 1).reshape(B * h * w, 1, C)
        return F.adaptive_avg_pool1d(f, D).reshape(B, h, w, D)

    def fit(self, batches, coreset_ratio=0.2, max_patches=400_000, seed=0, log=print):
        feats = []
        for x in batches:
            f = self.embed(x)
            feats.append(f.reshape(-1, f.shape[-1]).cpu())
        X = torch.cat(feats)
        log(f"extracted {X.shape[0]:,} patch features of dim {X.shape[1]}")
        if X.shape[0] > max_patches:
            g = torch.Generator().manual_seed(seed)
            X = X[torch.randperm(X.shape[0], generator=g)[:max_patches]]
            log(f"randomly capped to {max_patches:,} patches")
        n = max(1, int(X.shape[0] * coreset_ratio))
        if coreset_ratio < 1.0:
            idx = greedy_coreset(X.to(self.device), n, seed=seed)
            X = X[idx.cpu()]
        self.bank = X.to(self.device)
        log(f"memory bank: {self.bank.shape[0]:,} x {self.bank.shape[1]}")

    @torch.no_grad()
    def predict(self, x: torch.Tensor, k: int = 1):
        f = self.embed(x)
        B, h, w, D = f.shape
        q = f.reshape(B, h * w, D)
        maps = []
        for i in range(B):
            d = torch.cdist(q[i], self.bank)
            s = d.min(1).values if k == 1 else d.topk(k, largest=False).values.mean(1)
            maps.append(s.reshape(1, 1, h, w))
        m = F.interpolate(torch.cat(maps), size=(self.size, self.size), mode="bilinear", align_corners=False)
        # m = gaussian_blur(m, [33, 33], [4.0, 4.0])[:, 0]
        m = m[:, 0]
        return m.amax((1, 2)).cpu(), m.cpu()

    # ---------------------------------------------------------------- io
    def save(self, path):
        state = {k: v for k, v in self.net.state_dict().items() if not k.startswith(("layer4", "fc"))}
        torch.save({"bank": self.bank.cpu(), "backbone": self.backbone, "size": self.size,
                    "target_dim": self.target_dim, "net": state, "calib": self.calib}, path)

    @classmethod
    def load(cls, path, device="auto"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        o = cls(ck["backbone"], ck["size"], device, pretrained=False, target_dim=ck["target_dim"])
        o.net.load_state_dict(ck["net"], strict=False)
        o.bank, o.calib = ck["bank"].to(o.device), ck["calib"]
        return o
