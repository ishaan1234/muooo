"""Muon (Moonlight-style RMS-matched, so AdamW lr / weight decay transfer) + param grouping.

Muon is applied to 2D hidden matrices (attention + MLP); embeddings, LM head and norms use AdamW.
`spectral_p` interpolates the update spectrum for the mechanism (dose-response) study:
  p = 0  -> orthogonalised (Muon,   U V^T)
  p = 1  -> raw momentum direction  (U S V^T, rescaled to the same RMS)
Intermediate p uses an exact SVD (slower; for ablations only).
`spectral_exact` with p = 0 computes U V^T exactly (float64 Gram eigendecomposition) instead of Newton-Schulz,
so the whole dial can be run with one numerical method.
Lion (Chen et al., 2023) is available for the hidden matrices as a contrast: it flattens the update entry by entry
(sign) rather than along singular directions.
"""
import torch


# bf16 needs sm80+; on older GPUs (T4, P100) use fp16 (X is normalised so no overflow risk)
NS_DTYPE = (torch.float16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8
            else torch.bfloat16)


@torch.no_grad()
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(NS_DTYPE)
    tr = G.size(-2) > G.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if tr:
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
                 ns_steps=5, spectral_p=0.0, spectral_gram=False, spectral_exact=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      nesterov=nesterov, ns_steps=ns_steps, spectral_p=spectral_p,
                                      spectral_gram=spectral_gram, spectral_exact=spectral_exact))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.lerp_(p.grad, 1 - g["momentum"])
                d = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                sp = g["spectral_p"]
                exact = g.get("spectral_exact", False)
                if sp == 0.0 and not exact:
                    u = newton_schulz(d, g["ns_steps"])
                elif g.get("spectral_gram") or exact:
                    # U S^p V^T = (M M^T)^((p-1)/2) M via a float64 eigendecomposition of the small Gram
                    # matrix: same result as the SVD path, much faster for large matrices.
                    Md = d.double()
                    tr = Md.size(0) > Md.size(1)
                    if tr:
                        Md = Md.mT
                    lam, Q = torch.linalg.eigh(Md @ Md.mT)
                    lam = lam.clamp_min(lam.max() * 1e-14)
                    u = (Q * lam.pow((sp - 1) / 2)) @ (Q.mT @ Md)
                    if tr:
                        u = u.mT
                else:
                    U, S, Vh = torch.linalg.svd(d.float(), full_matrices=False)
                    u = (U * S.pow(sp)) @ Vh
                if sp != 0.0 or exact:
                    # rescale to the RMS an orthogonal matrix of this shape would have
                    u = u * (min(d.shape) ** 0.5 / (u.norm() + 1e-12))
                    u = u.to(p.dtype)
                A, B = p.shape
                scale = 0.2 * max(A, B) ** 0.5  # Moonlight: match AdamW update RMS
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"] * scale)


class Lion(torch.optim.Optimizer):
    """Lion: p -= lr * sign(b1 * m + (1 - b1) * g); m <- b2 * m + (1 - b2) * g; decoupled weight decay."""
    def __init__(self, params, lr=1e-4, weight_decay=1.0, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                u = (m * b1 + p.grad * (1 - b1)).sign_()
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"])
                m.lerp_(p.grad, 1 - b2)


MUON_ON = {"all": ("qkv", "proj", "fc", "fc2"), "attn": ("qkv", "proj"), "mlp": ("fc", "fc2")}


def build_optimizers(model, opt, lr, wd, betas=(0.9, 0.95), spectral_p=0.0, xla=False, muon_on="all",
                     spectral_gram=False, spectral_exact=False, hidden_lr_mult=1.0):
    """muon_on restricts which hidden matrices Muon updates (the rest go to AdamW) for ablations."""
    hidden, other_decay, other_nodecay = [], [], []
    for n, p in model.named_parameters():
        if p.ndim == 2 and n.startswith("blocks.") and (opt != "muon" or n.split(".")[-2] in MUON_ON[muon_on]):
            hidden.append(p)
        elif p.ndim == 2:
            other_decay.append(p)  # embedding, head
        else:
            other_nodecay.append(p)  # norms
    adam_groups = [dict(params=other_decay, weight_decay=wd), dict(params=other_nodecay, weight_decay=0.0)]
    if xla:  # stock AdamW calls .item() on its step counter per param -> host sync every step on XLA
        from torch_xla.amp.syncfree import AdamW as AdamWcls
    else:
        AdamWcls = torch.optim.AdamW
    if opt == "adamw":
        adam_groups.insert(0, dict(params=hidden, weight_decay=wd))
        return [AdamWcls(adam_groups, lr=lr, betas=betas, eps=1e-8)]
    if opt == "muon":
        return [Muon(hidden, lr=lr, weight_decay=wd, spectral_p=spectral_p, spectral_gram=spectral_gram,
                     spectral_exact=spectral_exact),
                AdamWcls(adam_groups, lr=lr, betas=betas, eps=1e-8)]
    if opt == "lion":  # hidden matrices: Lion at lr * hidden_lr_mult with lr * wd kept equal to AdamW's
        return [Lion(hidden, lr=lr * hidden_lr_mult, weight_decay=wd / hidden_lr_mult),
                AdamWcls(adam_groups, lr=lr, betas=betas, eps=1e-8)]
    raise ValueError(opt)
