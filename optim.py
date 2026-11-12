"""Muon (Moonlight-style RMS-matched, so AdamW lr / weight decay transfer) + param grouping.

Muon is applied to 2D hidden matrices (attention + MLP); embeddings, LM head and norms use AdamW.
`spectral_p` interpolates the update spectrum for the mechanism (dose-response) study:
  p = 0  -> orthogonalised (Muon,   U V^T)
  p = 1  -> raw momentum direction  (U S V^T, rescaled to the same RMS)
Intermediate p uses an exact SVD (slower; for ablations only).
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
                 ns_steps=5, spectral_p=0.0, spectral_gram=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      nesterov=nesterov, ns_steps=ns_steps, spectral_p=spectral_p,
                                      spectral_gram=spectral_gram))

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
                if sp == 0.0:
                    u = newton_schulz(d, g["ns_steps"])
                elif g.get("spectral_gram"):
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
                if sp != 0.0:
                    # rescale to the RMS an orthogonal matrix of this shape would have
                    u = u * (min(d.shape) ** 0.5 / (u.norm() + 1e-12))
                    u = u.to(p.dtype)
                A, B = p.shape
                scale = 0.2 * max(A, B) ** 0.5  # Moonlight: match AdamW update RMS
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"] * scale)


MUON_ON = {"all": ("qkv", "proj", "fc", "fc2"), "attn": ("qkv", "proj"), "mlp": ("fc", "fc2")}


def build_optimizers(model, opt, lr, wd, betas=(0.9, 0.95), spectral_p=0.0, xla=False, muon_on="all",
                     spectral_gram=False):
    """muon_on restricts which hidden matrices Muon updates (the rest go to AdamW) for ablations."""
    hidden, other_decay, other_nodecay = [], [], []
    for n, p in model.named_parameters():
        if p.ndim == 2 and n.startswith("blocks.") and (opt == "adamw" or n.split(".")[-2] in MUON_ON[muon_on]):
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
        return [Muon(hidden, lr=lr, weight_decay=wd, spectral_p=spectral_p, spectral_gram=spectral_gram),
                AdamWcls(adam_groups, lr=lr, betas=betas, eps=1e-8)]
    raise ValueError(opt)
