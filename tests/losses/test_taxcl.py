import math

import pytest
import torch
import torch.nn.functional as F
from solo.losses import taxcl_loss_func


def _reference(z, y, t, temperature, alpha, tau_plus, beta):
    """Literal per-anchor, per-positive transcription of Eq. (1) and L_supcon."""
    z = F.normalize(z.double(), dim=-1)
    n = z.size(0)
    total = 0.0
    for i in range(n):
        A = [a for a in range(n) if a != i]
        P = [a for a in A if y[a] == y[i]]
        T = [a for a in A if t[a] == t[i] and y[a] != y[i]]
        s = {a: (z[i] @ z[a]).item() / temperature for a in A}
        sum_all = sum(math.exp(s[a]) for a in A)
        sum_rest = sum(math.exp(s[a]) for a in A if a not in T)
        sup, tax = 0.0, 0.0
        for p in P:
            sup += -math.log(math.exp(s[p]) / sum_all)
            if T:
                w = [math.exp(beta * s[k]) for k in T]
                mean_w = sum(w) / len(T)
                r = sum(wk * math.exp(s[k]) for wk, k in zip(w, T)) / mean_w
                q = (r - tau_plus * len(T) * math.exp(s[p])) / (1 - tau_plus)
                q = max(q, len(T) * math.exp(-1 / temperature))
            else:
                q = 0.0
            tax += -math.log(math.exp(s[p]) / (q + sum_rest))
        total += (1 - alpha) * sup / len(P) + alpha * tax / len(P)
    return total / n


def _batch(b=24, d=16, n_cls=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, n_cls, (b,), generator=g).repeat(2)
    t = y // 3  # 4 superclasses of 3 classes each
    z = torch.randn(2 * b, d, generator=g)
    return z, y, t


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("temperature", [0.1, 0.2, 0.5])
def test_matches_reference(alpha, temperature):
    z, y, t = _batch()
    ours = taxcl_loss_func(z, y, t, temperature=temperature, alpha=alpha, tau_plus=0.1, beta=1.0)
    ref = _reference(z, y, t, temperature, alpha, 0.1, 1.0)
    assert ours.item() == pytest.approx(ref, rel=1e-4)


def test_reduces_to_supcon_without_reweighting():
    z, y, t = _batch(seed=1)
    supcon = taxcl_loss_func(z, y, t, temperature=0.2, alpha=0.0)
    taxcl = taxcl_loss_func(z, y, t, temperature=0.2, alpha=1.0, tau_plus=0.0, beta=0.0)
    assert taxcl.item() == pytest.approx(supcon.item(), rel=1e-5)


def test_taxonomic_negatives_get_gradient():
    """The original repo loss gave the taxonomic negatives no gradient; this one must."""
    z, y, t = _batch(seed=2)
    z.requires_grad_()
    loss = taxcl_loss_func(z, y, t, temperature=0.2, alpha=1.0)
    (g,) = torch.autograd.grad(loss, z)
    assert torch.isfinite(g).all() and g.abs().sum() > 0

    # Moving only a taxonomic negative of anchor 0 must change the loss.
    j = next(k for k in range(1, z.size(0)) if t[k] == t[0] and y[k] != y[0])
    z2 = z.detach().clone()
    z2[j] = z2[0] + 0.01 * torch.randn_like(z2[0])
    assert taxcl_loss_func(z2, y, t, temperature=0.2, alpha=1.0).item() != pytest.approx(loss.item())
