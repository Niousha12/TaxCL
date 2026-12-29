"""SupCon / TaxCL losses as written in Kokilepersaud et al., ICIP 2024 (arXiv:2406.06848).

Notation (paper, Sec. 4), for an anchor i:
    A(i)  all other samples in the (gathered) batch
    P(i)  positives: samples of A(i) with the same class label as i
    T(i)  taxonomic negatives: samples of A(i) with the same taxonomy label (CIFAR-100
          superclass) but a different class label
    s_ia  z_i . z_a / tau

    L_supcon = -1/|P(i)| sum_p log( exp(s_ip) / sum_{a in A(i)} exp(s_ia) )
    L_taxcl  = -1/|P(i)| sum_p log( exp(s_ip) /
                                    ( Q_ti(sum_{t in T(i)} exp(s_it)) + sum_{n not in T(i)} exp(s_in) ) )
    L        = (1 - alpha) L_supcon + alpha L_taxcl

Q_ti follows the hard-negative estimator of Robinson et al. (HCL), restricted to T(i):
    w_it    = exp(beta s_it) / mean_{t in T(i)} exp(beta s_it)          (beta = 1: "no extra beta")
    R_i     = sum_{t in T(i)} w_it exp(s_it)
    Q_ti(.) = max( (R_i - tau_plus |T(i)| exp(s_ip)) / (1 - tau_plus),  |T(i)| e^{-1/tau} )

The paper does not say which count multiplies the positive term ("multiplied by the batch
size"). |T(i)| is used here because the estimator only replaces the |T(i)| taxonomic terms;
with the full batch size (2B - 2, as in the original repo) the max() always picks the
constant floor, which removes every gradient that flows through the taxonomic negatives.

With beta = 0 and tau_plus = 0, Q is the identity and L_taxcl == L_supcon exactly.
"""

import math

import torch
import torch.nn.functional as F

from solo.utils.misc import gather, get_rank


def taxcl_loss_func(
    z: torch.Tensor,
    targets: torch.Tensor,
    tax_targets: torch.Tensor,
    temperature: float = 0.2,
    alpha: float = 0.5,
    tau_plus: float = 0.1,
    beta: float = 1.0,
) -> torch.Tensor:
    """Combined SupCon + TaxCL loss.

    Args:
        z: (N*views) x D projections of all views on this device.
        targets: (N*views) class labels, aligned with z.
        tax_targets: (N*views) taxonomy (superclass) labels, aligned with z.
        temperature: tau.
        alpha: weight of TaxCL. 0 gives SupCon, 1 gives TaxCL alone, 0.5 is the paper's best.
        tau_plus: class prior of the HCL-style debiasing term (paper: 0.1).
        beta: concentration of the importance weights (paper: 1, i.e. no extra beta).
    """
    assert 0.0 <= alpha <= 1.0 and 0.0 <= tau_plus < 1.0

    z = F.normalize(z.float(), dim=-1)
    gathered_z = gather(z)
    gathered_y = gather(targets)
    gathered_t = gather(tax_targets)

    # |s| <= 1/tau, so exp() stays finite in fp32 without a max-shift for any tau >= ~0.012.
    sim = z @ gathered_z.T / temperature  # n x M

    n, m = sim.shape
    rows = torch.arange(n, device=z.device)
    self_mask = torch.zeros(n, m, dtype=torch.bool, device=z.device)
    self_mask[rows, rows + n * get_rank()] = True

    same_class = targets[:, None] == gathered_y[None, :]
    same_tax = tax_targets[:, None] == gathered_t[None, :]
    pos_mask = same_class & ~self_mask
    tax_mask = same_tax & ~same_class  # T(i)
    other_mask = ~self_mask & ~tax_mask  # A(i) \ T(i): positives + regular negatives

    exp_sim = torch.exp(sim)
    sum_other = (exp_sim * other_mask).sum(1, keepdim=True)
    sum_tax = (exp_sim * tax_mask).sum(1, keepdim=True)
    n_pos = pos_mask.sum(1).clamp(min=1)

    loss = sim.new_zeros(())
    if alpha < 1.0:
        log_prob = sim - torch.log(sum_other + sum_tax)
        supcon = -(log_prob * pos_mask).sum(1) / n_pos
        loss = loss + (1.0 - alpha) * supcon.mean()

    if alpha > 0.0:
        n_tax = tax_mask.sum(1, keepdim=True).to(sim.dtype)
        imp = torch.exp(beta * sim) * tax_mask
        imp_mean = imp.sum(1, keepdim=True) / n_tax.clamp(min=1)
        reweighted = (imp * exp_sim).sum(1, keepdim=True) / imp_mean.clamp(min=1e-12)  # R_i
        q = (reweighted - tau_plus * n_tax * exp_sim) / (1.0 - tau_plus)  # per (i, p)
        q = torch.maximum(q, n_tax * math.exp(-1.0 / temperature))
        q = torch.where(n_tax > 0, q, torch.zeros_like(q))
        log_prob = sim - torch.log(q + sum_other)
        taxcl = -(log_prob * pos_mask).sum(1) / n_pos
        loss = loss + alpha * taxcl.mean()

    return loss
