# Adapted from WeSpeaker (Apache 2.0):
# https://github.com/wenet-e2e/wespeaker/blob/c9ec537b53fe1e04525be74b2550ee95bed3a891/wespeaker/models/projections.py#L243
"""SphereFace2 loss, C-type margin (cos(theta) - m).

    [1] Exploring Binary Classification Loss for Speaker Verification, ICASSP 2023
    [2] SphereFace2: Binary classification is all you need for deep face recognition
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SphereFace2(nn.Module):
    """embedding (B, nout), labels (B,) -> scalar loss.

    ``jt=True`` (large-margin fine-tuning) keeps a weight of 3 * nclasses rows so
    that the speed-perturbed pretraining head (3 x 5994 classes) loads as is, and
    trains only its first nclasses rows (the speakers at speed 1.0, which come
    first in the sorted speaker list).
    """

    def __init__(self, nout, nclasses, scale=32.0, margin=0.2, lambda_=0.7, t=3,
                 jt=False):
        # not super(): framework adapters put their loss base class next in the MRO
        nn.Module.__init__(self)
        self.in_features = nout
        self.out_features = nclasses
        self.scale = scale
        self.jt = jt
        self.weight = nn.Parameter(torch.FloatTensor(nclasses * 3 if jt else nclasses, nout))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(1, 1))
        self.t = t
        self.lambda_ = lambda_
        self.margin = margin

    def fun_g(self, z, t: int):
        return 2 * torch.pow((z + 1) / 2, t) - 1

    def forward(self, input, label):
        if self.jt:
            w1, w2, w3 = torch.split(self.weight, self.out_features, dim=0)
            used_W = w1 + 0 * w2 + 0 * w3
        else:
            used_W = self.weight
        if label.dim() == 2:
            label = label.squeeze(1)
        cos = F.linear(F.normalize(input), F.normalize(used_W))

        g = self.fun_g(cos, self.t)
        cos_m_theta_p = self.scale * (g - self.margin) + self.bias[0][0]
        cos_m_theta_n = self.scale * (g + self.margin) + self.bias[0][0]
        cos_p_theta = self.lambda_ * torch.log(1 + torch.exp(-1.0 * cos_m_theta_p))
        cos_n_theta = (1 - self.lambda_) * torch.log(1 + torch.exp(cos_m_theta_n))

        target_mask = input.new_zeros(cos.size())
        target_mask.scatter_(1, label.view(-1, 1).long(), 1.0)
        nontarget_mask = 1 - target_mask
        loss = (target_mask * cos_p_theta + nontarget_mask * cos_n_theta).sum(1).mean()
        return loss

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"scale={self.scale}, lambda_={self.lambda_}, margin={self.margin}, "
                f"t={self.t}, jt={self.jt}")
