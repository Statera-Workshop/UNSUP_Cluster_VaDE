"""deep_cluster.py - deep clustering on Crop36, first-pass convergence check (S).

    python p3/deep_cluster.py --model idec      # idec | vade
Data: Crop36 (FashionLetters36 object crops), 64 px averaged down to 32 px, flattened (1024); train on all
train crops of the 36 classes, cluster the test crops. Metric: NMI with the 36 classes (also Hungarian ACC).
Reference: NMI of the same cluster sizes at random. Pass: training loss decreased and NMI > reference + 0.05.

IDEC (Guo et al. 2017): MLP autoencoder d-500-500-2000-10 (as in DEC), reconstruction pretraining, k-means on the
latent for the 36 centres, then joint loss = reconstruction + 0.1 * KL(P || Q) with Student-t soft assignment Q
and target P refreshed every 140 steps. The logged loss is the whole procedure (pretraining, then joint loss).
VaDE (Jiang et al. 2017): same autoencoder as a VAE (Gaussian decoder, MSE), pretraining as an autoencoder, the
GMM prior (36 components, diagonal) initialised by a GMM fit on the latent means, then the VaDE ELBO with the
GMM parameters learned jointly. The logged loss is the ELBO phase only (the pretraining loss has another scale).
Workshop deviations: Gaussian (MSE) instead of Bernoulli likelihood; no layer-wise SAE pretraining; Adam.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import cluster_acc, common, finish, loss_decreased, make_run, nmi, nmi_chance, seed  # noqa: E402

K, Z = 36, 10


def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class AE(nn.Module):
    def __init__(self, d, vae=False):
        super().__init__()
        self.enc = mlp([d, 500, 500, 2000], last_act=True)
        self.mu = nn.Linear(2000, Z)
        self.lv = nn.Linear(2000, Z) if vae else None
        self.dec = mlp([Z, 2000, 500, 500, d])

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), (self.lv(h) if self.lv is not None else None)


def batches(x, bs, rng):
    while True:
        for i in torch.split(torch.from_numpy(rng.permutation(len(x))).to(x.device), bs):
            if len(i) == bs:
                yield x[i]


def soft_assign(z, mu, alpha=1.0):
    q = (1 + torch.cdist(z, mu) ** 2 / alpha) ** (-(alpha + 1) / 2)
    return q / q.sum(1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["idec", "vade"])
    ap.add_argument("--pre-steps", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, meta = common.load_crops(dev)
    prep = lambda x: F.avg_pool2d(x, 2).flatten(1)                    # noqa: E731  [-1, 1], 1024
    xtr, xte, yte = prep(data["train"][0]), prep(data["test"][0]), data["test"][1].cpu().numpy()
    run = make_run(f"ua_{a.model}", "UNSUP_A", "S-train", a.max_min)
    net = AE(xtr.shape[1], vae=a.model == "vade").to(dev)
    it = batches(xtr, a.bs, rng)

    opt = torch.optim.Adam(net.parameters(), 1e-3)                    # 1) autoencoder pretraining
    for step in range(a.pre_steps):
        x = next(it)
        loss = F.mse_loss(net.dec(net.encode(x)[0]), x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, **({"loss": loss.item()} if a.model == "idec" else {"loss_pre": loss.item()}))
    with torch.no_grad():
        ztr = torch.cat([net.encode(xtr[i:i + 2048])[0] for i in range(0, len(xtr), 2048)])

    if a.model == "idec":
        from sklearn.cluster import KMeans
        km = KMeans(K, n_init=10, random_state=s).fit(ztr.cpu().numpy())
        mu = nn.Parameter(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=dev))
        opt = torch.optim.Adam(list(net.parameters()) + [mu], 1e-4)
        P_all = None
        for step in range(a.steps):
            if step % 140 == 0:                                          # refresh target distribution
                with torch.no_grad():
                    q = soft_assign(torch.cat([net.encode(xtr[i:i + 2048])[0] for i in range(0, len(xtr), 2048)]), mu)
                    p = q ** 2 / q.sum(0)
                    P_all = p / p.sum(1, keepdim=True)
            idx = torch.from_numpy(rng.choice(len(xtr), a.bs, replace=False)).to(dev)
            x = xtr[idx]
            z = net.encode(x)[0]
            rec = F.mse_loss(net.dec(z), x)
            kl = F.kl_div(soft_assign(z, mu).log(), P_all[idx], reduction="batchmean")
            loss = rec + 0.1 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(a.pre_steps + step, loss=loss.item(), rec=rec.item(), kl=kl.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            pred = soft_assign(net.encode(xte)[0], mu).argmax(1).cpu().numpy()
    else:
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(K, covariance_type="diag", random_state=s, reg_covar=1e-4).fit(ztr.cpu().numpy())
        pi_logit = nn.Parameter(torch.tensor(np.log(gmm.weights_), dtype=torch.float32, device=dev))
        mu_c = nn.Parameter(torch.tensor(gmm.means_, dtype=torch.float32, device=dev))
        lv_c = nn.Parameter(torch.tensor(np.log(gmm.covariances_), dtype=torch.float32, device=dev))
        with torch.no_grad():
            net.lv.weight.zero_()
            net.lv.bias.fill_(-4.0)
        opt = torch.optim.Adam(list(net.parameters()) + [pi_logit, mu_c, lv_c], 5e-4)

        def gamma_and_elbo(x):
            mu, lv = net.encode(x)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            rec = F.mse_loss(net.dec(z), x, reduction="none").sum(1)          # Gaussian, unit variance up to a const
            logpi = F.log_softmax(pi_logit, 0)
            log_pzc = -0.5 * (((z[:, None] - mu_c) ** 2) / lv_c.exp() + lv_c + math.log(2 * math.pi)).sum(2)
            gam = F.softmax(logpi + log_pzc, 1)
            kl = 0.5 * (gam * (lv_c[None] + (lv.exp()[:, None] + (mu[:, None] - mu_c) ** 2) / lv_c.exp()[None]
                                ).sum(2)).sum(1) \
                - (gam * (logpi - (gam + 1e-10).log())).sum(1) - 0.5 * (1 + lv).sum(1)
            return gam, (0.5 * rec + kl).mean()

        for step in range(a.steps):
            x = next(it)
            _, loss = gamma_and_elbo(x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(a.pre_steps + step, loss=loss.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            mu, _ = net.encode(xte)
            logpi = F.log_softmax(pi_logit, 0)
            log_pzc = -0.5 * (((mu[:, None] - mu_c) ** 2) / lv_c.exp() + lv_c).sum(2)
            pred = (logpi + log_pzc).argmax(1).cpu().numpy()

    v, ch, acc = nmi(yte, pred), nmi_chance(yte, pred), cluster_acc(yte, pred)
    conv = loss_decreased(run)
    ok = conv and v > ch + 0.05
    reason = "converged, NMI above random assignment + 0.05" if ok else \
        ("no loss decrease" if not conv else "NMI not above random assignment + 0.05")
    finish(run, "pass" if ok else "fail", reason, "NMI", v, ch,
           f"ACC {acc:.3f}, {len(np.unique(pred))} clusters used, test {len(yte)} crops, "
           f"pretrain {a.pre_steps} + {a.steps} steps")


if __name__ == "__main__":
    main()
