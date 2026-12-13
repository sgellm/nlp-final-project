"""Length-scaling analysis of results.csv (pipeline step 3). CPU only, no models.

Main questions:
  1. TPR at the calibrated 1% FPR vs text length, per attack and strength.
  2. Does the attack's damage per token stay constant as text grows? For KGW,
       z = sqrt(T) * (p_eff - gamma) / sqrt(gamma * (1 - gamma)),   T = scored tokens,
     where p_eff is the green fraction left after the attack. If p_eff is the same at every
     length, z grows like sqrt(T) and any attack with p_eff > gamma loses to a long enough text.
     Only an attack that pushes p_eff down to gamma (ideally paraphrase) wins at every length.
  3. Minimum length that gets TPR >= target, and weakest attack strength that gets TPR <= target.
  4. TPR vs BERTScore: what does evading cost in meaning?
"""

import numpy as np
import pandas as pd

from . import config

ATTACK_ORDER = ["random_edit", "char_edit", "synonym", "dilution", "paraphrase"]
KEYS = ["gamma", "delta", "attack", "strength"]


def load_wm(path=None):
    """Watermarked rows only. strength is 0 for unattacked and paraphrase (they have none)."""
    res = pd.read_csv(path or config.RESULTS_PATH)
    wm = res[res.source == "wm"].copy()
    wm["strength"] = wm["strength"].fillna(0.0)
    return wm


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def tpr_table(wm):
    """TPR with a 95% Wilson interval per (gamma, delta, attack, strength, length)."""
    g = wm.groupby(KEYS + ["length"])["detected"].agg(k="sum", n="count").reset_index()
    g["tpr"] = g.k / g.n
    g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


def effective_green_rate(wm):
    """Mean z and the green fraction it implies, p_eff = gamma + z * sqrt(gamma(1-gamma)/T).

    T uses num_tokens after re-tokenizing, so attacks that change the length are handled.
    """
    d = wm.dropna(subset=["z_score"]).copy()
    d["T"] = (d.num_tokens - 1).clip(lower=1)
    d["p_eff"] = d.gamma + d.z_score * np.sqrt(d.gamma * (1 - d.gamma) / d["T"])
    out = d.groupby(KEYS + ["length"]).agg(z=("z_score", "mean"), p_eff=("p_eff", "mean"), tokens=("T", "mean")).reset_index()
    return out


def scaling_fit(peff):
    """Per condition: slope of log(mean z) against log(length) over lengths with mean z > 0.

    0.5 means z grows like sqrt(length): the attack leaves a fixed fraction of the signal
    and more text always wins. Near 0 means the signal does not accumulate (attack drove
    p_eff to gamma). Also reports the spread of p_eff across lengths.
    """
    rows = []
    for key, g in peff.groupby(KEYS):
        g = g[g.z > 0]
        slope = np.polyfit(np.log(g.length), np.log(g.z), 1)[0] if len(g) >= 3 else np.nan
        full = peff[(peff[KEYS] == key).all(axis=1)]
        rows.append(dict(zip(KEYS, key)) | {"loglog_slope": slope, "p_eff_mean": full.p_eff.mean(), "p_eff_sd_over_lengths": full.p_eff.std()})
    return pd.DataFrame(rows)


def min_length_to_detect(tpr, target=0.9):
    """Shortest length with TPR >= target; NaN if even the longest length misses it."""
    ok = tpr[tpr.tpr >= target]
    m = ok.groupby(KEYS)["length"].min().rename("min_length")
    allk = tpr[KEYS].drop_duplicates().set_index(KEYS)
    return allk.join(m).reset_index()


def evasion_strength(tpr, max_tpr=0.5):
    """Weakest strength that pushes TPR to <= max_tpr, per (gamma, delta, attack, length).
    NaN means no tested strength evades at that length."""
    t = tpr[(tpr.attack != "none")]
    ok = t[t.tpr <= max_tpr]
    m = ok.groupby(["gamma", "delta", "attack", "length"])["strength"].min().rename("min_strength")
    allk = t[["gamma", "delta", "attack", "length"]].drop_duplicates().set_index(["gamma", "delta", "attack", "length"])
    return allk.join(m).reset_index()


def quality_tradeoff(wm, tpr):
    q = wm[wm.attack != "none"].groupby(KEYS + ["length"]).agg(bertscore=("bertscore", "mean"), perplexity=("perplexity", "mean")).reset_index()
    return tpr.merge(q, on=KEYS + ["length"])


def roc_auc_by_length(res_all):
    """AUROC of z_score (wm vs negatives) per (attack, strength, gamma, length), threshold free.
    Complements TPR at a calibrated threshold. Pass the full results.csv."""
    from sklearn.metrics import roc_auc_score

    neg = res_all[res_all.source != "wm"]
    wm = res_all[res_all.source == "wm"].copy()
    wm["strength"] = wm["strength"].fillna(0.0)
    rows = []
    for (g, d, a, s, L), grp in wm.groupby(KEYS + ["length"]):
        n = neg[(neg.gamma == g) & (neg.length == L)]
        y = np.r_[np.ones(len(grp)), np.zeros(len(n))]
        sc = np.r_[grp.z_score.fillna(0), n.z_score.fillna(0)]
        rows.append(dict(gamma=g, delta=d, attack=a, strength=s, length=L, auroc=roc_auc_score(y, sc)))
    return pd.DataFrame(rows)


# Plots

def _style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _len_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(config.LENGTHS)
    ax.set_xticklabels(config.LENGTHS)
    ax.minorticks_off()
    ax.set_xlabel("text length (tokens)")


def plot_tpr_vs_length(tpr, gamma, delta):
    """One panel per attack, one line per strength, dashed black = no attack."""
    plt = _style()
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    base = tpr[(tpr.gamma == gamma) & (tpr.delta == delta) & (tpr.attack == "none")]
    for ax, atk in zip(axes, ATTACK_ORDER):
        sub = tpr[(tpr.gamma == gamma) & (tpr.delta == delta) & (tpr.attack == atk)]
        for s, g in sub.groupby("strength"):
            ax.errorbar(g.length, g.tpr, yerr=[(g.tpr - g.lo).clip(lower=0), (g.hi - g.tpr).clip(lower=0)], marker="o", ms=4, capsize=2, label=None if atk == "paraphrase" else f"{s:g}")
        ax.plot(base.length, base.tpr, "k--", label="no attack")
        ax.set_title(atk)
        _len_axis(ax)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7, title="strength" if atk != "paraphrase" else None)
    axes[0].set_ylabel(f"TPR @ {config.TARGET_FPR:.0%} FPR")
    fig.suptitle(f"Detection vs length, gamma={gamma}, delta={delta}")
    fig.tight_layout()
    return fig


def plot_tpr_vs_strength(tpr, gamma, delta):
    """One panel per attack with strength (dilution: human fraction), one line per length."""
    plt = _style()
    atks = [a for a in ATTACK_ORDER if a != "paraphrase"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, atk in zip(axes, atks):
        sub = tpr[(tpr.gamma == gamma) & (tpr.delta == delta) & (tpr.attack == atk)]
        for i, (L, g) in enumerate(sub.groupby("length")):
            ax.plot(g.strength, g.tpr, marker="o", ms=4, color=cmap(i / max(1, len(config.LENGTHS) - 1)), label=str(L))
        ax.set_title(atk)
        ax.set_xlabel("attack strength")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7, title="length")
    axes[0].set_ylabel(f"TPR @ {config.TARGET_FPR:.0%} FPR")
    fig.tight_layout()
    return fig


def plot_peff(peff, gamma, delta):
    """Effective green fraction vs length. Flat lines = fixed damage per token = sqrt(T) scaling.
    Dotted line is gamma, the value of unwatermarked text."""
    plt = _style()
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    base = peff[(peff.gamma == gamma) & (peff.delta == delta) & (peff.attack == "none")]
    for ax, atk in zip(axes, ATTACK_ORDER):
        sub = peff[(peff.gamma == gamma) & (peff.delta == delta) & (peff.attack == atk)]
        for s, g in sub.groupby("strength"):
            ax.plot(g.length, g.p_eff, marker="o", ms=4, label=None if atk == "paraphrase" else f"{s:g}")
        ax.plot(base.length, base.p_eff, "k--", label="no attack")
        ax.axhline(gamma, color="gray", ls=":")
        ax.set_title(atk)
        _len_axis(ax)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("effective green fraction")
    fig.tight_layout()
    return fig


def plot_tradeoff(tq, gamma, delta):
    """TPR against BERTScore. Each point is one (attack, strength, length). Bottom right is the
    attacker's goal: detection gone, meaning kept."""
    plt = _style()
    sub = tq[(tq.gamma == gamma) & (tq.delta == delta)]
    fig, axes = plt.subplots(1, len(config.LENGTHS), figsize=(4 * len(config.LENGTHS), 3.8), sharey=True, sharex=True)
    for ax, L in zip(axes, config.LENGTHS):
        for atk in ATTACK_ORDER:
            s = sub[(sub.attack == atk) & (sub.length == L)]
            ax.scatter(s.bertscore, s.tpr, label=atk, s=30)
        ax.set_title(f"length {L}")
        ax.set_xlabel("BERTScore vs unattacked")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("TPR")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    return fig