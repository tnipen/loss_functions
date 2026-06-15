import os
import sys
import numpy as np
import matplotlib.pylab as mpl


def main():
    N = 1000000

    y = np.random.randn(N, 1)  # Targets

    # Compute the scores for these standard deviations
    sample_stds = np.linspace(0, 2, 101)
    score = np.zeros(len(sample_stds))

    for i, s in enumerate(sample_stds):
        # Simulate two ensemble members
        x1 = np.random.randn(N, 1)*s
        x2 = np.random.randn(N, 1)*s

        score[i] = afcrps(x1, x2, y)

    mpl.plot(sample_stds, score)
    # mpl.ylim(bottom=0)
    mpl.show()

def afcrps(x1, x2, target, alpha=0.95):
    mae = np.mean(np.abs(x1 - target) + np.abs(x2 - target))
    spread = np.mean(np.abs(x1 - x2))

    score = mae / 2  - alpha * spread / 2

    return score

def safcrps(x1, x2, target, alpha=0.95, adj_coeff=0.8):
    """Spread-adjusted afCRPS"""
    mean = (x1+x2)/2
    x11 = mean + (x1 - mean)*adj_coeff
    x22 = mean + (x2 - mean)*adj_coeff

    return afcrps(x11, x22, target, alpha)

def spreadskill(x1, x2, target, alpha=0.95):
    spread = ((x1 - x2)/2)**2
    ens_mean = (x1 + x2) / 2
    skill = (ens_mean - target)**2
    extra_term = np.mean((spread - skill)**2)
    return extra_term

def sass(x1, x2, target, alpha=0.95):
    spread = np.mean(((x1 - x2)/2)**2)
    ens_mean = (x1 + x2) / 2
    skill = (ens_mean - target)**2
    extra_term = np.mean((ens_mean - target)**2)
    weight = 0.1
    return afcrps(x1, x2, target, alpha) + weight * extra_term


if __name__ == "__main__":
    # print(spreadskill(0, 1, 0))
    main()
