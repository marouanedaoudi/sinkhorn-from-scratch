# sinkhorn-from-scratch

Learning entropy-regularized optimal transport by implementing it from scratch in NumPy, step by step, and checking every result against the [POT](https://pythonot.github.io/) library.

This repository is my preparation for a research internship on optimal transport and differential privacy. The final goal is to understand how the entropic regularization strength $\lambda$ shapes the dual potentials, and why this matters when gradients are clipped and noised (DP-SGD).

## Roadmap

| # | Notebook | Topic | Status |
|---|----------|-------|--------|
| 1 | `01_exact_ot.ipynb` | Discrete OT as a linear program, transport plans, Wasserstein distance | Done |
| 2 | `02_sinkhorn.ipynb` | Entropic OT, log-domain Sinkhorn iterations, effect of $\lambda$ on the plan | Planned |
| 3 | `03_dual_potentials.ipynb` | Recovering the dual potentials $(f_\lambda, g_\lambda)$ and how their regularity changes with $\lambda$ | Planned |
| 4 | `04_sinkhorn_divergence.ipynb` | Debiased Sinkhorn divergence $S_\lambda$: interpolation between Wasserstein ($\lambda \to 0$) and MMD ($\lambda \to \infty$) | Planned |
| 5 | `05_noisy_gradient_flow.ipynb` | Toy gradient flow driven by $\nabla g_\lambda$, with gradient clipping and Gaussian noise: which $\lambda$ works best? | Planned |

## Structure

```
sinkhorn-from-scratch/
├── notebooks/   # one notebook per step
├── ot/          # from-scratch implementations (NumPy only)
├── tests/       # comparisons against POT
└── notes/       # LaTeX derivations (primal, dual, Sinkhorn updates)
```

## Setup

```bash
git clone https://github.com/marouanedaoudi/sinkhorn-from-scratch.git
cd sinkhorn-from-scratch
pip install numpy scipy matplotlib pot jupyter pytest
```

## References

- G. Peyré and M. Cuturi, *Computational Optimal Transport*, Foundations and Trends in Machine Learning, 2019.
- J. Feydy et al., *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*, AISTATS 2019.
- T. Cao et al., *Don't Generate Me: Training Differentially Private Generative Models with Sinkhorn Divergence*, NeurIPS 2021.

## License

MIT
