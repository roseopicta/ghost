# 👻 Gaussian Homodyne Optical State Tomography

This repository contains a collection of tomography routines for null-mean Gaussian states.
They all estimate the covariance matrix of a multimode state from homodyne samples,
each batch of samples being taken along a set of known measured modes:

* Moment matching, optionally reweighted (`moment_matching`)
* Maximum likelihood by gradient ascent, with L-BFGS or Adam (`mle_gradient_ascent`); the Adam variant follows Roh et al [2] with a minor change in parametrization
* Maximum likelihood by EM (`mle_expectation_maximization`)
* Maximum likelihood by Fisher scoring (`mle_fisher_scoring`)
* Maximum likelihood by multiplicative updates (`mle_multiplicative_update`), the method of Řeháček et al [1]
* Bayesian samplers (work in progress)

The gradient ascent routine can also fit measurements, taken without a phase reference, of the squeezing and anti-squeezing of each measured mode, as acquired by a spectrum analyzer with a scanned free-running LO (`mle_gradient_ascent.estimate_from_spectrum`).

`ghost.postprocessing` rotates an estimate to a chosen phase convention, and `ghost.evaluation_datasets` generates synthetic data, including some examples from [2].

## Setup

Create a virtual environment if needed:

```shell
pyenv virtualenv 3.12 ghost
pyenv activate ghost
pyenv local ghost
```

Get the code from this repository:

```shell
git clone https://github.com/roseopicta/ghost.git
cd ghost
pip install -e .
```

## Usage example

Tomography of a two-mode squeezed state, at 50 homodyne phases, 1000 quadrature measurements per phase.

```python
from ghost import evaluation_datasets, gaussian_utils
from ghost.tomography import mle_gradient_ascent

d = evaluation_datasets.tms_dataset(num_phase_values=50, num_samples=1000)
sigma_hat = mle_gradient_ascent.estimate(d.samples, d.measured_modes)
print(gaussian_utils.fidelity(d.sigma, sigma_hat))
```

`samples` has shape (measurement configurations, samples, measured quadratures) and `measured_modes` has shape (measurement configurations, measured quadratures, 2 x modes).

Covariance matrices follow the xpxp convention, with a vacuum variance of 1.

## Scripts

Simple script to run a single tomography method on a single dataset. Uncomment to try things:

```shell
python scripts/playground.py
```

Full benchmark of all estimators on all datasets (takes about 20 minutes to run):

```shell
python scripts/benchmark.py
```

The benchmark compares fidelity, likelihood (gap with the maximum), run time, physicality of the estimates and convergence trajectories.
The datasets and metrics are inspired by Roh et al [2]. Tables and plots are written to `results/`; the latest run is published in the [`results` branch](https://github.com/roseopicta/ghost/tree/results).

## Citation

This code is used in upcoming work; this section will point to relevant papers.

To cite the github repository:

```bibtex
@misc{ghost,
  author       = {Gillet, {\\'E}milie},
  title        = {ghost: Gaussian Homodyne Optical State Tomography},
  year         = {2026},
  howpublished = {\url{https://github.com/roseopicta/ghost}}
}
```

The EM algorithm is exposed in the supplementary of:

```bibtex
@misc{gillet2026photonicclusterstatestime,
      title={Photonic cluster states across time and frequency},
      author={Émilie Gillet and Bastien Oriot and Raúl Leonardo Rincón Celis and Valentina Parigi},
      year={2026},
      eprint={2612.29116},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2612.29116},
}
```

## References

[1] J. Řeháček et al., *Effective method to estimate multidimensional Gaussian states*, Phys. Rev. A 79, 032111 (2009).

[2] C. Roh, G. Gwak, Y.-D. Yoon and Y.-S. Ra, *Experimental Quantum Tomography of Multimode Gaussian States*, arXiv:2603.21380 (2026).
