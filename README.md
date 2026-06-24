# 👻 Gaussian Homodyne Optical State Tomography

This repository contains a collection of tomography routines for gaussian states, from homodyne measurements:

* Moment-matching (botched method of moments)
* Maximum-likelihood using naive gradient ascent (Adam)
* Maximum-likelihood using EM
* Gibbs sampling
* (more to come)

## Setup

Create a virtual environment if needed:

```shell
pyenv virtualenv 3.12 ghost
pyenv activate ghost
pyenv local ghost
```

Get the code form this project:

```shell
git clone https://github.com/roseopicta/ghost.git
cd ghost
pip install -e .
```

Run some scripts!

```shell
python scripts/benchmark.py
```
