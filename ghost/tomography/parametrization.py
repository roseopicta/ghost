"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Physical covariance matrix parametrizations
"""

from typing import Protocol

import jax
import jax.nn as nn
import jax.numpy as jnp
import jax.scipy as jsp

from ghost import gaussian_utils


class Parametrization(Protocol):
    @property
    def dimension(self) -> int: ...

    def sigma(self, parameters: jnp.ndarray) -> jnp.ndarray: ...


class GibbsParametrization(Parametrization):
    def __init__(self, num_modes: int):
        self.n = num_modes

    @property
    def dimension(self) -> int:
        n = self.n
        return n * (2 * n + 1)

    def sigma(self, theta: jnp.ndarray) -> jnp.ndarray:
        if theta.ndim != 1 or theta.shape[0] != self.dimension:
            raise ValueError(
                f"Expected theta with shape ({num_parameters},), got {theta.shape}."
            )
        n, m = self.n, self.n * 2
        omega = gaussian_utils.symplectic_form(n).astype(theta.dtype)

        # Unique Cholesky factor with strictly positive diagonal.
        indices = jnp.tril_indices(m)
        L = jnp.zeros((m, m), dtype=theta.dtype)
        L = L.at[indices].set(theta)

        diagonal_indices = jnp.diag_indices(m)
        L = L.at[diagonal_indices].set(nn.softplus(L[diagonal_indices]))

        G = L @ L.T

        # coth(X/2) = (exp(X) - I)^(-1) (exp(X) + I).
        K = 1j * (omega @ G)
        E = jsp.linalg.expm(K)
        I = jnp.eye(m, dtype=E.dtype)
        coth_half_K = jnp.linalg.solve(E - I, E + I)
        V_complex = coth_half_K @ (1j * omega)
        V = jnp.real(V_complex)
        return 0.5 * (V + V.T)


class WilliamsonParametrization(Parametrization):
    def __init__(self, num_modes: int):
        self.n = num_modes

    @property
    def dimension(self) -> int:
        n = self.n
        return 2 * n * (n + 1)

    def sigma(self, theta: jnp.ndarray) -> jnp.ndarray:
        if theta.ndim != 1 or theta.shape[0] != self.dimension:
            raise ValueError(
                f"Expected theta with shape ({num_parameters},), got {theta.shape}."
            )
        n, m = self.n, self.n * 2

        omega = gaussian_utils.symplectic_form(n).astype(theta.dtype)
        indices = jnp.triu_indices(m)

        T = jnp.zeros((m, m), dtype=jnp.float32)
        T = T.at[indices].set(theta[n:])
        T = T + T.T - jnp.diag(jnp.diag(T))

        A = omega @ T / 2
        # S = (jnp.eye(m) + A) @ jnp.linalg.inv(jnp.eye(m) - A)
        I = jnp.eye(m)
        S = jnp.linalg.solve(I - A, I + A)

        # lam = 1 + theta[:n] ** 2
        lam = 1 + jnp.exp(-5.0 + theta[:n])
        D = jnp.diag(jnp.repeat(lam, 2))
        return S @ D @ S.T
