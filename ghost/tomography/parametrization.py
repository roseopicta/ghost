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


def _h(x):
    """h(x) = x coth(x/2)."""
    threshold = jnp.sqrt(jnp.finfo(x.dtype).eps)
    small = jnp.abs(x) < threshold
    x_safe = jnp.where(small, jnp.ones_like(x), x)
    regular = x_safe / jnp.tanh(x_safe / 2)
    series = 2 + x**2 / 6 - x**4 / 360
    return jnp.where(small, series, regular)


def _h_prime(x):
    """Derivative of h(x) = x coth(x/2)."""
    threshold = jnp.sqrt(jnp.finfo(x.dtype).eps)
    small = jnp.abs(x) < threshold
    x_safe = jnp.where(small, jnp.ones_like(x), x)
    t = jnp.tanh(x_safe / 2)
    regular = 1 / t - 0.5 * x_safe * (1 - t**2) / t**2
    series = x / 3 - x**3 / 90 + x**5 / 2520
    return jnp.where(small, series, regular)


@jax.custom_jvp
def hermitian_h(H):
    """Hermitian matrix function H coth(H/2)."""
    H = 0.5 * (H + H.conj().T)
    eigenvalues, U = jnp.linalg.eigh(H)
    return (U * _h(eigenvalues)[None, :]) @ U.conj().T


@hermitian_h.defjvp
def hermitian_h_jvp(primals, tangents):
    """Fréchet derivative, regular even at degenerate eigenvalues."""
    (H,), (dH,) = primals, tangents

    H = 0.5 * (H + H.conj().T)
    dH = 0.5 * (dH + dH.conj().T)

    eigenvalues, U = jnp.linalg.eigh(H)
    h_values = _h(eigenvalues)

    result = (U * h_values[None, :]) @ U.conj().T

    # Transform the perturbation to the eigenbasis.
    dH_eigenbasis = U.conj().T @ dH @ U

    lambda_i = eigenvalues[:, None]
    lambda_j = eigenvalues[None, :]
    gaps = lambda_i - lambda_j

    h_i = h_values[:, None]
    h_j = h_values[None, :]

    scale = jnp.maximum(1.0, jnp.max(jnp.abs(eigenvalues)))
    tolerance = jnp.sqrt(jnp.finfo(eigenvalues.dtype).eps) * scale
    close = jnp.abs(gaps) <= tolerance

    safe_gaps = jnp.where(close, jnp.ones_like(gaps), gaps)
    divided_difference = (h_i - h_j) / safe_gaps

    midpoint = 0.5 * (lambda_i + lambda_j)
    loewner = jnp.where(
        close,
        _h_prime(midpoint),
        divided_difference,
    )

    dresult = U @ (loewner * dH_eigenbasis) @ U.conj().T
    dresult = 0.5 * (dresult + dresult.conj().T)

    return result, dresult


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
                f"Expected theta with shape ({self.dimension},), got {theta.shape}."
            )
        n, m = self.n, self.n * 2
        omega = gaussian_utils.symplectic_form(n).astype(theta.dtype)

        # Unique Cholesky factor with strictly positive diagonal.
        indices = jnp.tril_indices(m)
        L = jnp.zeros((m, m), dtype=theta.dtype)
        L = L.at[indices].set(theta)

        diagonal_indices = jnp.diag_indices(m)
        L = L.at[diagonal_indices].set(nn.softplus(L[diagonal_indices]))
        H = L.T @ (1j * omega) @ L
        hH = hermitian_h(H)
        L_inv = jnp.linalg.solve(L, jnp.eye(m, dtype=L.dtype))
        V_complex = L_inv.T @ hH @ L_inv

        V = jnp.real(V_complex)
        return 0.5 * (V + V.T)


class NaiveGibbsParametrization(Parametrization):
    def __init__(self, num_modes: int):
        self.n = num_modes

    @property
    def dimension(self) -> int:
        n = self.n
        return n * (2 * n + 1)

    def sigma(self, theta: jnp.ndarray) -> jnp.ndarray:
        if theta.ndim != 1 or theta.shape[0] != self.dimension:
            raise ValueError(
                f"Expected theta with shape ({self.dimension},), got {theta.shape}."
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

    def factors(self, theta: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        if theta.ndim != 1 or theta.shape[0] != self.dimension:
            raise ValueError(
                f"Expected theta with shape ({self.dimension},), got {theta.shape}."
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
        lam = 1 + jax.nn.softplus(theta[:n])

        D = jnp.diag(jnp.repeat(lam, 2))
        return S, D

    def sigma(self, theta: jnp.ndarray) -> jnp.ndarray:
        S, D = self.factors(theta)
        return S @ D @ S.T
