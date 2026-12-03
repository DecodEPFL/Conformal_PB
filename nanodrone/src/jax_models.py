"""
Controller architecture. PsiU is an acyclic REN (Recurrent Equilibrium Network) in JAX/Equinox, contracting
for every value of its free parameters. Controller adds the learned input schedule to the REN input; the IMC
residual it receives is formed in src/jax_rollout.py.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


class PsiU(eqx.Module):
    """Acyclic REN implementation."""

    n_xi: int = eqx.field(static=True)
    l: int = eqx.field(static=True)
    epsilon: float = eqx.field(static=True)
    inner_output_gain: float = eqx.field(static=True)

    X: jax.Array
    Y: jax.Array
    B2: jax.Array
    C2: jax.Array
    D21: jax.Array
    D22: jax.Array
    D12: jax.Array

    def __init__(
        self,
        n: int,
        m: int,
        n_xi: int,
        l: int,
        *,
        key: jax.Array,
        std_ini_param: float,
        inner_output_gain: float,
        epsilon: float = 1e-3,
    ) -> None:
        self.n_xi = n_xi
        self.l = l
        self.epsilon = epsilon
        self.inner_output_gain = inner_output_gain

        k1, k2, k3, k4, k5, k6, k7 = jr.split(key, 7)
        std = std_ini_param
        self.X = std * jr.normal(k1, (2 * n_xi + l, 2 * n_xi + l))
        self.Y = std * jr.normal(k2, (n_xi, n_xi))
        self.B2 = std * jr.normal(k3, (n_xi, n))
        self.C2 = std * jr.normal(k4, (m, n_xi))
        self.D21 = std * jr.normal(k5, (m, l))
        self.D22 = std * jr.normal(k6, (m, n))
        self.D12 = std * jr.normal(k7, (l, n))

    def _derived_matrices(self) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Build constrained REN matrices from free parameters."""
        n_xi = self.n_xi
        l = self.l
        dtype = self.X.dtype

        H = self.X.T @ self.X + self.epsilon * jnp.eye(2 * n_xi + l, dtype=dtype)

        H11 = H[:n_xi, :n_xi]
        H21 = H[n_xi : n_xi + l, :n_xi]
        H22 = H[n_xi : n_xi + l, n_xi : n_xi + l]
        H31 = H[n_xi + l :, :n_xi]
        H32 = H[n_xi + l :, n_xi : n_xi + l]
        H33 = H[n_xi + l :, n_xi + l :]

        P = H33
        F = H31
        B1 = H32
        E = 0.5 * (H11 + P + self.Y - self.Y.T)
        Lambda = 0.5 * jnp.diag(H22)
        D11 = -jnp.tril(H22, k=-1)
        C1 = -H21
        return F, B1, E, Lambda, C1, D11

    def __call__(self, w: jax.Array, xi: jax.Array) -> tuple[jax.Array, jax.Array]:
        F, B1, E, Lambda, C1, D11 = self._derived_matrices()

        def body(i: int, epsilon_vec: jax.Array) -> jax.Array:
            v = C1[i] @ xi + D11[i] @ epsilon_vec + self.D12[i] @ w
            eps_i = jnp.tanh(v / Lambda[i])
            return epsilon_vec.at[i].set(eps_i)

        epsilon_vec = jax.lax.fori_loop(
            0,
            self.l,
            body,
            jnp.zeros((self.l,), dtype=w.dtype),
        )

        E_xi_next = F @ xi + B1 @ epsilon_vec + self.B2 @ w
        xi_next = jnp.linalg.solve(E, E_xi_next)
        u = self.C2 @ xi + self.D21 @ epsilon_vec + self.D22 @ w
        return self.inner_output_gain * u, xi_next


class InputSchedule(eqx.Module):
    """Learned sequence s_t added to the REN input: u[t] for t < t_end and zero afterwards, a finite-energy
    signal that keeps the operator in L_p (Appendix B). It starts at zero."""

    u: jax.Array

    def __init__(self, n: int, t_end: int) -> None:
        self.u = jnp.zeros((t_end, n))

    def __call__(self, t: int | jax.Array) -> jax.Array:
        t_end = self.u.shape[0]
        return jnp.where(t < t_end, self.u[jnp.minimum(t, t_end - 1)], 0.0)


class Controller(eqx.Module):
    """Acyclic REN controller used by the MJX rollout: the REN plus a learned input schedule sp added to
    its input."""

    output_amplification: float = eqx.field(static=True)

    psi_u: PsiU
    sp: InputSchedule

    def __init__(
        self,
        n: int,
        m: int,
        n_xi: int,
        l: int,
        *,
        key: jax.Array,
        t_end: int,
        std_ini_param: float,
        output_amplification: float,
        psi_u_inner_output_gain: float,
    ) -> None:
        # The REN is initialised from the first of two subkeys, which fixes its parameters for each seed.
        key_psi_u = jr.split(key, 2)[0]
        self.output_amplification = output_amplification
        self.psi_u = PsiU(
            n,
            m,
            n_xi,
            l,
            key=key_psi_u,
            std_ini_param=std_ini_param,
            inner_output_gain=psi_u_inner_output_gain,
        )
        self.sp = InputSchedule(n, int(t_end))

    def step_from_signal(
        self,
        t: int | jax.Array,
        w_hat: jax.Array,
        xi: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate the REN on an already-formed feedback signal."""
        w_hat = w_hat + self.sp(t)
        u, xi_next = self.psi_u(w_hat, xi)
        return u * self.output_amplification, xi_next
