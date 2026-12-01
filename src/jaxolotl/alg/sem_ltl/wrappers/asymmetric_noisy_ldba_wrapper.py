"""Training-time wrapper for asymmetric actor-critic fine-tuning under proposition noise.

The wrapper sits around a *noisy task monitor*: ``NoisySemanticLDBAWrapper`` (hard
monitor) or any wrapper with the same contract, e.g. the learned GRU tracker. The
contract is:

  * the monitor has an array field ``noise_prob``;
  * its state exposes ``ldba`` and the ground-truth ``ldba_state``;
  * its observation is a ``SemanticLDBAObservation`` built from the *deployable*
    estimate of the automaton state.

This wrapper adds two things and changes nothing else:

  1. A per-episode noise level, drawn uniformly from ``noise_levels`` at reset.
  2. ``critic_embedding``: the semantic embedding of the **ground-truth** automaton
     state. Only the privileged critic reads it, and only during training.

The actor-facing fields (``features``, ``embedding``, ``epsilon_embeddings``,
``epsilon_mask``) are passed through unchanged from the monitor. Rewards and
termination stay with the monitor, which already derives them from ground truth.

Do not use this wrapper at evaluation time. Evaluation runs the plain monitor, whose
observations have no ``critic_embedding`` field at all.
"""

from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from jaxolotl.alg.curriculum.wrapper import CurriculumResetOptions
from jaxolotl.alg.sem_ltl.wrappers.semantic_ldba_wrapper import SemanticLDBAObservation
from jaxolotl.environments.environment import EnvTransition
from jaxolotl.environments.wrappers import EnvWrapper
from jaxolotl.environments.wrappers.wrapper import WrapperState


class AsymmetricSemanticLDBAObservation(SemanticLDBAObservation):
    """Semantic observation plus the privileged ground-truth state embedding."""

    critic_embedding: jax.Array  # embedding of the TRUE automaton state

    @classmethod
    def from_semantic(
        cls, obs: SemanticLDBAObservation, critic_embedding: jax.Array
    ) -> "AsymmetricSemanticLDBAObservation":
        return cls(
            features=obs.features,
            embedding=obs.embedding,
            epsilon_embeddings=obs.epsilon_embeddings,
            epsilon_mask=obs.epsilon_mask,
            critic_embedding=critic_embedding,
        )


class AsymmetricWrapperState(WrapperState):
    noise_prob: jax.Array  # noise level of the current episode


class AsymmetricNoisyLDBAWrapper(EnvWrapper[Any, Any, CurriculumResetOptions]):
    """Adds per-episode noise sampling and a privileged critic embedding.

    With ``privileged_critic=False`` the critic embedding is a copy of the actor's
    (deployable) embedding. This gives a symmetric-critic ablation with otherwise
    identical training.
    """

    noise_levels: jax.Array  # (num_levels,), float32
    privileged_critic: bool = eqx.field(static=True)

    def __init__(
        self,
        monitor: EnvWrapper,
        noise_levels: Sequence[float],
        privileged_critic: bool = True,
    ):
        if not hasattr(monitor, "noise_prob"):
            raise TypeError("monitor must have a `noise_prob` field")
        levels = jnp.asarray(noise_levels, dtype=jnp.float32)
        if levels.ndim != 1 or levels.shape[0] == 0:
            raise ValueError("noise_levels must be a non-empty 1-D sequence")
        if bool(jnp.any((levels < 0) | (levels > 1))):
            raise ValueError("noise levels must lie in [0, 1]")
        super().__init__(monitor)
        self.noise_levels = levels
        self.privileged_critic = privileged_critic

    def _monitor_at(self, noise_prob: jax.Array) -> EnvWrapper:
        """The wrapped monitor with its noise level replaced for this episode."""
        return eqx.tree_at(lambda m: m.noise_prob, self._env, noise_prob)

    def _augment(self, obs, monitor_state) -> AsymmetricSemanticLDBAObservation:
        if self.privileged_critic:
            critic_embedding = monitor_state.ldba.get_embedding(
                monitor_state.ldba_state
            )
        else:
            critic_embedding = obs.embedding
        return AsymmetricSemanticLDBAObservation.from_semantic(obs, critic_embedding)

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: AsymmetricWrapperState | None,
        params: Any,
        options: CurriculumResetOptions | None = None,
    ) -> tuple[AsymmetricWrapperState, AsymmetricSemanticLDBAObservation]:
        noise_key, reset_key = jax.random.split(key)
        level = jax.random.randint(noise_key, (), 0, self.noise_levels.shape[0])
        noise_prob = self.noise_levels[level]
        previous = None if state is None else state.state
        monitor_state, obs = self._monitor_at(noise_prob).reset(
            reset_key, previous, params, options
        )
        new_state = AsymmetricWrapperState(state=monitor_state, noise_prob=noise_prob)
        return new_state, self._augment(obs, monitor_state)

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: AsymmetricWrapperState,
        action: Any,
        params: Any,
    ) -> EnvTransition[AsymmetricWrapperState, Any]:
        transition = self._monitor_at(state.noise_prob).step(
            key, state.state, action, params
        )
        monitor_state = transition.state
        return transition._replace(
            state=AsymmetricWrapperState(
                state=monitor_state, noise_prob=state.noise_prob
            ),
            observation=self._augment(transition.observation, monitor_state),
            # Both observations describe the post-step automaton state; the outer
            # auto-reset wrapper is what later swaps in a fresh episode.
            terminal_observation=self._augment(
                transition.terminal_observation, monitor_state
            ),
            info=transition.info | {"noise_prob": state.noise_prob},
        )
