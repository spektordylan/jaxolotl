"""Asymmetric actor-critic view of a pretrained SemLTL model.

The actor is the unchanged ``SemLTLModel`` actor. It reads only the deployable
observation fields: ``features``, ``embedding``, ``epsilon_embeddings`` and
``epsilon_mask``.

The critic reuses the pretrained critic MLP but reads ``critic_embedding``, the
embedding of the ground-truth automaton state, which only exists during training.
Critic gradients stop at the critic MLP: they never reach the shared grid encoder or
the embedding projection, so the privileged signal cannot reshape the actor's inputs.

The trainable parameters keep exactly the ``SemLTLModel`` layout (``base``), so a
fine-tuned checkpoint loads and evaluates like any pretrained SemLTL model.
"""

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from jaxolotl.alg.sem_ltl.model.model import SemLTLModel


class AsymmetricSemLTLModel(eqx.Module):
    base: SemLTLModel

    def get_action(self, obs: PyTree) -> distrax.Distribution:
        """Actor: identical to the deployable SemLTL policy."""
        return self.base.get_action(obs)

    def get_value(self, obs: PyTree) -> jax.Array:
        """Privileged critic: conditioned on the ground-truth state embedding."""
        x = jax.vmap(self.base.env_net)(obs.features)
        emb = jax.vmap(self.base.projection)(obs.critic_embedding)
        features = jax.lax.stop_gradient(jnp.concatenate([x, emb], axis=-1))
        return jax.vmap(self.base.critic)(features).squeeze(-1)

    def __call__(self, obs: PyTree) -> tuple[distrax.Distribution, jax.Array]:
        return self.get_action(obs), self.get_value(obs)

    def param_labels(self, params: PyTree, freeze_env_net: bool) -> PyTree:
        """Label each parameter leaf as "critic", "actor" or "frozen".

        "actor" covers every parameter the deployable policy uses: the actor MLP,
        the embedding projection, and the grid encoder (unless frozen).
        """
        labels = jax.tree.map(lambda _: "actor", params)

        def relabel(name: str):
            return lambda subtree: jax.tree.map(lambda _: name, subtree)

        labels = eqx.tree_at(
            lambda m: m.base.critic, labels, replace_fn=relabel("critic")
        )
        if freeze_env_net:
            labels = eqx.tree_at(
                lambda m: m.base.env_net, labels, replace_fn=relabel("frozen")
            )
        return labels
