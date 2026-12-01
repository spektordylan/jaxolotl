"""PPO variant for asymmetric fine-tuning of a pretrained SemLTL actor-critic.

Only the optimizer differs from stock PPO:

  * the critic MLP has its own learning rate;
  * every parameter the deployable actor uses has a learning rate that is zero for
    the first ``warmup_updates`` PPO updates (critic warmup), then ``actor_lr``;
  * optionally, the grid encoder is frozen for the whole run.

The rollout, GAE and clipped losses are the unchanged Jaxolotl PPO code.
"""

import jax.numpy as jnp
import optax

from jaxolotl.alg.sem_ltl.model.asymmetric_model import AsymmetricSemLTLModel
from jaxolotl.rl.ppo import PPO


class AsymmetricFineTunePPO(PPO):
    actor_lr: float
    critic_lr: float
    warmup_updates: int
    freeze_env_net: bool

    def __init__(
        self,
        curriculum_manager,
        *,
        actor_lr: float,
        critic_lr: float,
        warmup_updates: int,
        freeze_env_net: bool,
        **ppo_kwargs,
    ):
        super().__init__(curriculum_manager, **ppo_kwargs)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.warmup_updates = int(warmup_updates)
        self.freeze_env_net = bool(freeze_env_net)

    def actor_lr_schedule(self, count: int) -> float:
        """``count`` counts optimizer steps (one per minibatch)."""
        steps_per_update = self.config.num_minibatches * self.config.update_epochs
        warmup_steps = self.warmup_updates * steps_per_update
        return jnp.where(count < warmup_steps, 0.0, self.actor_lr)

    def make_optimizer(
        self, model: AsymmetricSemLTLModel
    ) -> optax.GradientTransformation:
        eps = self.config.adam_eps
        return optax.chain(
            optax.clip_by_global_norm(self.config.max_grad_norm),
            optax.multi_transform(
                {
                    "critic": optax.adam(self.critic_lr, eps=eps),
                    "actor": optax.adam(self.actor_lr_schedule, eps=eps),
                    "frozen": optax.set_to_zero(),
                },
                lambda params: model.param_labels(params, self.freeze_env_net),
            ),
        )
