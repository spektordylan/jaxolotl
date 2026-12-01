"""Tests for the asymmetric (privileged-critic) wrapper and model.

Gate 1 of the Phase 3 handoff: the actor must never read the privileged
critic embedding.
"""

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from omegaconf import OmegaConf

import jaxolotl  # noqa: F401  (registers the ${act:...} config resolver)
from experiments.belief_semltl.asymmetric_ppo import AsymmetricFineTunePPO
from jaxolotl.alg.curriculum.curriculum_manager import CurriculumManager
from jaxolotl.alg.curriculum.wrapper import CurriculumResetOptions
from jaxolotl.alg.sem_ltl.batching import preprocess_formulas
from jaxolotl.alg.sem_ltl.model.asymmetric_model import AsymmetricSemLTLModel
from jaxolotl.alg.sem_ltl.wrappers.asymmetric_noisy_ldba_wrapper import (
    AsymmetricNoisyLDBAWrapper,
)
from jaxolotl.alg.sem_ltl.wrappers.noisy_semantic_ldba_wrapper import (
    NoisySemanticLDBAWrapper,
)
from jaxolotl.environments.registration import make
from jaxolotl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from jaxolotl.paths import ROOT_DIR

FORMULA = "!a U (b & (!c U (d & (!e U f))))"


@pytest.fixture(scope="module")
def setup():
    env, params = make("LetterWorld")
    env = TimeLimitWrapper(env)
    task = jax.tree.map(lambda x: x[0], preprocess_formulas([FORMULA], env))
    cfg = OmegaConf.load(ROOT_DIR / "conf/experiment/letter_world/sem_ltl.yaml")
    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_spec=env.observation_spec(params),
        key=jax.random.key(0),
        _partial_=True,
    )
    model = model_fn(act_space=env.action_space(params))
    return env, params, task, AsymmetricSemLTLModel(base=model)


def _rollout(wrapper, params, task, num_steps, key):
    """Random-action rollout; returns per-step (obs, state, transition)."""
    reset_key, key = jax.random.split(key)
    state, obs = wrapper.reset(reset_key, None, params, CurriculumResetOptions(task))
    out = [(obs, state, None)]
    for _ in range(num_steps):
        key, a_key, s_key = jax.random.split(key, 3)
        action = (
            jax.random.randint(a_key, (), 0, 4),
            jnp.int32(task.epsilon_transitions.shape[1]),
        )
        tr = wrapper.step(s_key, state, action, params)
        out.append((tr.observation, tr.state, tr))
        state = tr.state
        if bool(tr.done):
            break
    return out


def _batch(obs):
    return jax.tree.map(lambda x: x[None], obs)


def test_actor_ignores_critic_embedding(setup):
    """Actor logits are bit-identical when critic_embedding is zeroed or randomized;
    the critic value changes."""
    env, params, task, model = setup
    wrapper = AsymmetricNoisyLDBAWrapper(
        NoisySemanticLDBAWrapper(env, overwrite_finite=True), [0.3]
    )
    steps = _rollout(wrapper, params, task, 20, jax.random.key(1))
    obs = jax.tree.map(lambda *xs: jnp.stack(xs), *[o for o, _, _ in steps])
    zeroed = eqx.tree_at(
        lambda o: o.critic_embedding, obs, jnp.zeros_like(obs.critic_embedding)
    )
    randomized = eqx.tree_at(
        lambda o: o.critic_embedding,
        obs,
        jax.random.normal(jax.random.key(2), obs.critic_embedding.shape),
    )
    dists = [model.get_action(o) for o in (obs, zeroed, randomized)]
    logits = [
        jnp.concatenate([d.action_dist.logits, d.epsilon_dist.logits], -1)
        for d in dists
    ]
    np.testing.assert_array_equal(logits[0], logits[1])
    np.testing.assert_array_equal(logits[0], logits[2])
    assert not np.allclose(model.get_value(obs), model.get_value(randomized))


def test_critic_gradients_stop_at_critic(setup):
    """The value loss produces zero gradient for every actor-side parameter."""
    env, params, task, model = setup
    wrapper = AsymmetricNoisyLDBAWrapper(
        NoisySemanticLDBAWrapper(env, overwrite_finite=True), [0.3]
    )
    obs = _batch(_rollout(wrapper, params, task, 1, jax.random.key(3))[0][0])
    grads = eqx.filter_grad(lambda m: jnp.sum(m.get_value(obs) ** 2))(model)
    labels = model.param_labels(eqx.filter(model, eqx.is_array), freeze_env_net=False)
    for grad, label in zip(
        jax.tree.leaves(grads), jax.tree.leaves(labels), strict=True
    ):
        if label != "critic":
            assert not np.any(np.asarray(grad)), f"nonzero grad in {label} parameter"


def test_critic_embedding_is_true_state_and_actor_fields_pass_through(setup):
    """critic_embedding = e(true state); actor fields and rewards match the
    plain noisy monitor run with the same keys and noise level."""
    env, params, task, _ = setup
    plain = NoisySemanticLDBAWrapper(env, noise_prob=0.3, overwrite_finite=True)
    asym = AsymmetricNoisyLDBAWrapper(
        NoisySemanticLDBAWrapper(env, overwrite_finite=True), [0.3]
    )
    key = jax.random.key(4)
    reset_key, step_key = jax.random.split(key)
    # The asymmetric wrapper splits its reset key once; mirror that for `plain`.
    _, inner_reset_key = jax.random.split(reset_key)
    p_state, p_obs = plain.reset(
        inner_reset_key, None, params, CurriculumResetOptions(task)
    )
    a_state, a_obs = asym.reset(reset_key, None, params, CurriculumResetOptions(task))
    disagreements = 0
    for i in range(40):
        np.testing.assert_array_equal(p_obs.embedding, a_obs.embedding)
        np.testing.assert_array_equal(p_obs.features.grid, a_obs.features.grid)
        np.testing.assert_array_equal(
            a_obs.critic_embedding, task.get_embedding(a_state.ldba_state)
        )
        disagreements += int(a_state.ldba_state != a_state.perceived_ldba_state)
        k = jax.random.fold_in(step_key, i)
        action = (
            jax.random.randint(k, (), 0, 4),
            jnp.int32(task.epsilon_transitions.shape[1]),
        )
        p_tr = plain.step(k, p_state, action, params)
        a_tr = asym.step(k, a_state, action, params)
        assert float(p_tr.reward) == float(a_tr.reward)
        assert bool(p_tr.terminated) == bool(a_tr.terminated)
        if bool(a_tr.done):
            break
        p_state, p_obs, a_state, a_obs = (
            p_tr.state,
            p_tr.observation,
            a_tr.state,
            a_tr.observation,
        )
    assert disagreements > 0, "test is vacuous: perceived state never diverged"


def test_noise_level_sampled_per_episode(setup):
    env, params, task, _ = setup
    levels = [0.0, 0.1, 0.3]
    asym = AsymmetricNoisyLDBAWrapper(
        NoisySemanticLDBAWrapper(env, overwrite_finite=True), levels
    )
    keys = jax.random.split(jax.random.key(5), 300)
    states, _ = jax.vmap(
        lambda k: asym.reset(k, None, params, CurriculumResetOptions(task))
    )(keys)
    values, counts = np.unique(np.asarray(states.noise_prob), return_counts=True)
    np.testing.assert_allclose(values, levels)
    assert counts.min() > 60


def test_symmetric_ablation_copies_actor_embedding(setup):
    env, params, task, _ = setup
    asym = AsymmetricNoisyLDBAWrapper(
        NoisySemanticLDBAWrapper(env, overwrite_finite=True),
        [0.3],
        privileged_critic=False,
    )
    for _obs, _, _ in _rollout(asym, params, task, 30, jax.random.key(6)):
        np.testing.assert_array_equal(_obs.critic_embedding, _obs.embedding)


def test_warmup_freezes_actor_side_parameters(setup):
    """During warmup only critic parameters change."""
    _, _, _, model = setup
    algo = AsymmetricFineTunePPO(
        CurriculumManager(thresholds=jnp.array([jnp.inf]), num_envs=1, window=8),
        actor_lr=1e-2,
        critic_lr=1e-2,
        warmup_updates=1,
        freeze_env_net=True,
        total_timesteps=1,
        num_envs=1,
        num_steps=1,
        num_minibatches=1,
        update_epochs=2,
        gamma=0.9,
        gae_lambda=0.9,
        clip_eps=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        lr=0.0,
        max_grad_norm=1e9,
        adam_eps=1e-8,
    )
    optim = algo.make_optimizer(model)
    params = eqx.filter(model, eqx.is_array)
    state = optim.init(params)
    grads = jax.tree.map(jnp.ones_like, params)
    labels = model.param_labels(params, freeze_env_net=True)
    for step in range(3):  # warmup is 1 update * 1 minibatch * 2 epochs = 2 steps
        updates, state = optim.update(grads, state, params)
        for upd, label in zip(
            jax.tree.leaves(updates), jax.tree.leaves(labels), strict=True
        ):
            moved = bool(np.any(np.asarray(upd)))
            expected = label == "critic" or (label == "actor" and step >= 2)
            assert moved == expected, (step, label)
        params = optax.apply_updates(params, updates)
