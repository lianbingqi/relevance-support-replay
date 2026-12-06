import numpy as np
import torch

from src.agents.ddqn import DDQNAgent
from src.environments.rotated_actuator import (
    HiddenRotatedActuatorEnv,
)
from src.replay.uniform import UniformReplayBuffer


def test_end_to_end_rl_smoke():
    """Exercise environment interaction, replay, and DDQN updates."""

    contexts = {
        "A": {"rotation_deg": 0.0},
        "B": {"rotation_deg": 90.0},
        "D": {"rotation_deg": 180.0},
    }

    env = HiddenRotatedActuatorEnv(
        contexts=contexts,
        context_name="A",
        noise_std=0.0,
        max_episode_steps=8,
    )

    try:
        agent = DDQNAgent(
            observation_dim=4,
            action_dim=5,
            hidden_sizes=(32, 32),
            target_update_steps=2,
            seed=0,
            device="cpu",
        )

        replay = UniformReplayBuffer(
            capacity=128,
            seed=0,
        )

        # Collect transitions under changing dynamics.
        for phase, context in enumerate(("A", "B", "D")):
            env.set_context(context)
            obs, _ = env.reset(seed=100 + phase)

            for _ in range(16):
                assert obs.shape == (4,)
                assert np.isfinite(obs).all()

                action = agent.act(obs, epsilon=0.5)
                assert env.action_space.contains(action)

                next_obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert np.isfinite(next_obs).all()
                assert np.isfinite(reward)

                replay.add(
                    state=obs,
                    action=action,
                    reward=reward,
                    next_state=next_obs,
                    done=terminated,
                    context_id=info["true_context"],
                    context_vector=info["context_vector"],
                )

                obs = next_obs

                if terminated or truncated:
                    obs, _ = env.reset()

        assert len(replay) == 48

        # Verify replay sampling.
        batch = replay.sample(16)

        assert batch.states.shape == (16, 4)
        assert batch.next_states.shape == (16, 4)
        assert batch.actions.shape == (16,)
        assert batch.rewards.shape == (16,)
        assert batch.dones.shape == (16,)

        assert np.isfinite(batch.states).all()
        assert np.isfinite(batch.rewards).all()

        # Verify that optimization actually changes parameters.
        initial_parameters = [
            p.detach().clone()
            for p in agent.online.parameters()
        ]

        for _ in range(4):
            stats = agent.update(replay.sample(16))

            assert np.isfinite(stats.loss)
            assert np.isfinite(stats.q_mean)
            assert np.isfinite(stats.target_mean)
            assert np.isfinite(stats.td_abs_mean)
            assert stats.loss >= 0.0

        assert agent.update_count == 4

        assert any(
            not torch.equal(before, after.detach())
            for before, after in zip(
                initial_parameters,
                agent.online.parameters(),
            )
        )

        assert all(
            torch.isfinite(p).all().item()
            for p in agent.online.parameters()
        )

        # Verify scheduled target-network synchronization.
        for online, target in zip(
            agent.online.parameters(),
            agent.target.parameters(),
        ):
            assert torch.equal(online, target)

        # Run a short greedy evaluation episode.
        env.set_context("A")
        obs, _ = env.reset(seed=200)
        total_return = 0.0

        for _ in range(env.max_episode_steps):
            action = agent.act(obs, epsilon=0.0)
            assert env.action_space.contains(action)

            obs, reward, terminated, truncated, _ = (
                env.step(action)
            )

            total_return += reward

            if terminated or truncated:
                break

        assert np.isfinite(total_return)

    finally:
        env.close()
