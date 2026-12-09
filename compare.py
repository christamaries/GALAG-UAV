"""Play one game per final PPO model and write comparison.txt."""

import re
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Training"))

from environment import CustomEnv


MODELS = {
    "balanced-1m": ("balanced", "balanced", "ppo_galaga_balanced_986080_steps.zip", "training-v4.log"),
    "offense-1m": ("offense", "offense", "ppo_galaga_offense_1001472_steps.zip", "training-offense-1m.log"),
    "defense-1m": ("defense", "defense", "ppo_galaga_defense_1001472_steps.zip", "training-defense-1m.log"),
    "greedy-1m": ("greedy", "greedy", "ppo_galaga_greedy_1001472_steps.zip", "training-greedy-1m.log"),
    "balanced-5m": ("balanced-5.34m", "balanced", "ppo_galaga_balanced_5336400_steps.zip", "training-balanced-3m-more.log"),
}


def final_training_reward(log_path):
    if log_path.is_file():
        matches = re.findall(r"\bep_rew_mean\s*\|\s*([^\s|]+)", log_path.read_text())
        if matches:
            return matches[-1]
    return "n/a"


def play_game(model, preset):
    env = CustomEnv(reward=preset)
    try:
        observation, _ = env.reset()
        steps = 0
        episode_reward = 0.0
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            steps += 1
            if terminated or truncated:
                return info["score"], steps, episode_reward
    finally:
        env.close()


def main():
    models_dir = ROOT / "models"
    for _, _, archive, _ in MODELS.values():
        if not (models_dir / archive).is_file():
            raise FileNotFoundError(models_dir / archive)

    torch.set_num_threads(1)
    results = []
    for label, preset, archive, log in MODELS.values():
        print(f"Playing {label} ({archive})", flush=True)
        model = PPO.load(models_dir / archive, device="cpu")
        score, steps, reward = play_game(model, preset)
        print(f"  Score {score:,}, survived {steps:,} steps, game reward {reward:.2f}", flush=True)
        results.append((label, score, steps, model.num_timesteps, reward, final_training_reward(ROOT / log)))

    header = (
        f"{'Model':<14} {'Score':>8} {'Steps survived':>15} {'Training steps':>15}"
        f" {'Game reward':>12} {'Final mean training reward':>26}"
    )
    lines = [
        "Galaga '88 model comparison",
        "One game per model, choosing its highest-probability action each step.",
        "A step advances four emulator frames. Training reward means come from the final log entries.",
        "Reward formulas differ by preset. Compare models by game score and steps survived.",
        "",
        header,
        "-" * len(header),
    ]
    for label, score, steps, training_steps, reward, training_reward in sorted(
        results, key=lambda result: result[1], reverse=True
    ):
        lines.append(
            f"{label:<14} {score:>8,} {steps:>15,} {training_steps:>15,}"
            f" {reward:>12.2f} {training_reward:>26}"
        )

    report = ROOT / "comparison.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {report}")


if __name__ == "__main__":
    main()
