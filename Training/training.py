from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import FloatSchedule

from environment import CustomEnv


REWARD = "balanced"
ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"
SOURCE_MODEL = CHECKPOINT_DIR / "ppo_galaga_balanced_2336080_steps.zip"

ADDITIONAL_STEPS = 3_000_000


def main():
    env = CustomEnv(reward=REWARD)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(CHECKPOINT_DIR),
        name_prefix="ppo_galaga_balanced",
    )

    model = PPO.load(SOURCE_MODEL, env=env, verbose=1, device="cpu")

    model.learning_rate = 3e-5
    model.lr_schedule = FloatSchedule(3e-5)
    model.clip_range = FloatSchedule(0.1)
    model.n_epochs = 3
    model.target_kl = 0.03

    print(f"Resuming {SOURCE_MODEL.name} at {model.num_timesteps:,} steps")
    try:
        model.learn(
            total_timesteps=ADDITIONAL_STEPS,
            reset_num_timesteps=False,
            callback=checkpoint_callback,
        )
        MODELS_DIR.mkdir(exist_ok=True)
        final_model = MODELS_DIR / f"ppo_galaga_balanced_{model.num_timesteps}_steps.zip"
        model.save(final_model)
        print(f"Saved {final_model.name}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
