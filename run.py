"""Run one game with a saved Galaga '88 model."""

import argparse
import shutil
from pathlib import Path

import torch
from stable_baselines3 import PPO

from compare import MODELS, ROOT, play_game
from mame import MAME, ROMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS, help="saved model to run")
    args = parser.parse_args()

    _, preset, archive, _ = MODELS[args.model]
    model_path = ROOT / "models" / archive
    rom_path = Path(ROMS) / "galaga88.zip"
    for path in (model_path, rom_path):
        if not path.is_file():
            parser.exit(1, f"Missing file: {path}\nSee the README for setup.\n")
    if shutil.which(MAME) is None:
        parser.exit(1, f"MAME executable not found: {MAME}\nSee the README for setup.\n")

    torch.set_num_threads(1)
    model = PPO.load(model_path, device="cpu")
    print(f"Playing with {args.model}...", flush=True)
    try:
        score, steps, _ = play_game(model, preset)
    except KeyboardInterrupt:
        parser.exit(130, "\nGame stopped.\n")
    print(f"Final score: {score:,} | Steps survived: {steps:,}")


if __name__ == "__main__":
    main()
