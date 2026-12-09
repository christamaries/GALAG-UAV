This is an AI reinforcement learning (RL) model for Galaga ’88 meant to represent unmanned aerial vehicle (UAV) systems.

The final report is in `report/`. The final slide presentation is in `slides/`.

## Run a saved model

1. **Get the software.** Install Python 3.11 and the MAME arcade emulator. On macOS, run `brew install mame` if you use Homebrew. On Windows, download and extract MAME. [Python downloads](https://www.python.org/downloads/) · [Homebrew](https://formulae.brew.sh/formula/mame) · [MAME for Windows](https://www.mamedev.org/release.html)
2. **Install the Python packages.** Open a terminal in the `GALAG-UAV` folder and run the commands for your system.

   **macOS**

   ```sh
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   **Windows Command Prompt**

   ```bat
   py -3.11 -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install -r requirements.txt
   ```

3. **Set up MAME.** On macOS, the program finds the Homebrew install automatically. On Windows, extract the MAME files so `mame.exe` is inside `MAME/`. For a custom location, set `MAME_EXECUTABLE` to the full path of the executable.
4. **Check the game and model files.** The repository includes `MAME/roms/galaga88.zip` and the saved model files in `models/`. Keep the ZIP files as they are.
5. **Pick a model and run it.** For example, run `python run.py balanced-5m`. You can also choose `balanced-1m`, `offense-1m`, `defense-1m`, or `greedy-1m`. MAME opens and the model plays one game automatically. The final score appears in the terminal. Press `Ctrl+C` to stop early.
