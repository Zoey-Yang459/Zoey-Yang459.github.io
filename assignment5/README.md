# SYDE 572 Assignment 5
Open index.html locally or upload the entire assignment5 folder to the existing GitHub Pages repository. Keep plots/ and all relative links intact.

## Reproduce the experiments
Use the neevparikh/simple_rl fork (https://github.com/neevparikh/simple_rl), Python 3.10, NumPy 1.26.4, Matplotlib 3.10.9, pygame 2.6.1, SciPy 1.15.3, and simple_rl 0.811. The local clone's exact commit was not recorded. Install via `python -m pip install -e .` inside the clone. For Python 3.10 compatibility, replace `time.clock()` with `time.perf_counter()` in `simple_rl/run_experiments.py` in the clone. Run the commands in experiment_commands.txt from the clone. Copy vi_experiments.py to the clone root and run `python vi_experiments.py` to reproduce the batch VI tests. The helper consolidates the two terminal snippets used in the experiments. The original library is not redistributed here.

The 19 WebP screenshots are the original student-provided experiment captures; the two additional PNG plots visualize the recorded timing tables. Q-learning endpoints are approximate readings, not CSV results. Random seeds were not fixed for the GUI runs; exact rewards can vary. The VI batch experiments used random.seed(42). The PDF contains the report; the site also includes visible reproducibility code and commands.
