import time
import random
from examples.value_iteration_update_viz_example import generate_MDP
from simple_rl.planning.ValueIterationClass import ValueIteration

# Run from the cloned simple_rl repository.
for delta in [1, 0.1, 0.01, 0.001, 0.0001]:
    random.seed(42)
    mdp = generate_MDP(4, 4, (1,1), [(4,4)], [(4,3)],
                       0.95, [(1,2)], 0.05)
    start = time.time()
    vi = ValueIteration(mdp, max_iterations=500, delta=delta)
    iterations, _, _, _ = vi.run_vi_histories()
    print(f"Delta={delta}, Iterations={iterations}, Time={time.time()-start:.4f} s")

for size in [5, 10, 15, 20, 25]:
    random.seed(42)
    mdp = generate_MDP(size, size, (1,1), [(3,3)], [(3,2)],
                       0.95, [(2,2)], 0.05)
    start = time.time()
    vi = ValueIteration(mdp, max_iterations=500, delta=0.0001)
    iterations, _, _, _ = vi.run_vi_histories()
    elapsed = time.time() - start
    print(f"Grid={size}x{size}, States={vi.get_num_states()}, "
          f"Iterations={iterations}, Time={elapsed:.4f} s")
