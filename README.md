# Sarsa and Q-Learning with the Fourier Basis

A reinforcement learning benchmark for **MountainCar-v0**. The car has to build momentum by moving left before it can climb the right hill. Both agents learn from position and velocity using 25 coupled Fourier features and a separate linear value model for each action.

## Results

| Frozen policy | Evaluation episodes | Mean return ↑ | Goal reached |
| :-- | --: | --: | --: |
| Uniform random | 32 | −200.0 | 0/32 (0.0%) |
| Sarsa | 512 | **−144.0** | **476/512 (93.0%)** |
| Q-learning | 512 | −146.9 | 474/512 (92.6%) |

Each algorithm trained 16 agents from separate seeds for 240 episodes. Each frozen agent then ran greedily on the same 32 held-out starting seeds, using Gymnasium’s standard 200-step evaluation limit. The random policy used those same starts. Each step costs one reward point, so a higher return means a shorter run. Goal rate reports how often the car actually reached the flag.

![Training returns improve for both methods. Frozen-policy returns cluster above the random baseline.](results/learning_curves.png)

The shaded region shows one standard deviation across training seeds after smoothing each curve with a trailing 12-episode mean. Each point on the right is one trained policy’s mean across the held-out starts, and each diamond is the mean across trained policies. The 512 evaluations per method reuse 16 learned policies. Across those policies, the standard deviation of mean returns was 13.0 points for Sarsa and 11.4 for Q-learning. The two benchmark means were 2.9 points apart. [Run summary](results/summary.json) · [Episode data](results/episodes.csv)

## How it works

1. **Represent continuous states.** Read the observation bounds from Gymnasium and scale position and velocity to $z\in[0,1]^2$. For every coefficient pair $c_i\in\{0,\ldots,4\}^2$, compute $\phi_i(s)=\cos(\pi c_i^\top z)$. Pairs with two nonzero entries let the model capture interactions between position and velocity.
2. **Estimate action values.** Compute $Q(s,a)=w_a^\top\phi(s)$. Update only the weight vector for the action taken, using the one-step TD error. The constant feature uses the base step size $\alpha$, and the other features use $\alpha/\lVert c_i\rVert_2$.
3. **Compare the targets.** Sarsa bootstraps from the next action sampled by the $\epsilon$-greedy policy. Q-learning bootstraps from the largest next-state action value. Both train with $\epsilon=0.05$, $\alpha=0.01$, and $\gamma=0.99$.
4. **Handle episode endings.** Reaching the flag ends the task and sets the bootstrap value to zero. Hitting the training time limit ends data collection for that episode, while the update still bootstraps from the last observation.

The simulation uses Gymnasium. The Fourier features, action selection, and learning updates are implemented in NumPy. Training and evaluation use separate seed streams. Each training trial can run in its own process.

## Reproduce the benchmark

Use Python 3.11–3.13. The saved run used Python 3.13.

```bash
git clone https://github.com/ping58972/sarsa-and-q-learning-with-the-fourier-basis.git
cd sarsa-and-q-learning-with-the-fourier-basis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m fourier_rl.benchmark --workers 4
```

The command writes the CSV, JSON summary, and PNG to the results directory. A short smoke run exercises both algorithms and the reporting path.

```bash
python -m fourier_rl.benchmark \
  --episodes 3 --trials 2 --eval-episodes 2 --output smoke-results
```

- [Learning implementation](fourier_rl/core.py)
- [Benchmark runner](fourier_rl/benchmark.py)
- [Plotting code](fourier_rl/plotting.py)

## References

- George Konidaris, Sarah Osentoski, and Philip Thomas (2011). [Value Function Approximation in Reinforcement Learning Using the Fourier Basis](https://people.cs.umass.edu/~pthomas/papers/Konidaris2011a.pdf).
- Richard S. Sutton and Andrew G. Barto (2018). [Reinforcement Learning: An Introduction](https://incompleteideas.net/book/the-book-2nd.html), chapters 6 and 10.
- Farama Foundation. [Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) and [handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
