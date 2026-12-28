# Sarsa and Q-Learning with the Fourier Basis

A **Python reinforcement learning benchmark** for Gymnasium's **MountainCar-v0**. The car has to build momentum by moving left before it can climb the right hill. Both agents learn from continuous position and velocity using an order-4 Fourier basis with 25 features and a separate linear action-value model for each of the three actions.

## Results

| Frozen policy | Evaluation episodes | Mean return ↑ | Goal reached |
| :-- | --: | --: | --: |
| Uniform random | 32 | −200.0 | 0/32 (0.0%) |
| Sarsa | 512 | **−144.0** | **476/512 (93.0%)** |
| Q-learning | 512 | −146.9 | 474/512 (92.6%) |

Each algorithm trained 16 agents from separate seeds for 240 episodes. Each frozen agent then ran greedily on the same 32 held-out starting seeds, using Gymnasium’s standard 200-step evaluation limit. The random policy used those same starts. Each step costs one reward point, so a higher return means a shorter run. Goal rate reports how often the car actually reached the flag.

![Training returns improve for both methods. Frozen-policy returns cluster above the random baseline.](results/learning_curves.png)

The shaded region shows one standard deviation across training seeds after smoothing each curve with a trailing 12-episode mean. Each point on the right is one trained policy’s mean across the held-out starts, and each diamond is the mean across trained policies. The 512 evaluations per method reuse 16 learned policies. Across those policies, the standard deviation of mean returns was 13.0 points for Sarsa and 11.4 for Q-learning. The two benchmark means were 2.9 points apart. [Run summary](results/summary.json) · [Episode data](results/episodes.csv)

## Skills demonstrated

| Area | Skills and techniques | Implementation evidence |
| :-- | :-- | :-- |
| Reinforcement learning | Model-free, value-based control with Sarsa (on-policy) and Q-learning (off-policy), one-step temporal-difference (TD) learning, discounted targets, semi-gradient updates, and bootstrapping | [Training loop and TD targets](fourier_rl/core.py#L48) |
| Feature engineering and function approximation | Min–max normalization of continuous observations, a full multivariate Fourier basis, coupled cosine features, and linear action-value approximation with one weight vector per action | [Feature encoder and linear model](fourier_rl/core.py#L8) |
| Numerical computing and optimization | Array-based feature computation, matrix–vector products for action scores, vectorized weight updates, and per-feature learning rates scaled by the coefficient vector's Euclidean norm | [Feature scaling and weight update](fourier_rl/core.py#L11) |
| Exploration and policy evaluation | Epsilon-greedy exploration, uniform random tie-breaking among maximizing actions, frozen greedy evaluation, and a uniform random baseline | [Action selection](fourier_rl/core.py#L34) · [Evaluation loop](fourier_rl/core.py#L79) |
| Environment integration | Gymnasium's `reset` and `step` APIs, a continuous observation space with discrete actions, and handling true termination and time-limit truncation in TD targets | [Environment setup](fourier_rl/benchmark.py#L21) · [Episode-ending logic](fourier_rl/core.py#L55) |
| Experimental design and statistics | Matched training seeds across algorithms, separate held-out evaluation starts, repeated trials, goal-completion rate, mean episodic return, and standard deviation across trained policy means | [Seeding and trial execution](fourier_rl/benchmark.py#L122) · [Metric calculation](fourier_rl/benchmark.py#L57) |
| Software engineering | Modular Python, reusable classes, type annotations, a configurable command-line interface, parameter validation, resource cleanup, and optional process-based parallelism | [Python classes](fourier_rl/core.py#L8) · [Benchmark CLI](fourier_rl/benchmark.py#L95) |
| Data visualization and reporting | Trailing averages computed with cumulative sums, mean curves with standard-deviation bands, a per-policy scatter plot, and machine-readable experiment outputs | [Matplotlib code](fourier_rl/plotting.py) · [Artifact export](fourier_rl/benchmark.py#L134) |

## Technology stack

| Technology | Role in the project |
| :-- | :-- |
| **Python 3** | Implements the agents and the benchmark as a module runnable with `python -m`. The saved run used Python 3.13.7. |
| **Gymnasium 1.2.3** | Supplies the `MountainCar-v0` simulation, observation bounds, discrete action space, and episode-ending signals. |
| **NumPy 2.2.6** | Computes Fourier features, linear algebra, and array-based summaries. `Generator` and `SeedSequence` provide reproducible random streams. |
| **Matplotlib 3.10.8** | Generates the training and evaluation figure. The `Agg` backend exports a PNG from the command line. |
| **Python standard library** | `argparse` parses and validates run parameters, `itertools.product` builds the coefficient grid, and `concurrent.futures.ProcessPoolExecutor` runs independent trials in parallel. `pathlib`, `csv`, `json`, and `platform` handle artifact paths, data export, and runtime metadata. |
| **venv and pip** | Isolate the Python environment and install the exact dependency versions in [requirements.txt](requirements.txt). |
| **Git, GitHub, and Markdown** | Version and publish the implementation, experiment data, figures, and reproduction instructions. |

## How it works

1. **Encode the observation.** Read the observation bounds from Gymnasium and scale position and velocity to $z\in[0,1]^2$. For every coefficient pair $c_i\in\{0,\ldots,4\}^2$, compute $\phi_i(s)=\cos(\pi c_i^\top z)$. The 25 features include one constant, eight single-coordinate terms, and 16 coupled terms that capture interactions between position and velocity.
2. **Score each action.** Compute $Q_w(s,a)=w_a^\top\phi(s)$ using one row of the $3\times25$ weight matrix for each action. During training, the $\epsilon$-greedy policy samples uniformly from all three actions with probability $\epsilon$ and otherwise picks a maximizing action.
3. **Construct the learning target.** Sarsa uses $y=r+\gamma Q_w(s',a')$, where $a'$ is sampled before the update and carried into the next step. Q-learning uses $y=r+\gamma\max_b Q_w(s',b)$, then samples its next behavior action using the updated weights. At true termination, both use $y=r$. A time-limit truncation ends data collection and retains the next-state bootstrap in the update.
4. **Update the selected action's weights.** Compute the TD error $\delta=y-Q_w(s,a)$ and apply $w_{a,i}\leftarrow w_{a,i}+\alpha_i\delta\phi_i(s)$. The constant feature uses the base step size $\alpha$, and all other features use $\alpha_i=\alpha/\lVert c_i\rVert_2$. The saved comparison uses $\epsilon=0.05$, $\alpha=0.01$, and $\gamma=0.99$ for both methods.

### Benchmark protocol

- **Training budget.** Initialize a fresh zero-weight agent per trial and train for 240 episodes with a 400-step limit. Both algorithms use the same training seed list and hyperparameters.
- **Held-out evaluation.** Evaluate each trained agent with fixed weights and $\epsilon=0$ under the 200-step limit. Each trained policy sees the same 32 evaluation starts, which also serve as the starts for the random baseline.
- **Measurement.** Episodic return is the sum of observed rewards. Goal completion is recorded separately. The training plot shows mean returns and variation across training seeds, and the evaluation plot shows the spread of individual trained policy means.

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

The benchmark exports the files below. A short smoke run exercises both algorithms and the reporting path.

```bash
python -m fourier_rl.benchmark \
  --episodes 3 --trials 2 --eval-episodes 2 --output smoke-results
```

| Output | Contents |
| :-- | :-- |
| [`results/episodes.csv`](results/episodes.csv) | One row per episode with phase, policy, applicable seeds, return, and the goal-completion flag. |
| [`results/summary.json`](results/summary.json) | Hyperparameters, seed lists, library versions, evaluation counts, returns, and goal rates. |
| [`results/learning_curves.png`](results/learning_curves.png) | Training curves with standard-deviation bands and held-out performance by trained policy. |

## References

- George Konidaris, Sarah Osentoski, and Philip Thomas (2011). [Value Function Approximation in Reinforcement Learning Using the Fourier Basis](https://people.cs.umass.edu/~pthomas/papers/Konidaris2011a.pdf).
- Richard S. Sutton and Andrew G. Barto (2018). [Reinforcement Learning: An Introduction](https://incompleteideas.net/book/the-book-2nd.html), chapters 6 and 10.
- Farama Foundation. [Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) and [handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
