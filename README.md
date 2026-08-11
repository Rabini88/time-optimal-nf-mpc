# Time-Optimal Navigation-Function MPC

Code accompanying the paper

> **Time Optimal Omnidirectional Mobile Robot Navigation in Environments with Obstacles**
> L. A. Ravina (under review, *International Journal of Robotics Research*).

The paper derives time-optimal control primitives for an omnidirectional point-mass
robot in disc worlds and uses a **navigation function (NF)** in two roles: as a single
smooth collision constraint that encodes the entire obstacle field in one inequality
(`φ ≤ 1`), and as the terminal cost of a two-level time-optimal model predictive
controller (MPC). The closed-loop scheme is validated in high-fidelity Crazyflie
software-in-the-loop (SITL) simulation.

This repository contains the open-loop time-optimal ground-truth solver, the
closed-loop NF-MPC controllers, the baseline planners used for comparison, and the
scripts that reproduce the paper's figures and tables.

## Repository structure

```
src/
  controllers/   Navigation-function MPC and related controllers (CasADi / Fatrop / Ipopt)
  dynamics/      Robot and quadrotor dynamics and parameters
  navigation/    Navigation-function construction and plotting (φ)
  simulation/    Pure-Python, PyBullet, and MuJoCo simulation runners
  utils/         Plotting and trajectory helpers
experiments/
  ground_truth/  Python CasADi/IPOPT open-loop time-optimal solver + Section 5 primitive figures
  sitl/          Crazyflie software-in-the-loop suite (gym-pybullet-drones + pycffirmware),
                 baselines (decoupled/SST*, CLF-CBF-QP, A*), and paper figure/table scripts
```

Generated data and figures are not tracked; they are produced by running the code.

## Installation

Python 3.10+ is required. Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The open-loop solver and the controllers rely on `numpy`, `scipy`, `matplotlib`, and
[CasADi](https://web.casadi.org/) (with Ipopt / Fatrop).

### Software-in-the-loop (Linux)

The SITL suite depends on [`gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones)
and the official Crazyflie firmware Python bindings
[`pycffirmware`](https://github.com/utiasDSL/pycffirmware). These are external projects,
cloned and built by the setup script (Linux recommended):

```bash
bash setup_linux_env.sh
pip install -r requirements_linux.txt
```

## Reproducing the paper

- **Open-loop time-optimal ground truth (Sections 4-5):**
  ```bash
  python experiments/ground_truth/python_time_opt_ground_truth.py
  ```
- **Section 5 path-primitive figures:**
  ```bash
  python experiments/ground_truth/generate_section5_figures.py
  python experiments/ground_truth/section5_primitive_examples.py
  ```
- **Closed-loop MPC and SITL experiments (Sections 7-8):** run the suite, then the figure
  scripts, e.g.
  ```bash
  python experiments/sitl/run_experiments_suite.py
  python experiments/sitl/make_paper_figures.py
  python experiments/sitl/make_sec8_figures.py
  ```

Each script documents its parameters, seeds, and outputs in its header/docstring. Solver
and hardware specifications used for the reported timings are described in the paper.

## Citation

```bibtex
@article{ravina_time_optimal_nf_mpc,
  author  = {Ravina, L. A.},
  title   = {Time Optimal Omnidirectional Mobile Robot Navigation in Environments with Obstacles},
  journal = {International Journal of Robotics Research},
  note    = {Under review},
  year    = {2026}
}
```
(Update with the volume/DOI once published.)

## License

Released under the [MIT License](LICENSE).
