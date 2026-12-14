# Precision Airdrop Guidance & Control (PADS GNC) - SAC Evaluation & Dispersion Benchmarks

This repository showcases my contributions to a graduate Reinforcement Learning research project for **Purdue University ECE 59500**, investigating autonomous guidance and control for a **6-DOF parafoil Precision Airdrop System (PADS)** under adverse wind conditions.

Specifically, this showcase contains my **Soft Actor-Critic (SAC)** reward-shaping benchmarks, **JAX/Stable-Baselines3** pipeline and evaluation scripts, and **Monte Carlo landing dispersion datasets** used to quantify landing accuracy and failure modes of unconstrained learned control policies.

---

## Project Context & Objective

Autonomous parafoil guidance requires steering an underactuated, wind-sensitive vehicle from a 500 m release altitude to a designated ground target while respecting aerodynamic and turn-rate limits.

To evaluate how reward structure and training scale impact closed-loop guidance robustness, this study benchmarks continuous-control **Soft Actor-Critic (SAC)** agents across multiple reward formulations and simulation backends:

- **Sparse (`sparse`):** Terminal landing-accuracy objective without intermediate shaping.
- **Dense (`dense`):** Continuous distance/alignment shaping throughout descent, evaluated at both 10M and 250M environment steps.
- **Cylindrical Dense (`dense_cyl`):** Kinematic drift-cone / cylindrical guidance shaping designed to keep the parafoil within a reachable landing envelope during descent.

Each trained policy is evaluated over standardized **Monte Carlo dispersion runs** (`mc_6dof_500m_w7_seq_s67`) against wind-field disturbances to measure radial miss distance, landing distribution spread, and tail-risk outliers.

---

## Repository Structure

    pads-gnc-rl-evaluation/
    |-- README.md
    |-- scripts/
    |   |-- plot_mc_eval.py           # Landing dispersion & radial error histogram generator
    |   |-- setup_jax_env.sh          # Reproducible JAX GPU environment setup
    |   `-- run_jax_pipeline.sh       # End-to-end JAX SAC training & evaluation runner
    `-- results/
        |-- mc_seed67/
        |   |-- summary.csv           # Aggregated Monte Carlo benchmark metrics
        |   |-- config.json           # Evaluation run configuration
        |   `-- *.csv                 # Per-drop (x, y) landing dispersion data (SB3 & JAX SAC variants)
        `-- sac_training/
            |-- sac6d_jax_sparse/     # Sparse reward training config & progress curves
            |-- sac6d_jax_dense/      # Dense reward (10M) training config & progress curves
            |-- sac6d_jax_dense_250m/ # Dense reward (250M) training config & progress curves
            `-- sac6d_jax_dense_cyl/  # Cylindrical dense reward config & progress curves

---

## Generating Dispersion Plots

To reproduce landing dispersion scatter plots and radial error distributions directly from any Monte Carlo evaluation CSV in `results/mc_seed67/`:

    python3 scripts/plot_mc_eval.py --csv results/mc_seed67/mc_6dof_500m_w7_seq_s67_r_jax_sac_dense.csv

Aggregated benchmark metrics across the 10M and 250M runs are logged in `results/mc_seed67/summary.csv`, and step-by-step training telemetry is stored in `results/sac_training/*/progress.csv`.

---

## Key Takeaways

- **Reward Shaping vs. Asymptotic Performance:** Dense and cylindrical drift-cone shaping accelerate early convergence compared to sparse terminal rewards, while large-scale JAX vectorization (up to 250M steps) enables rapid sensitivity sweeps across wind profiles.
- **Limits of Unconstrained Learned Policies:** Even well-converged SAC policies exhibit tail-risk landing dispersion under severe wind shear, motivating the integration of deterministic **Runtime Assurance (Simplex)** safety wrappers and physics-constrained guidance models in future work.

---

## Attribution & Academic Integrity

The underlying 6-DOF parafoil physics simulator and shared team codebase were developed collaboratively with **Radman Tor Zarbock** and **Nahiyan Masud Khandker** for Purdue University's ECE 59500 Reinforcement Learning course. To respect teammate code ownership and course repository privacy, the core simulator and teammates' PPO implementations are intentionally omitted from this public showcase; this repository contains only my evaluation scripts, JAX pipeline automation, and SAC Monte Carlo benchmark artifacts.
