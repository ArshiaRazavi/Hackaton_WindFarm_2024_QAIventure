# Wind Farm Siting on a Neutral-Atom Quantum Computer

Our team's solution to the **wind farm siting** challenge at the QAI Ventures quantum hackathon (October 2024). The use case came from [Kipu Quantum](https://www.kipu-quantum.com), and solutions targeted [Pasqal](https://www.pasqal.com)'s cold-atom quantum platform.

**The problem:** place a fixed number of wind turbines on a grid to maximize total power output. Turbines downwind of each other lose energy to the **wake effect**, so good layouts spread turbines out according to the prevailing wind. The challenge brief is in [`QAI-Hackathon_UseCaseWindFarms.pdf`](QAI-Hackathon_UseCaseWindFarms.pdf).

<p align="center">
  <img src="Best_Configuration.png" alt="Best layout found for four turbines on a 3×4 grid: turbines at the corners and the left edge, away from each other's wakes" width="420">
</p>

## Approach

1. **Wake model to QUBO.** Each candidate site casts a cone-shaped wake downwind, scaled by the wind strength (`genQ` in [`main.py`](main.py)). The pairwise wake losses between sites form the matrix *Q* of a QUBO, so picking a layout means choosing a bitstring (turbine / no turbine at each site) that keeps the total wake interference small.
2. **Embed the QUBO in atoms.** In a neutral-atom processor, two atoms excited to Rydberg states interact with strength C₆/r⁶. We place the atoms of the register so that these interactions reproduce *Q*, by minimizing the mismatch between the two over atom coordinates (`evaluate_mapping`).
3. **Quantum adiabatic algorithm.** A [Pulser](https://github.com/pasqal-io/Pulser) pulse sequence ramps the Rabi frequency up, sweeps the detuning, and ramps back down, steering the atoms toward low-energy configurations of the QUBO. Sampling the final state gives candidate layouts; the most frequent bitstrings are the proposed sites.
4. **Set the number of turbines with the detuning.** The final detuning acts like a chemical potential: raising it excites more atoms, so it places more turbines. `run()` sweeps it step by step on the QuTiP emulator. At each step it records the average number of turbines and the power of the most likely layout, then keeps the layout whose turbine count is closest to the target.

<p align="center">
  <img src="Power_Vs_N.png" alt="Best power found against the average number of turbines placed, rising from 0 at about 2 turbines to 30 at about 5" width="420">
</p>

Sequences run on the QuTiP emulator locally, and `Launcher.ipynb` can send them to Pasqal Cloud.

## Repository guide

| Path | What it is |
| --- | --- |
| [`main.py`](main.py) | Wake model, QUBO construction, atom embedding, pulse sequence and plotting. `run("input.json")` is the entry point. |
| [`Launcher.ipynb`](Launcher.ipynb) | Runs the pipeline, locally or on Pasqal Cloud |
| [`input.json`](input.json), [`Datasets/`](Datasets) | Problem instances: grid size, wind strength, number of turbines, *Q* matrix |
| [`Examples/`](Examples) | Pulser tutorials used during the hackathon (QAOA/QAA on a QUBO, controlled-Z, sequences) |
| `*.ipynb` at the root | Working notebooks from the event |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install pulser pulser-simulation pulser-pasqal numpy scipy pandas matplotlib networkx
```

Then open `Launcher.ipynb`, or call `run("input.json")` from `main.py`. To run on Pasqal Cloud, set `PASQAL_USERNAME`, `PASQAL_PROJECTID` and `PASQAL_PASSWORD` in your environment. Never commit credentials.

## References

- H. Cetinay, F. A. Kuipers, A. N. Guven, [*Optimal siting and sizing of wind farms*](https://doi.org/10.1016/j.renene.2016.08.008), Renewable Energy (2017)
- A. Ajagekar, F. You, [*Quantum computing for energy systems optimization: Challenges and opportunities*](https://arxiv.org/abs/2003.00254) (2020)
