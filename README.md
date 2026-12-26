# Finding hidden conformations in cyclophilin A using SFCalculator

I deleted the alternate conformations of cyclophilin A (PDB 3K0N) and used SFCalculator to test whether the diffraction data can find them again. The full write-up is in `writeup/writeup.pdf`.

## What each file does

- `prepare_3k0n.py`: converts the measured intensities to amplitudes, writes the starting models and checks that SFCalculator gives sensible R factors.
- `refine_single.py`: refines the model again after the second states are deleted, so nothing is left over from them.
- `hidden_state.py`: the main experiment. It tries a second side chain position at each residue and measures how much the fit improves.
- `plot_hidden.py`: makes the main figure and prints the AUC and other numbers.
- `recover.py`: the side experiment. It adds noise to the atoms and tries to refine them back, with and without the data.
- `plot.py`: plots the results of `recover.py`.
- `hidden_state.json`: main results. `hidden_state_biased.json` has the first, circular version.
- `results_*.json`: results of the noise experiment.

## How to run

Needs an NVIDIA GPU and `pip install SFcalculator-torch==0.3.3 torch gemmi reciprocalspaceship matplotlib`.

```bash
mkdir -p data
curl -o data/3K0N.pdb https://files.rcsb.org/download/3K0N.pdb
curl -o data/3K0N-sf.cif https://files.rcsb.org/download/3K0N-sf.cif

python prepare_3k0n.py
python hidden_state.py                      # circular version, also writes the single conformer model
mv hidden_state.json hidden_state_biased.json
python refine_single.py
python hidden_state.py data/3K0N_refined_single.pdb hidden_state.json
python plot_hidden.py

python recover.py 0.3,0.6,1.0,1.5,2.0,3.0 3 data,geom,data+geom,anneal 3K0N
python plot.py 3K0N
```

The ubiquitin input files (`1UBQ_protein.pdb`, `1UBQ.mtz`) are already in `data/`.
