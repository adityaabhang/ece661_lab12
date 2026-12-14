# ECE 661 Homework 12

AdaBoost, a cascade and a decision tree for crosswalk patches (Task 1); manifold clustering, ISOMAP and
face subspaces (Task 2). The optional bonus is not included.

## Run

```bash
conda env create -f environment.yml
conda activate ece661
python hw12_AdityaAbhang.py hw12_data
```

`hw12_data` is the folder unpacked from the course's `hw12_data.zip` (default: `hw12_data`). The data and the
FacePix faces are not part of this repository.

The script prints every number in the report and writes the figures (`task1c_cascade.png`, `task2*.png`) to the
current folder. A full run takes about 4 minutes, mostly the AdaBoost rounds and the cascade.

## Versions

Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, Pillow 11.1.0, Matplotlib 3.10.0
