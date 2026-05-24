# MC-HNN

Official implementation for the ICML 2026 paper **MC-HNN: Learning Latent Structural Semantics and High-Rank Representations for Hypergraph Neural Networks**.

## Environment


```text
Python 3.10.13
PyTorch 1.13.1+cu117
PyTorch Geometric 2.3.1
torch-scatter 2.1.1
torch-sparse 0.6.17
NumPy 1.26.4
SciPy 1.12.0
pandas 2.2.1
scikit-learn 1.1.1
```

## Data

Place raw datasets under `raw_data/`:

```text
raw_data/
├── citation/
│   ├── cora/
│   ├── citeseer/
│   └── pubmed/
├── coauthorship/
│   └── cora/
├── senate-committees/
├── house-committees/
├── NTU2012/
└── ModelNet40/
```

Processed files will be generated automatically under `data/`.

## Run


```bash
bash run.sh
```
