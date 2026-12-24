# Compatibility matrix

Generated 2026-12-23 by `scripts/gen_matrix.py` with torch 2.15.0+cpu, onnx 1.24.0, onnxruntime 1.32.0, torch_geometric 2.8.1, transformers 5.27.1.
Downshift checked each model with `downshift.check(..., samples=8)`.

**CLEAN**: The model exports, matches PyTorch on every sample, and works on shapes that the exporter did not see. Served by ONNX Runtime. **DEGRADED**: The model exports without error, but the numbers differ from PyTorch by more than the tolerance on at least one sample. Served by eager PyTorch, unless you set `--force-onnx`. **FAILED**: The model does not export, or it exports but ONNX Runtime cannot load or run the graph. Served by eager PyTorch in both cases. **UNVERIFIED**: A `.onnx` file with no reference model. Downshift never checked the numbers. Served by ONNX Runtime and labelled as unverified.

| Model | Hazard | Family | Export | Capture | Numerics | Shape-general | Backend |
|---|---|---|---|---|---|---|---|
| `bf16_weights` | bfloat16 weights: ONNX Runtime CPU has no bf16 Gemm kernel | generic | FAILED | strict=False | — | — | torch |
| `broken_factory` | Not an export hazard fixture: raises as soon as it is instantiated | — | skipped (RuntimeError) | — | — | — | — |
| `clean_mlp` | Control fixture: no export hazards | generic | CLEAN | strict=False | 7.5e-08 | ✓ | onnxruntime |
| `cross_row` | A model whose row output depends on the other rows of the batch: the mean over axis 0 | generic | CLEAN | strict=False | 1.2e-07 | ✓ | onnxruntime |
| `custom_autograd` | custom autograd.Function with no symbolic override | generic | CLEAN | strict=False | 2.4e-07 | ✓ | onnxruntime |
| `data_dependent_branch` | data-dependent control flow | generic | FAILED | — | — | — | torch |
| `dict_input` | dataclass container input | generic | CLEAN | strict=False | 2.4e-07 | ✓ | onnxruntime |
| `dropout_model` | stochastic layer | generic | CLEAN | strict=False | 3.6e-07 | ✓ | onnxruntime |
| `dynamic_batch_cnn` | batch-dim generalization | generic | CLEAN | strict=False | 3.0e-08 | ✓ | onnxruntime |
| `gnn_gat` | GNN fixture: 3-layer GAT node classifier | pyg | CLEAN | strict=False | 2.4e-07 | ✓ | onnxruntime |
| `gnn_gcn` | GNN fixture: 2-layer GCN node classifier | pyg | CLEAN | strict=False | 2.4e-07 | ✓ | onnxruntime |
| `gnn_sage` | GNN fixture: 2-layer GraphSAGE node classifier | pyg | CLEAN | strict=False | 1.2e-07 | ✓ | onnxruntime |
| `scatter_include_self_false` | scatter_reduce(include_self=False) has no faithful ONNX translation | generic | DEGRADED | strict=False | 1.7e+00 | — | torch |
| `tied_weights` | tied embedding/output weight (GPT-2/OPT-style) | generic | CLEAN | strict=False | 1.9e-06 | ✓ | onnxruntime |
| `tiny_bert` | HF fixture: a BERT encoder with two layers and random initialization | hf | CLEAN | strict=False | 4.8e-07 | ✓ | onnxruntime |

## How to read this

CLEAN means that the ONNX graph agrees with PyTorch. It does not mean that the graph is fast. DEGRADED means that the graph runs, but the numbers are wrong on at least one of the K samples. The Numerics column shows the largest absolute error. Downshift still serves FAILED models, through eager PyTorch behind the same endpoint. UNVERIFIED does not appear here, because every model in the corpus has a PyTorch reference.

<!-- real-models:start -->
## Tested real models

Generated 2026-12-23 by `scripts/check_real_models.py` with torch 2.15.0+cpu, onnx 1.24.0, onnxruntime 1.32.0, transformers 5.27.1, torch_geometric 2.8.1, torchvision 0.29.2+cpu.
Downshift ran `downshift check --json` on each model, on the CPU.
The Rows column is the number of verification samples. The script is in the repository: to run it again, use `python scripts/check_real_models.py`.

| Model | Family | Verdict | Rows | Max abs err | Min cosine | Backend | Seconds |
|---|---|---|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | hf | CLEAN | 8 | 2.4e-07 | 1.000000 | onnxruntime | 13.1 |
| `BAAI/bge-small-en-v1.5` | hf | CLEAN | 8 | 2.4e-07 | 1.000000 | onnxruntime | 15.7 |
| `intfloat/e5-small-v2` | hf | CLEAN | 8 | 2.6e-07 | 1.000000 | onnxruntime | 15.9 |
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | hf | CLEAN | 8 | 1.3e-05 | — | onnxruntime | 14.9 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | hf | CLEAN | 8 | 6.7e-06 | — | onnxruntime | 12.0 |
| `meta-llama/Prompt-Guard-86M` | hf | CLEAN | 8 | 6.0e-05 | — | onnxruntime | 39.0 |
| `torchvision/resnet18` | generic | CLEAN | 8 | 5.2e-06 | — | onnxruntime | 8.3 |
| `pyg/GCN (tests/models/gnn_gcn)` | pyg | CLEAN | 8 | 2.4e-07 | — | onnxruntime | 8.4 |

This run did not download these models. Their rows are from an earlier run: `meta-llama/Prompt-Guard-86M`.
<!-- real-models:end -->
