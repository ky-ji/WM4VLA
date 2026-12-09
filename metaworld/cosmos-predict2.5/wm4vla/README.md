# wm4vla — World Model for VLA

Action-conditioned skip-dynamics visual world model module built on NVIDIA Cosmos-Predict2.5.

## Structure

```text
wm4vla/
├── datasets/                  # Meta-World MT50 & LIBERO LeRobot datasets
├── configs/                   # Hydra experiment, conditioning, and dataloader registrations
├── tokenizers/                # Wan2.1 LightVAE tokenizer interface
├── callbacks/                 # EMA checkpoint export callback
├── distributed/               # Exact global-batch distributed dataloader helpers
├── scripts/                   # T5 precomputation, training, DMD2 distillation, evaluation, and 31.3 ms benchmark
└── doc/                       # Additional technical notes
```

For end-to-end training, distillation, acceleration benchmarking, and Meta-World MT50 evaluation commands, see [../../README.md](../../README.md).
