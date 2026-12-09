# MetaWorld real-image continuation control

This run initializes from our own ordinary MetaWorld Pi0.5 SFT checkpoint:

    ./checkpoints/pi05_metaworld_sft/full_weights.pt

The saved tensorboard/config.yaml for that run records pi05_base_pytorch as its
initial model, ordinary pi05_metaworld SFT, and a 30,000-step target. This control
does not load the public RLinf-Pi05-MetaWorld-SFT weights.

The launcher reuses the WM4VLA+ SFT configuration and disables forecast-image
replacement. Official RGB observations, states, and action targets stay aligned
at the same time. No delayed VLASH dataset or generated-image manifest is used.

Defaults: 30,000 additional optimizer updates, seed 0, global batch 32,
micro-batch 8, and physical GPU ranks 6-7. Two workers automatically accumulate
32 / (8 * 2) = 2 micro-batches per update. Model weights are continued from our
30k checkpoint with a fresh optimizer and a new 30k schedule: peak LR 2.5e-5,
1,000 warm-up updates, cosine decay to 2.5e-6. TensorBoard logging is enabled.

Run from RLinf:

    bash wm4vla_rlinf/scripts/train_metaworld_pi05_real_image_control.sh

Use DRY_RUN=1 to inspect the command without starting training. Environment
overrides include VENV_PATH, TRAIN_DATA_PATHS, INITIAL_CHECKPOINT,
NORM_STATS_DIR, MODEL_PATH, SAVE_ROOT, and EXPERIMENT_NAME. The data cache is
./data; normalization comes from the original
pi05_base_pytorch/pi05_base_pytorch/lerobot/metaworld_mt50/norm_stats.json.

The model loader needs weights and normalization in one directory. A lightweight
initial_model directory in the new experiment contains symlinks to those two
source files. It never copies or modifies the original checkpoint or assets.

Outputs default to ./outputs/rlinf_rebuttal, with full checkpoints every
5,000 updates to fit available storage. Use a distinct EXPERIMENT_NAME for each
fresh run. RESUME_DIR restarts this new experiment after an interruption;
TOTAL_STEPS then remains its final step target, not an additional update count.
For the initial continuation, leave RESUME_DIR unset: it must perform another
30,000 updates, rather than resume the completed source run at step 30,000.

The launcher propagates Python failures through tee. Detach with tmux and
verify GPU placement and finite training loss after startup. Evaluate the
result using the same forecast inputs and execution settings as WM4VLA+.

Validation:

    bash -n wm4vla_rlinf/scripts/train_metaworld_pi05_real_image_control.sh
    python -m pytest -q tests/unit_tests/test_metaworld_real_image_control_launcher.py
