# MetaWorld image-only control

Use one frozen VLA checkpoint and one evaluation pipeline to compare
`stale`, `forecast` (the default), and `oracle` image inputs.
No additional training is needed.

At replan time t with horizon h:

| Source | Image sent to the VLA |
| --- | --- |
| stale | Real image at t-h |
| forecast | WM prediction of t from the image at t-h and the h executed actions |
| oracle | Real render at t, the same target time as the prediction |

All modes execute the same world-model call when history is sufficient.
Only the image returned to the policy changes. Current real state, prompt,
prefix handling, action chunk, sampling, camera, success logic and episode
length remain unchanged. With insufficient history all modes use the same
current-image fallback. The default forecast path retains the old behavior.

The evaluator simulates image age using a history buffer; environment time does
not advance during inference. Oracle uses the existing current render and does
not step the environment into the future. This ablation isolates image choice;
it does not independently validate real-robot end-to-end latency matching.

## Run

Set the same explicit VLA, WM, LightVAE and norm-stat paths for all arms.
The common wrapper forwards additional command-line arguments:

```bash
export OPENPI_CKPT=/absolute/path/to/frozen_vla/full_weights.pt
export WM_CHECKPOINT_PATH=/absolute/path/to/world_model/model_ema_bf16.pt
export LIGHTVAE_PTH=/absolute/path/to/lightvae.safetensors
export NORM_STATS_DIR=/absolute/path/to/model_assets
export POLICY_GPU=4 WM_GPU=4 MUJOCO_EGL_DEVICE_ID=4
export EVAL_SEED=0 WM_DELAY=6
export LOG_DIR=/absolute/path/to/new/output/seed0/h6/stale
export EXP_NAME=image_control_seed0_h6_stale

bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh \
  --policy_image_source stale \
  --log_dir "$LOG_DIR" \
  --episode_results_path "$LOG_DIR/episodes.jsonl"
```

Repeat for oracle and seeds 0, 1, 2 at h=2,3,5,6. Keep the same checkpoint,
horizon, seed and all other settings when reusing a forecast result. The
`WM_DELAY` / `--wm4vla_delay_steps` argument is h, not a separately
modeled VLA-only d. Any mapping from h to d requires an explicit WM-delay
assumption.

The optional JSONL output records task/trial IDs, run/episode seeds, success,
image source and horizon for paired analysis. Its path must be new so that
rerunning cannot silently append duplicate trials. Without the option, existing
logging is unchanged. Report the equal-four-group macro average and the
equal-50-task average separately, with seed variation and paired uncertainty.
Closed-loop actions may diverge between arms as a consequence of the changed
image; the action-prefix construction rule remains fixed.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  tests/unit_tests/test_metaworld_image_source_control.py
```

The tests exercise the source functions and the real evaluation loop with a
small deterministic environment and recording WM/policy replacements, without
loading simulator or model dependencies. They check equal WM computation,
executed-prefix selection, history fallback, unchanged state/replan scheduling,
and paired episode records.


## Select fewer seeds in an active run

A run-local `.allowed_eval_seeds` file lists the seeds allowed to start,
one per line. For example, writing `0` into that file at the run root
allows seed 0 and rejects seeds 1/2. The common evaluation wrapper checks the
nearest ancestor policy of `LOG_DIR` before any model checks, imports or GPU
work. Rejected jobs exit with code 78. Without a policy, existing launches
are unchanged. Already-running evaluations continue unaffected.

Changing a manifest alone does not update a running supervisor's in-memory
queue. A supervisor that treats cancelled jobs as failures also needs its
completion accounting updated or reconciled. Keep all seed-0 stale/oracle
jobs when reducing the number of seeds, and preserve cancelled-job records
rather than deleting logs. A single-seed result has no across-seed sample
standard deviation; report it as unavailable rather than zero.
