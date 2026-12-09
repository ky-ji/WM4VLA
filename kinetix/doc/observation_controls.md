# Full stale and oracle observation controls

Run src/eval_observation_controls.py with observation mode stale or oracle.
Use the same policies directory, seed, levels, delay and execution horizon for
both modes. The user-selected checkpoint is:
 ./outputs/train/bc_chunk16/lyric-pyramid-1/31/policies

The policy has action chunk size 16. Defaults match eval_flow.py's 12 levels,
2048 trials per level and 5 flow sampling steps. Seed is 0. Delays 0 through 8
and all legal execution horizons up to 8 are evaluated (44 conditions). The
longest delay is evaluated first. Reuse the same horizon selection rule when
comparing modes; do not select separate best horizons for each method.

## Timing and observation definitions

At source time t, both modes retain the current full observation and execute
the same kind of committed prefix of D old actions. After this prefix:
- stale supplies the cached full observation from t, including stale robot state;
- oracle supplies the actual full observation from t+D, including realized action noise.

The new policy chunk starts at index zero in both modes. Execute s-D new
actions and retain the rest for the next period. When s=D, the newly generated
chunk is used starting in the next period. The environment advances exactly
s steps each period, counting committed-prefix transitions and termination.
Both modes share the same warm start and RNG splitting pattern. The first
completed episode in each parallel rollout is scored, as in eval_flow.py.

This is an execution-aligned observation ablation. It differs from the original
Naive implementation, which discards the first D newly generated actions.
It does not use a learned world model or propagate robot state separately.
D is the full source-to-execution observation gap; no world-model latency is
added. Comparisons with existing WM4VLA results must separately verify the
source time, total horizon, robot-state handling and schedule.

## Example

From the repository root:
 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=4 .venv/bin/python -u src/eval_observation_controls.py --policies-dir ./outputs/train/bc_chunk16/lyric-pyramid-1/31/policies --output-dir /path/to/new/stale --observation stale

Use CUDA_VISIBLE_DEVICES=5 and --observation oracle with a separate directory.
For a small smoke run, use --config.num-evals 8 --config.min-inference-delay 0
--config.max-inference-delay 0 --config.execute-horizon-mode fixed
--config.execute-horizon 8 --level-paths worlds/l/grasp_easy.json.

Outputs are manifest.json (configuration, checkpoint/source hashes), results.csv
(per-level rates and counts), summary.json (per-condition averages),
episodes/*.npz (per-trial outcomes), progress.json and status. Existing manifests
are never overwritten. The CSV method names are stale and oracle.
No training or W&B logging is performed.

## Verification

 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s tests -p test_observation_controls.py -v

The tests cover full stale inputs, oracle agreement with the actual noisy
prefix, action indexing, action-buffer carryover and delay-zero equality.
Also check a real Kinetix delay-zero pair before running the full sweep.

## Parallel shards

Use --condition-pairs 8:8 0:1 to evaluate explicit delay:horizon pairs. Shards
retain the original level RNGs and all evaluation parameters. Pairs must be
unique and valid for the configured sweep. Use distinct output directories,
and combine only disjoint, fully completed conditions. Initialization now
prepares environment and checkpoint arrays on CPU before transferring to GPU.
This avoids many small GPU dispatches during JSON loading.
