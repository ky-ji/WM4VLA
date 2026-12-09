# OpenPI Evaluation Scripts

This directory contains evaluation scripts for OpenPI models. Compared to the RLinf evaluation script, this script provides more granular metrics, such as success rates across different difficulty levels in MetaWorld or task completion statistics for varying sequence lengths in CALVIN. 

However, this script is slower due to its single-threaded execution, taking approximately 2 hours on a single H100 GPU.

## Environment Setup

**IMPORTANT**: Before running any evaluation script, you must export the required environment variables:

```bash
export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export PYTHONPATH=${REPO_PATH}:$PYTHONPATH
```

## Evaluation Scripts
### Parameters

All evaluation scripts share these common parameters:
- `--exp_name`: Experiment name for logging
- `--config_name`: Configuration name (e.g., `pi0_libero`, `pi05_calvin`)
- `--pretrained_path`: Path to the pretrained model checkpoint
- `--action_chunk`: Action chunk
- `--num_steps`: Denoise step for flow policy
- `--num_save_videos`: Number of videos to save
- `--video_temp_subsample`: Temporal subsampling rate for videos

🌟🌟 **Note:** 🌟🌟 Ensure that `num_steps` and `action_chunk` during evaluation strictly align with the RL training configuration. While Flow Matching policies in SFT allow for flexible num_steps due to continuous-time training, RL uses a fixed denoise step. **Consequently, when evaluating RL-tuned models, `num_steps` must remain consistent with the training config.**

### LIBERO (`libero_eval.py`)
For LIBERO, the `num_steps` and `action_chunk` parameters depend on the model and task suite; they correspond to **Denoise step** and **Action replan horizon** in our paper. Please set them in the command below.

![](https://github.com/RLinf/misc/blob/main/pic/hyper_parameters_pi_libero.png)

**Example: pi0 model**
```bash 
python toolkits/eval_scripts_openpi/libero_eval.py \
    --exp_name libero_spatial_pi0 \
    --config_name pi0_libero \
    --pretrained_path your_model_path/ \
    --task_suite_name libero_spatial \
    --num_trials_per_task 50 \
    --action_chunk $action_chunk \
    --num_steps $num_steps \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

**Example: pi05 model**
```bash
python toolkits/eval_scripts_openpi/libero_eval.py \
    --exp_name libero_spatial_pi05 \
    --config_name pi05_libero \
    --pretrained_path your_model_path/ \
    --task_suite_name libero_spatial \
    --num_trials_per_task 50 \
    --action_chunk $action_chunk \
    --num_steps $num_steps \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

### MetaWorld (`metaworld_eval.py`)

**Example: pi0 model**
```bash
python toolkits/eval_scripts_openpi/metaworld_eval.py \
    --exp_name metaworld_pi0 \
    --config_name pi0_metaworld \
    --pretrained_path your_model_path/ \
    --num_trials_per_task 10 \
    --max_steps 160 \
    --action_chunk 5 \
    --num_steps 5 \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

**Example: pi05 model**
```bash
python toolkits/eval_scripts_openpi/metaworld_eval.py \
    --exp_name metaworld_pi05 \
    --config_name pi05_metaworld \
    --pretrained_path your_model_path/ \
    --num_trials_per_task 10 \
    --max_steps 160 \
    --action_chunk 5 \
    --num_steps 5 \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

**Example: pi05 VLASH model**
Use the same OpenPI config as pi05 MetaWorld, but enable delayed image inputs and previous-action state inputs to match VLASH training with `use_state_ground_truth=False`.

```bash
python toolkits/eval_scripts_openpi/metaworld_eval.py \
    --exp_name metaworld_vlash_pi05_delay4 \
    --config_name pi05_metaworld \
    --pretrained_path /path/to/global_step_xxx/actor/model_state_dict/full_weights.pt \
    --norm_stats_dir /path/to/RLinf-Pi05-MetaWorld-SFT \
    --num_trials_per_task 10 \
    --max_steps 160 \
    --action_chunk 5 \
    --num_steps 5 \
    --vlash_delay_steps 4 \
    --vlash_state_source previous_action \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

`--pretrained_path` can also point to a directory containing `model.safetensors`, `model_state_dict/full_weights.pt`, or `actor/model_state_dict/full_weights.pt`. `--norm_stats_dir` must contain `lerobot/metaworld_mt50/norm_stats.json` when the checkpoint path itself does not include normalization stats.

**Example: pi05 WM4VLA model**
WM4VLA keeps the current real MetaWorld state, but replaces the current policy image with a world-model prediction from `obs[t-D]` and the executed action prefix `actions[t-D:t]`.

```bash
export WM_CHECKPOINT_PATH=/path/to/distilled_wm/model_ema_bf16.pt
export DISTILL_WM_ROOT=/path/to/cosmos-predict2.5
export LIGHTVAE_PTH=/path/to/lightvae_step_0013000.safetensors
export LIGHTX2V_ROOT=/path/to/LightX2V
export METAWORLD_T5_EMB_PATH=/path/to/metaworld_mt50/meta/t5_embeddings.pkl

python toolkits/eval_scripts_openpi/metaworld_eval.py \
    --exp_name metaworld_wm4vla_pi05_delay8 \
    --config_name pi05_metaworld \
    --pretrained_path /path/to/global_step_xxx/actor/model_state_dict/full_weights.pt \
    --norm_stats_dir /path/to/RLinf-Pi05-MetaWorld-SFT \
    --num_trials_per_task 10 \
    --max_steps 160 \
    --action_chunk 5 \
    --num_steps 5 \
    --wm4vla_delay_steps 8 \
    --wm4vla_num_steps 1 \
    --wm4vla_max_delay 8 \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

Do not combine `--wm4vla_delay_steps` with `--vlash_delay_steps`; they are separate evaluation modes. `--wm4vla_num_steps` controls world-model sampling and is separate from the policy denoising `--num_steps`.

When the Cosmos world-model dependencies conflict with the OpenPI/RLinf environment, use the subprocess wrapper. It runs policy evaluation in the current RLinf environment and starts WM inference from `WM_PY` in a separate environment.

```bash
export OPENPI_CKPT=./checkpoints/RLinf-Pi05-MetaWorld-SFT
export NORM_STATS_DIR=./checkpoints/RLinf-Pi05-MetaWorld-SFT
export WM_REPO=/path/to/cosmos-predict2.5
export WM_PY=$WM_REPO/.venv/bin/python
export WM_CHECKPOINT_PATH=/path/to/distilled_wm/model_ema_bf16.pt
export LIGHTVAE_PTH=/path/to/lightvae_step_0050000.safetensors
export LIGHTX2V_ROOT=/path/to/LightX2V
export METAWORLD_T5_EMB_PATH=/path/to/metaworld_mt50/meta/t5_embeddings.pkl

POLICY_GPU=2 WM_GPU=3 \
  bash wm4vla_rlinf/scripts/run_openpi_metaworld_wm4vla_subprocess.sh
```

### CALVIN (`calvin_eval.py`)

**Example: pi0 model**
```bash
python toolkits/eval_scripts_openpi/calvin_eval.py \
    --exp_name calvin_pi0 \
    --config_name pi0_calvin \
    --pretrained_path your_model_path/ \
    --num_trials 1000 \
    --max_steps 480 \
    --action_chunk 5 \
    --num_steps 5 \
    --num_save_videos 10 \
    --video_temp_subsample 10
```

**Example: pi05 model**
```bash
python toolkits/eval_scripts_openpi/calvin_eval.py \
    --exp_name calvin_pi05 \
    --config_name pi05_calvin \
    --pretrained_path your_model_path/ \
    --num_trials 1000 \
    --max_steps 480 \
    --action_chunk 5 \
    --num_steps 5 \
    --num_save_videos 10 \
    --video_temp_subsample 10
```
