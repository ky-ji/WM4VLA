# MetaWorld MT50 Teacher and Distillation

> For paper experiments, use the fixed, hardware-portable contract in
> [`metaworld_reproducibility.md`](metaworld_reproducibility.md).  Commands and
> machine paths below are retained only as historical notes.

This branch uses the existing 8-slot action contract for LIBERO/PI-LIBERO and
MetaWorld. MetaWorld trains on delay range `[5,8]`:

- global `ACTION_CHUNK_LEN=8`
- MetaWorld `METAWORLD_ACTION_CHUNK_LEN=8`
- MetaWorld raw action dim is `4`
- MetaWorld model action slot dim is `5` (`4` action values + `1` valid mask)

Use MetaWorld teacher checkpoints trained with `num_action_per_chunk=8`.
Older MetaWorld checkpoints trained with `num_action_per_chunk=12` are not
shape-compatible with this config.

This branch uses `ActionConditionedMinimalV1LVGDiT` with the action prefix
encoded as extra cross-attention context tokens. Both teacher training and DMD2
distillation must use checkpoints produced by this action-context-token
architecture. Older checkpoints from the temporal-mixer/action-summary path are
not compatible with the current distillation config.

## Environment

```bash
export WANDB_API_KEY=""  # Set your W&B key or leave empty with WANDB_MODE=offline

export METAWORLD_DATA_ROOT=./data/metaworld_mt50
export METAWORLD_T5_EMB_PATH=${METAWORLD_DATA_ROOT}/meta/t5_embeddings.pkl
export LIGHTVAE_PTH=./outputs/wm4vla/vae/metaworld/wan21_lightvae_distill_metaworld/exports/lightvae_step_0013000.safetensors
export LIGHTX2V_ROOT=../LightX2V
```

## Precompute T5

The existing T5 precompute script works for MetaWorld because it reads
`meta/tasks.jsonl`.

```bash
CUDA_VISIBLE_DEVICES=0 python wm4vla/scripts/precompute_libero_t5.py \
  --data-root "${METAWORLD_DATA_ROOT}" \
  --t5-model /path/to/google-t5-11b
```

## Train Teacher

```bash
METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT}" \
METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH}" \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
LIGHTX2V_ROOT="${LIGHTX2V_ROOT}" \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
BATCH_SIZE=24 \
SAMPLED_DELAY_MIN=5 \
SAMPLED_DELAY_MAX=8 \
bash wm4vla/scripts/train_wm_metaworld.sh
```

For delay 5-8 random sampling without curriculum, the default is already
`SAMPLED_DELAY_MIN=5` and `SAMPLED_DELAY_MAX=8`:

```bash
SAMPLED_DELAY_MIN=5 \
SAMPLED_DELAY_MAX=8 \
bash wm4vla/scripts/train_wm_metaworld.sh
```

For delay 5-8 random-sampling curriculum learning, keep the MetaWorld model
action contract at 8 slots and only increase the sampled delay upper bound:

```text
[5,5] -> [5,6] -> [5,7] -> [5,8]
```

Each stage uses the same experiment/output directory and sets
`trainer.max_iter` to the cumulative iteration target, so the trainer resumes
from that experiment's `latest_checkpoint.txt` between stages.

```bash
export IMAGINAIRE_OUTPUT_ROOT=/path/to/output/metaworld_cross_atten_curriculum5-8

METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT}" \
METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH}" \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
LIGHTX2V_ROOT="${LIGHTX2V_ROOT}" \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
BATCH_SIZE=24 \
CURRICULUM_DELAY_MIN=5 \
CURRICULUM_DELAY_START=5 \
CURRICULUM_DELAY_END=8 \
STAGE_ITERS=2000 \
POST_CURRICULUM_MAX_ITER=30000 \
bash wm4vla/scripts/train_wm_delay_curriculum_metaworld.sh
```

With the example above:

- stage 1 samples `delay in [5,5]` and trains to `2,000` iters
- stage 2 samples `delay in [5,6]` and trains to `4,000` iters
- stage 3 samples `delay in [5,7]` and trains to `6,000` iters
- stage 4 samples `delay in [5,8]` and trains to `8,000` iters
- post-curriculum continues sampling `delay in [5,8]` until `30,000` iters

For fixed delay 8 teacher training:

```bash
FIXED_DELAY=8 bash wm4vla/scripts/train_wm_metaworld.sh
```

## Distill

The MetaWorld DMD2 experiments already use:

- `net=cosmos_v1_2B_action_conditioned_student`
- `net_teacher=cosmos_v1_2B_action_conditioned_teacher`
- `net_fake_score=cosmos_v1_2B_action_conditioned_fake_score`

These names resolve to the same `ActionConditionedMinimalV1LVGDiT`
implementation used by teacher training, so after the action-context-token code
change the student, teacher, and fake-score nets all append action context
tokens into cross-attention. Do not switch this distillation path to
`action_chunk_conditioned`; that is a different architecture.

Set the teacher checkpoint path to a cross-attention action-context-token
teacher, then launch DMD2 distillation:

```bash
export WM4VLA_METAWORLD_TEACHER_CKPT=/path/to/cross_attn_teacher/model_ema_bf16.pt
export IMAGINAIRE_OUTPUT_ROOT=/path/to/output/student/metaworld_distill_cross_atten_delay5-8_lightvae

METAWORLD_DATA_ROOT="${METAWORLD_DATA_ROOT}" \
METAWORLD_T5_EMB_PATH="${METAWORLD_T5_EMB_PATH}" \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
LIGHTX2V_ROOT="${LIGHTX2V_ROOT}" \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
BATCH_SIZE=8 \
bash wm4vla/scripts/train_distill_metaworld.sh
```

`train_distill_metaworld.sh` validates the teacher checkpoint before launching:
it checks the 8-slot MetaWorld action contract and requires
`action_context_proj.*` keys. If the checkpoint still contains
`action_summary_to_B_D.*` or `action_temporal_mixer.*`, it is from the old
temporal-mixer/action-summary path and must not be used for this distillation
run.

For fixed delay 8 distillation:

```bash
WM4VLA_METAWORLD_TEACHER_CKPT=/path/to/cross_attn_teacher/model_ema_bf16.pt \
bash wm4vla/scripts/train_distill_delay8_metaworld.sh
```

The filename is historical; its default `FIXED_DELAY` is now `8` for MetaWorld.

## Evaluate

Teacher:

```bash
CKPT=/path/to/teacher/model_ema_bf16.pt \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
bash wm4vla/scripts/eval_wm_delay8_metaworld.sh
```

Distilled model:

```bash
CKPT=/path/to/distilled/model_ema_bf16.pt \
LIGHTVAE_PTH="${LIGHTVAE_PTH}" \
bash wm4vla/scripts/eval_distilled_delay8_metaworld.sh
```

For a delay 5-8 teacher, evaluate all trained delays directly with:

```bash
python wm4vla/scripts/eval_world_model.py \
  --ckpt /path/to/teacher/model_ema_bf16.pt \
  --data-root "${METAWORLD_DATA_ROOT}" \
  --experiment ac_metaworld_mt50_256_pixels_2b \
  --t5-emb-path "${METAWORLD_T5_EMB_PATH}" \
  --delays 5 6 7 8 \
  --tokenizer-backend lightvae \
  --lightvae-pth "${LIGHTVAE_PTH}" \
  --lightx2v-root "${LIGHTX2V_ROOT}"
```

For task 0 only, use `EXPERIMENT=ac_metaworld_mt50_256_pixels_2b_task0` for
teacher training, `TASK=task0` for distillation, and `TASK_INDICES=0` for
evaluation.
