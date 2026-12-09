"""Unified wm4vla conditioning defaults.

This module is the single source of truth for delay ranges and the
action-prefix plus global-delay tensor contract used by wm4vla.
"""

DEFAULT_MAX_DELAY = 8

# Training excludes delay=0 because the real observation is used directly.
TRAIN_DELAY_MIN = 1
TRAIN_DELAY_MAX = DEFAULT_MAX_DELAY

# Inference may request delay=0, which should bypass the world model.
INFER_DELAY_MIN = 0
INFER_DELAY_MAX = DEFAULT_MAX_DELAY

ACTION_CHUNK_LEN = DEFAULT_MAX_DELAY
BYPASS_WM_WHEN_DELAY_ZERO = True
ACTION_MASK_DIM = 1
DELAY_SCALAR_DIM = 1

DEFAULT_EVAL_DELAYS = tuple(range(INFER_DELAY_MIN, INFER_DELAY_MAX + 1))

# MetaWorld trains on delay 1-6 with a six-slot action prefix.
METAWORLD_TRAIN_DELAY_MIN = 1
METAWORLD_TRAIN_DELAY_MAX = 6
METAWORLD_INFER_DELAY_MIN = 0
METAWORLD_INFER_DELAY_MAX = METAWORLD_TRAIN_DELAY_MAX
METAWORLD_ACTION_CHUNK_LEN = METAWORLD_TRAIN_DELAY_MAX
METAWORLD_DEFAULT_EVAL_DELAYS = tuple(
    range(METAWORLD_TRAIN_DELAY_MIN, METAWORLD_INFER_DELAY_MAX + 1)
)

# DreamDojo uses a dedicated 6-slot MetaWorld setup. Keeping this separate
# prevents a DreamDojo experiment from silently changing the canonical
# MetaWorld teacher and distillation pipelines above.
DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN = 1
DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX = 6
DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN = DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX
DREAMDOJO_METAWORLD_DEFAULT_EVAL_DELAYS = tuple(
    range(
        DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX + 1,
    )
)

KINETIX_RAW_ACTION_DIM = 6
LIBERO_RAW_ACTION_DIM = 7
METAWORLD_RAW_ACTION_DIM = 4

# Per-slot feature = raw action + valid-action mask.
KINETIX_ACTION_SLOT_DIM = KINETIX_RAW_ACTION_DIM + ACTION_MASK_DIM
LIBERO_ACTION_SLOT_DIM = LIBERO_RAW_ACTION_DIM + ACTION_MASK_DIM
METAWORLD_ACTION_SLOT_DIM = METAWORLD_RAW_ACTION_DIM + ACTION_MASK_DIM
