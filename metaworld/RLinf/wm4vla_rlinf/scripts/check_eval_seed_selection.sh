#!/usr/bin/env bash
# Return 78 when a run-local .allowed_eval_seeds file cancels this seed.
set -euo pipefail

directory="${1:-}"
seed="${2:-0}"
while [[ -n "${directory}" ]]; do
  policy="${directory}/.allowed_eval_seeds"
  if [[ -f "${policy}" ]]; then
    while IFS= read -r allowed_seed || [[ -n "${allowed_seed}" ]]; do
      if [[ "${allowed_seed}" == "${seed}" ]]; then
        exit 0
      fi
    done < "${policy}"
    echo "Evaluation seed ${seed} cancelled by ${policy}" >&2
    exit 78
  fi
  parent="$(dirname -- "${directory}")"
  if [[ "${parent}" == "${directory}" ]]; then
    break
  fi
  directory="${parent}"
done
exit 0
