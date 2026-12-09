#!/usr/bin/env bash
# Record the exit status of one detached Cosmos K6 torchrun node.
set -u

: "${TRAIN_SCRIPT:?Set TRAIN_SCRIPT}"
: "${EXITCODE_FILE:?Set EXITCODE_FILE}"

bash "${TRAIN_SCRIPT}" "$@"
status=$?
tmp="${EXITCODE_FILE}.tmp.$$"
printf '%s\n' "${status}" > "${tmp}"
mv "${tmp}" "${EXITCODE_FILE}"
exit "${status}"
