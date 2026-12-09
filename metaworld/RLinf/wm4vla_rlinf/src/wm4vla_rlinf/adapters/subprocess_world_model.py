# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Subprocess RPC adapter for running WM4VLA world models in another env."""

from __future__ import annotations

import atexit
import base64
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


_DEFAULT_INNER_CLASS = (
    "wm4vla_rlinf.adapters.metaworld_distilled_lightvae."
    "MetaWorldDistilledLightVAEWorldModel"
)

_RETRYABLE_ERROR_MARKERS = (
    "cuda error",
    "unspecified launch failure",
    "illegal memory access",
    "device-side assert",
    "cublas_status",
    "cudnn_status",
    "not reachable because it exited",
    "request failed before a response",
    "connection closed",
    "timed out",
)


def _encode_array(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_array(payload: str) -> np.ndarray:
    data = base64.b64decode(payload.encode("ascii"))
    return np.load(io.BytesIO(data), allow_pickle=False)


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _send_message(sock: socket.socket, message: dict[str, Any]) -> None:
    payload = json.dumps(message).encode("utf-8")
    sock.sendall(struct.pack("!I", len(payload)))
    sock.sendall(payload)


def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    chunks = []
    remaining = num_bytes
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("WM4VLA subprocess connection closed.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(sock: socket.socket) -> dict[str, Any]:
    header = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", header)
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


def _default_server_path() -> str:
    return str(
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "wm4vla_world_model_server.py"
    )


class SubprocessMetaWorldWorldModel:
    """MetaWorld WM adapter that forwards inference to a separate Python process."""

    def __init__(
        self,
        python: str,
        server_path: str | None = None,
        inner_class_path: str = _DEFAULT_INNER_CLASS,
        inner_init_kwargs: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
        max_request_retries: int = 0,
        request_retry_backoff: float = 0.0,
        log_path: str | None = None,
        **common_inner_kwargs: Any,
    ):
        self.host = host
        self.port = int(port or _find_free_port(host))
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.max_request_retries = int(max_request_retries)
        self.request_retry_backoff = float(request_retry_backoff)
        self._process: subprocess.Popen[str] | None = None
        self._log_handle = None

        init_kwargs = dict(inner_init_kwargs or {})
        for key, value in common_inner_kwargs.items():
            if value is not None:
                init_kwargs.setdefault(key, value)

        server = server_path or _default_server_path()
        self._command = [
            str(python),
            str(server),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--class-path",
            inner_class_path,
            "--init-kwargs-json",
            json.dumps(init_kwargs),
        ]

        child_env = os.environ.copy()
        if env:
            child_env.update({str(key): str(value) for key, value in env.items()})
        self._child_env = child_env
        self._cwd = cwd

        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(log_path, "a", buffering=1)
        else:
            self._log_handle = tempfile.NamedTemporaryFile(
                mode="a",
                prefix="wm4vla_world_model_",
                suffix=".log",
                delete=False,
            )

        self._start_process()
        atexit.register(self.close)
        self._wait_until_ready(timeout=self.startup_timeout)

    def _adapter_log(self, message: str) -> None:
        if self._log_handle is not None:
            print(
                f"[SubprocessMetaWorldWorldModel] {message}",
                file=self._log_handle,
                flush=True,
            )

    def _start_process(self) -> None:
        self._process = subprocess.Popen(
            self._command,
            cwd=self._cwd,
            env=self._child_env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._adapter_log(f"started subprocess pid={self._process.pid}")

    def _log_path(self) -> str:
        return str(getattr(self._log_handle, "name", "<unknown>"))

    def _process_status(self) -> str:
        if self._process is None:
            return "not started"
        return_code = self._process.poll()
        if return_code is None:
            return f"running pid={self._process.pid}"
        return f"exited returncode={return_code}"

    def _wait_until_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        last_error: Exception | None = None
        while time.time() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    "WM4VLA subprocess exited during startup. "
                    f"Status: {self._process_status()}. Log: {self._log_path()}"
                )
            try:
                response = self._request_once(
                    {"method": "ping"},
                    timeout=2.0,
                    wrap_connection_errors=False,
                )
                if response.get("ok"):
                    return
            except OSError as exc:
                last_error = exc
                time.sleep(0.5)
        raise TimeoutError(
            "Timed out waiting for WM4VLA subprocess. "
            f"Last error: {last_error}. Status: {self._process_status()}. "
            f"Log: {self._log_path()}"
        )

    def _request_once(
        self,
        message: dict[str, Any],
        timeout: float | None = None,
        *,
        wrap_connection_errors: bool = True,
    ) -> dict[str, Any]:
        try:
            with socket.create_connection(
                (self.host, self.port),
                timeout=timeout or self.request_timeout,
            ) as sock:
                sock.settimeout(timeout or self.request_timeout)
                _send_message(sock, message)
                response = _recv_message(sock)
        except OSError as exc:
            if not wrap_connection_errors:
                raise
            status = self._process_status()
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    "WM4VLA subprocess is not reachable because it exited. "
                    f"Original socket error: {exc}. Status: {status}. "
                    f"Log: {self._log_path()}"
                ) from exc
            raise RuntimeError(
                "WM4VLA subprocess request failed before a response. "
                f"Original socket error: {exc}. Status: {status}. "
                f"Log: {self._log_path()}"
            ) from exc
        if not response.get("ok", False):
            raise RuntimeError(
                response.get("error", "WM4VLA subprocess request failed.")
                + f"\nWM log: {self._log_path()}"
            )
        return response

    def _is_retryable_request_error(
        self,
        message: dict[str, Any],
        exc: Exception,
    ) -> bool:
        if message.get("method") != "predict_for_eval":
            return False
        if isinstance(exc, OSError):
            return True
        error_text = str(exc).lower()
        return any(marker in error_text for marker in _RETRYABLE_ERROR_MARKERS)

    def _stop_process(self, *, graceful: bool) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            if graceful:
                try:
                    self._request_once({"method": "shutdown"}, timeout=2.0)
                except Exception:
                    pass
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        self._process = None

    def _restart_process(self, reason: str) -> None:
        first_line = reason.splitlines()[0] if reason else "<unknown>"
        self._adapter_log(f"restarting subprocess after failure: {first_line}")
        self._stop_process(graceful=False)
        if self.request_retry_backoff > 0:
            time.sleep(self.request_retry_backoff)
        self._start_process()
        self._wait_until_ready(timeout=self.startup_timeout)

    def _request(
        self,
        message: dict[str, Any],
        timeout: float | None = None,
        *,
        wrap_connection_errors: bool = True,
    ) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                return self._request_once(
                    message,
                    timeout=timeout,
                    wrap_connection_errors=wrap_connection_errors,
                )
            except Exception as exc:
                if (
                    attempt >= self.max_request_retries
                    or not self._is_retryable_request_error(message, exc)
                ):
                    raise
                attempt += 1
                self._adapter_log(
                    f"request failed; retry={attempt}/{self.max_request_retries}"
                )
                self._restart_process(str(exc))

    def predict_for_eval(
        self,
        image: np.ndarray,
        action: np.ndarray,
        inference_delay: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        response = self._request(
            {
                "method": "predict_for_eval",
                "image": _encode_array(np.asarray(image)),
                "action": _encode_array(np.asarray(action)),
                "inference_delay": int(inference_delay),
                "task_description": task_description,
                "seed": int(seed),
            }
        )
        return _decode_array(response["image"])

    def close(self) -> None:
        self._stop_process(graceful=True)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


__all__ = ["SubprocessMetaWorldWorldModel"]
