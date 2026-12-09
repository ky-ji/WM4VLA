#! /usr/bin/env python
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

"""Length-prefixed JSON RPC server for WM4VLA world-model inference."""

from __future__ import annotations

import argparse
import base64
import importlib
import io
import json
import pathlib
import socketserver
import struct
import sys
import traceback
from typing import Any

import numpy as np


_THIS_FILE = pathlib.Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _encode_array(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_array(payload: str) -> np.ndarray:
    data = base64.b64decode(payload.encode("ascii"))
    return np.load(io.BytesIO(data), allow_pickle=False)


def _load_class(class_path: str) -> type[Any]:
    module_name, sep, attr_name = class_path.rpartition(".")
    if not sep:
        raise ValueError(f"Expected dotted class path, got {class_path!r}.")
    module = importlib.import_module(module_name)
    cls = getattr(module, attr_name)
    if not callable(cls):
        raise TypeError(f"{class_path!r} is not callable.")
    return cls


def _recv_exact(request, num_bytes: int) -> bytes:
    chunks = []
    remaining = num_bytes
    while remaining:
        chunk = request.recv(remaining)
        if not chunk:
            raise ConnectionError("Client closed the WM4VLA RPC connection.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(request) -> dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(request, 4))
    return json.loads(_recv_exact(request, length).decode("utf-8"))


def _send_message(request, message: dict[str, Any]) -> None:
    payload = json.dumps(message).encode("utf-8")
    request.sendall(struct.pack("!I", len(payload)))
    request.sendall(payload)


class _WMServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, world_model):
        super().__init__(server_address, handler_cls)
        self.world_model = world_model


class _WMRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            message = _recv_message(self.request)
            response = self._handle_message(message)
        except Exception:
            response = {"ok": False, "error": traceback.format_exc()}
        _send_message(self.request, response)

    def _handle_message(self, message: dict[str, Any]) -> dict[str, Any]:
        method = message.get("method")
        if method == "ping":
            return {"ok": True}
        if method == "shutdown":
            self.server.shutdown()
            return {"ok": True}
        if method != "predict_for_eval":
            raise ValueError(f"Unknown WM4VLA RPC method: {method!r}")

        pred = self.server.world_model.predict_for_eval(
            image=_decode_array(message["image"]),
            action=_decode_array(message["action"]),
            inference_delay=int(message["inference_delay"]),
            task_description=str(message.get("task_description", "")),
            seed=int(message.get("seed", 0)),
        )
        return {"ok": True, "image": _encode_array(np.asarray(pred))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--class-path", required=True)
    parser.add_argument("--init-kwargs-json", default="{}")
    args = parser.parse_args()

    init_kwargs = json.loads(args.init_kwargs_json)
    if not isinstance(init_kwargs, dict):
        raise TypeError("--init-kwargs-json must decode to a JSON object.")
    world_model = _load_class(args.class_path)(**init_kwargs)

    with _WMServer((args.host, args.port), _WMRequestHandler, world_model) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
