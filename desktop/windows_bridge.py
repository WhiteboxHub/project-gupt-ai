"""Authenticated client for GUPT's local Windows screenshot named-pipe bridge."""
from __future__ import annotations

import ctypes
import json
import os
import struct
import time
import uuid
from pathlib import Path
from typing import Any

PIPE_NAME = r"\\.\pipe\GuptScreenshotBridge"
MAGIC = 0x47555054
VERSION = 1
HELLO, HEALTH, SCREENSHOT, SCREENSHOT_RESPONSE, ERROR = 1, 2, 3, 4, 5
MAX_PAYLOAD = 16 * 1024 * 1024
HEADER = struct.Struct("<IHHI")
U32 = struct.Struct("<I")
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
GENERIC_READ, GENERIC_WRITE, OPEN_EXISTING = 0x80000000, 0x40000000, 3
FILE_ATTRIBUTE_NORMAL = 0x80
ERROR_PIPE_BUSY = 231


class BridgeError(RuntimeError):
    pass


def _kernel32():
    if os.name != "nt":
        raise BridgeError("Screenshot capture through GUPT named pipe is available on Windows only.")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                              ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                           ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.WaitNamedPipeW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
    return k


def _read_exact(k, handle, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        buf = ctypes.create_string_buffer(size - len(chunks))
        done = ctypes.c_uint32()
        if not k.ReadFile(handle, buf, len(buf), ctypes.byref(done), None) or not done.value:
            raise BridgeError(f"Named-pipe read failed (Win32 {ctypes.get_last_error()}).")
        chunks.extend(buf.raw[:done.value])
    return bytes(chunks)


def _write_all(k, handle, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        buf = ctypes.create_string_buffer(data[offset:])
        done = ctypes.c_uint32()
        if not k.WriteFile(handle, buf, len(data) - offset, ctypes.byref(done), None) or not done.value:
            raise BridgeError(f"Named-pipe write failed (Win32 {ctypes.get_last_error()}).")
        offset += done.value


def _send(k, handle, msg_type: int, payload: bytes = b"") -> None:
    if len(payload) > MAX_PAYLOAD:
        raise BridgeError("Named-pipe message exceeds the 16 MiB limit.")
    _write_all(k, handle, HEADER.pack(MAGIC, VERSION, msg_type, len(payload)) + payload)


def _receive(k, handle) -> tuple[int, bytes]:
    magic, version, msg_type, length = HEADER.unpack(_read_exact(k, handle, HEADER.size))
    if magic != MAGIC or version != VERSION or length > MAX_PAYLOAD:
        raise BridgeError("Invalid GUPT screenshot-bridge frame.")
    return msg_type, _read_exact(k, handle, length) if length else b""


def _token_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or "."
    return Path(base) / "Gupt" / "bridge.token"


def capture_remote_screenshot(fmt: str = "png", quality: int = 90) -> tuple[bytes, dict[str, Any]]:
    token_path = _token_path()
    try:
        token = token_path.read_text(encoding="ascii").strip()
    except OSError as exc:
        raise BridgeError(f"GUPT screenshot bridge token not found at {token_path}. Is the desktop session running?") from exc
    if not token:
        raise BridgeError("GUPT screenshot bridge token is empty.")

    k = _kernel32()
    handle = k.CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, None,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if handle == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        if err == ERROR_PIPE_BUSY:
            k.WaitNamedPipeW(PIPE_NAME, 3000)
            handle = k.CreateFileW(PIPE_NAME, GENERIC_READ | GENERIC_WRITE, 0, None,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
        if handle == INVALID_HANDLE_VALUE:
            raise BridgeError(f"Cannot connect to GUPT screenshot bridge (Win32 {ctypes.get_last_error()}).")
    try:
        _send(k, handle, HELLO, json.dumps({"token": token}).encode("utf-8"))
        kind, payload = _receive(k, handle)
        if kind == ERROR:
            raise BridgeError(json.loads(payload.decode("utf-8")).get("message", "Bridge authentication failed."))
        if kind != HELLO:
            raise BridgeError("Unexpected response during screenshot bridge authentication.")

        request_id = uuid.uuid4().hex
        request = {"request_id": request_id, "format": fmt, "quality": max(10, min(100, int(quality))), "mode": "full"}
        _send(k, handle, SCREENSHOT, json.dumps(request).encode("utf-8"))
        kind, payload = _receive(k, handle)
        if kind == ERROR:
            err = json.loads(payload.decode("utf-8"))
            raise BridgeError(err.get("message", err.get("code", "Screenshot capture failed.")))
        if kind != SCREENSHOT_RESPONSE or len(payload) < U32.size:
            raise BridgeError("Unexpected screenshot response from GUPT.")
        meta_len = U32.unpack_from(payload)[0]
        if meta_len > len(payload) - U32.size:
            raise BridgeError("Malformed screenshot metadata.")
        metadata = json.loads(payload[U32.size:U32.size + meta_len].decode("utf-8"))
        image = payload[U32.size + meta_len:]
        if not image or metadata.get("request_id") != request_id:
            raise BridgeError("Screenshot response did not match the request.")
        return image, metadata
    finally:
        k.CloseHandle(handle)
