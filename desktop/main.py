"""Embedded GUPT chat companion for the Windows desktop host.

This module is intentionally separate from the FastAPI backend. The Windows
launcher starts it with --no-embedded-backend and reparents its HWND.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Any

import httpx

API_BASE = os.getenv("GUPT_AI_API_URL", "http://127.0.0.1:8765").rstrip("/")
API_TOKEN = os.getenv("GUPT_SERVICE_TOKEN", "")
WM_APP_AI_PANEL_READY = 0x8000 + 101
GWL_STYLE = -16
WS_CHILD = 0x40000000
WS_VISIBLE = 0x10000000
WS_POPUP = 0x80000000
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_SYSMENU = 0x00080000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    return headers


def _embed_window(hwnd: int, parent_hwnd: int) -> None:
    """Reparent this Tk window into the native GUPT host and notify its launcher."""
    user32 = ctypes.windll.user32
    user32.SetParent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.SetParent.restype = ctypes.c_void_p
    user32.SetParent(ctypes.c_void_p(hwnd), ctypes.c_void_p(parent_hwnd))

    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
    get_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
    set_long.restype = ctypes.c_ssize_t

    style = get_long(ctypes.c_void_p(hwnd), GWL_STYLE)
    style &= ~(WS_POPUP | WS_CAPTION | WS_THICKFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX)
    style |= WS_CHILD | WS_VISIBLE
    set_long(ctypes.c_void_p(hwnd), GWL_STYLE, style)

    user32.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    user32.PostMessageW(ctypes.c_void_p(parent_hwnd), WM_APP_AI_PANEL_READY, hwnd, 0)


class GuptChat:
    def __init__(self, root: tk.Tk, parent_hwnd: int | None) -> None:
        self.root = root
        self.parent_hwnd = parent_hwnd
        self.session_id: str | None = None
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.busy = False
        self.backend_check_running = False
        self._configure_style()
        self._build_ui()
        self.root.after(100, self._poll_events)
        self.root.after(250, self._connect_backend)
        self.root.after(10000, self._schedule_backend_check)

    def _configure_style(self) -> None:
        self.root.title("GUPT AI Assistant")
        self.root.configure(bg="#0b1220")
        self.root.minsize(300, 360)
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("TLabel", background="#0b1220", foreground="#e5e7eb", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI Semibold", 13), foreground="#ffffff")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#94a3b8")

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#111c2e", padx=14, pady=12)
        header.pack(fill="x")
        ttk.Label(header, text="GUPT AI ASSISTANT", style="Header.TLabel").pack(anchor="w")
        self.status = ttk.Label(header, text="Connecting to AI backend…", style="Status.TLabel")
        self.status.pack(anchor="w", pady=(3, 0))

        # Use a grid-managed content area so the transcript can grow while the
        # composer remains anchored and visible at the bottom of both standalone
        # and embedded window sizes.
        content = tk.Frame(self.root, bg="#0b1220")
        content.pack(fill="both", expand=True)
        content.grid_rowconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=0)
        content.grid_columnconfigure(0, weight=1)

        body = tk.Frame(content, bg="#0b1220", padx=12, pady=10)
        body.grid(row=0, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        self.chat = tk.Text(
            body, wrap="word", state="disabled", bg="#111c2e", fg="#e5e7eb",
            insertbackground="#ffffff", relief="flat", padx=12, pady=12,
            font=("Segoe UI", 10), spacing1=3, spacing3=8,
        )
        self.chat.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(body, command=self.chat.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.chat.configure(yscrollcommand=scroll.set)
        self.chat.tag_configure("user", foreground="#93c5fd", font=("Segoe UI Semibold", 10))
        self.chat.tag_configure("assistant", foreground="#86efac", font=("Segoe UI Semibold", 10))
        self.chat.tag_configure("body", foreground="#e5e7eb")

        composer = tk.Frame(content, bg="#111c2e", padx=10, pady=8)
        composer.grid(row=1, column=0, sticky="ew")
        composer.grid_columnconfigure(0, weight=1)
        self.input = tk.Text(
            composer, height=3, wrap="word", bg="#1e293b", fg="#f8fafc",
            insertbackground="#ffffff", relief="flat", padx=10, pady=8,
            font=("Segoe UI", 10),
        )
        self.input.grid(row=0, column=0, sticky="ew")
        self.input.bind("<Control-Return>", self._send_from_key)
        footer = tk.Frame(composer, bg="#111c2e")
        footer.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(footer, text="Ctrl + Enter to send", style="Status.TLabel").pack(side="left")
        self.screenshot_button = ttk.Button(footer, text="Analyze remote screen", command=self.analyze_screenshot)
        self.screenshot_button.pack(side="right", padx=(6, 0))
        self.mic_device_map: dict[str, int | None] = {"Default microphone": None}
        try:
            import sounddevice as sd
            for index, device in enumerate(sd.query_devices()):
                if int(device.get("max_input_channels", 0)) > 0:
                    label = f"{index}: {device.get('name', 'Microphone')}"
                    self.mic_device_map[label] = index
        except Exception:
            pass
        self.mic_device_var = tk.StringVar(value=next(iter(self.mic_device_map)))
        self.mic_device_picker = ttk.Combobox(
            footer, textvariable=self.mic_device_var,
            values=list(self.mic_device_map), width=18, state="readonly",
        )
        self.mic_device_picker.pack(side="right", padx=(6, 0))
        self.mic_button = ttk.Button(footer, text="Start mic", command=self.toggle_microphone)
        self.mic_button.pack(side="right", padx=(6, 0))
        self.send_button = ttk.Button(footer, text="Send", command=self.send_message)
        self.send_button.pack(side="right")
        self.recording = False
        self.audio_chunks: list[bytes] = []
        self.audio_stop = threading.Event()
        self._append("GUPT", "Hello! Ask a question, use Start mic for a spoken question, or analyze the connected remote screen.")

    def _append(self, speaker: str, message: str) -> None:
        self.chat.configure(state="normal")
        tag = "user" if speaker == "You" else "assistant"
        self.chat.insert("end", f"{speaker}\n", tag)
        self.chat.insert("end", f"{message.strip()}\n\n", "body")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _connect_backend(self) -> None:
        threading.Thread(target=self._connect_worker, daemon=True).start()

    def _connect_worker(self) -> None:
        try:
            with httpx.Client(timeout=8.0, headers=_headers()) as client:
                response = client.get(f"{API_BASE}/health")
                response.raise_for_status()
                profile = {"resume": "", "job_description": "", "instructions": ""}
                created = client.post(f"{API_BASE}/sessions", json=profile)
                created.raise_for_status()
                self.events.put(("connected", created.json()["session_id"]))
        except Exception as exc:
            self.events.put(("error", f"Cannot connect to {API_BASE}: {exc}"))

    def _schedule_backend_check(self) -> None:
        if not self.backend_check_running:
            self.backend_check_running = True
            threading.Thread(
                target=self._backend_health_worker,
                args=(self.session_id,),
                daemon=True,
            ).start()
        self.root.after(10000, self._schedule_backend_check)

    def _backend_health_worker(self, session_id: str | None) -> None:
        try:
            with httpx.Client(timeout=3.0, headers=_headers()) as client:
                response = client.get(f"{API_BASE}/health")
                response.raise_for_status()
                if not session_id:
                    created = client.post(
                        f"{API_BASE}/sessions",
                        json={"resume": "", "job_description": "", "instructions": ""},
                    )
                    created.raise_for_status()
                    session_id = created.json()["session_id"]
            self.events.put(("backend_health", session_id))
        except Exception as exc:
            self.events.put(("backend_down", str(exc)))

    def send_message(self) -> None:
        if self.busy or self.recording:
            return
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        self.input.delete("1.0", "end")
        self._append("You", text)
        self.busy = True
        self.send_button.configure(state="disabled")
        threading.Thread(target=self._send_worker, args=(text,), daemon=True).start()

    def _send_from_key(self, _event: object) -> str:
        self.send_message()
        return "break"

    def _send_worker(self, text: str) -> None:
        try:
            if not self.session_id:
                raise RuntimeError("AI session is not ready yet. Wait for the Connected status.")
            payload = {"session_id": self.session_id, "source": "chat", "text": text, "final": True}
            with httpx.Client(timeout=90.0, headers=_headers()) as client:
                response = client.post(f"{API_BASE}/orchestrate", json=payload)
                response.raise_for_status()
                result = response.json()
            self.events.put(("reply", result.get("response") or "GUPT returned an empty response."))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def toggle_microphone(self) -> None:
        if self.busy:
            return
        if not self.recording:
            if not self.session_id:
                self._append("GUPT", "Wait until the AI backend is connected before recording.")
                return
            self.recording = True
            self.audio_chunks = []
            self.audio_stop.clear()
            device = self.mic_device_map.get(self.mic_device_var.get())
            self.mic_button.configure(text="Stop & send")
            self.status.configure(text="Listening · click Stop & send when finished")
            threading.Thread(target=self._record_microphone, args=(device,), daemon=True).start()
        else:
            self.recording = False
            self.busy = True
            self.audio_stop.set()
            self.mic_button.configure(text="Processing…", state="disabled")

    def _record_microphone(self, device: int | None) -> None:
        try:
            import sounddevice as sd
            with sd.RawInputStream(
                device=device, samplerate=16000, channels=1,
                dtype="int16", blocksize=1600,
            ) as stream:
                # 1,200 x 100 ms blocks caps one push-to-talk capture at 120 seconds,
                # comfortably below the backend's 8 MiB batch-audio limit.
                for _ in range(1200):
                    if self.audio_stop.is_set():
                        break
                    data, _overflowed = stream.read(1600)
                    self.audio_chunks.append(bytes(data))
            pcm = b"".join(self.audio_chunks)
            if not pcm:
                raise RuntimeError("No microphone audio was captured.")
            import io
            import wave
            audio_file = io.BytesIO()
            with wave.open(audio_file, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(pcm)
            audio = audio_file.getvalue()
            import websocket
            ws_url = API_BASE.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + "/audio/ws"
            headers = [f"Authorization: Bearer {API_TOKEN}"] if API_TOKEN else []
            with websocket.create_connection(ws_url, timeout=60, header=headers) as ws:
                for offset in range(0, len(audio), 48 * 1024):
                    ws.send_binary(audio[offset:offset + 48 * 1024])
                ws.send(json.dumps({
                    "type": "audio.end", "protocol_version": 1,
                    "session_id": self.session_id, "content_type": "audio/wav",
                }))
                result = json.loads(ws.recv())
            if result.get("status") == "error":
                raise RuntimeError(result.get("message") or result.get("code") or "Audio processing failed.")
            transcript = result.get("transcript", "").strip()
            response = result.get("response", "").strip()
            self.events.put(("audio_reply", (transcript, response)))
        except Exception as exc:
            self.events.put(("error", f"Microphone: {exc}"))

    def analyze_screenshot(self) -> None:
        if self.busy or self.recording:
            return
        if not self.session_id:
            self._append("GUPT", "Wait until the AI backend is connected before capturing the remote screen.")
            return
        self.busy = True
        self.screenshot_button.configure(state="disabled")
        self.status.configure(text="Capturing remote screen…")
        threading.Thread(target=self._screenshot_worker, daemon=True).start()

    def _screenshot_worker(self) -> None:
        try:
            from desktop.windows_bridge import capture_remote_screenshot
            image, metadata = capture_remote_screenshot("png")
            with httpx.Client(timeout=120.0, headers=_headers()) as client:
                response = client.post(
                    f"{API_BASE}/screenshots/analyze",
                    params={"session_id": self.session_id},
                    content=image,
                    headers={"Content-Type": "image/png"},
                )
                response.raise_for_status()
                result = response.json()
            self.events.put(("screenshot_reply", (
                result.get("response", "Screenshot analysis completed."),
                metadata.get("width"), metadata.get("height"),
            )))
        except Exception as exc:
            self.events.put(("error", f"Screenshot: {exc}"))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "connected":
                    self.session_id = str(value)
                    self.status.configure(text=f"Connected · Session {self.session_id[:8]}")
                elif kind == "backend_health":
                    if not self.session_id:
                        self.session_id = str(value)
                    self.backend_check_running = False
                    self.status.configure(text=f"Connected · Session {self.session_id[:8]}")
                elif kind == "backend_down":
                    self.backend_check_running = False
                    self.status.configure(text="AI backend unavailable · retrying automatically")
                elif kind == "reply":
                    self._append("GUPT", str(value))
                    self.busy = False
                    self.send_button.configure(state="normal")
                    self.screenshot_button.configure(state="normal")
                    self.status.configure(text=f"Connected · Session {self.session_id[:8]}")
                elif kind == "audio_reply":
                    self.recording = False
                    self.busy = False
                    transcript, response = value
                    if transcript:
                        self._append("You · microphone", transcript)
                    self._append("GUPT", response or "I could not generate a response.")
                    self.mic_button.configure(text="Start mic", state="normal")
                    self.status.configure(text=f"Connected · Session {self.session_id[:8]}")
                elif kind == "screenshot_reply":
                    response, width, height = value
                    self._append("GUPT · remote screenshot", f"Captured {width} × {height} pixels.\n\n{response}")
                    self.busy = False
                    self.send_button.configure(state="normal")
                    self.screenshot_button.configure(state="normal")
                    self.status.configure(text=f"Connected · Session {self.session_id[:8]}")
                elif kind == "error":
                    self.status.configure(text="Backend connection / request error")
                    self._append("GUPT", f"Error: {value}")
                    self.busy = False
                    self.recording = False
                    self.audio_stop.set()
                    self.send_button.configure(state="normal")
                    self.mic_button.configure(text="Start mic", state="normal")
                    self.screenshot_button.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)


def main() -> int:
    parser = argparse.ArgumentParser(description="GUPT embedded AI chat companion")
    parser.add_argument("--no-embedded-backend", action="store_true")
    parser.add_argument("--backend-only", action="store_true",
                        help="Run the local FastAPI backend without opening the desktop UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--parent-hwnd", default="")
    parser.add_argument("--panel-rect", default="")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    if args.backend_only:
        import uvicorn
        from gupt_ai.api import app

        config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="info")
        server = uvicorn.Server(config)
        app.state.uvicorn_server = server
        server.run()
        return 0

    parent_hwnd: int | None = None
    if args.parent_hwnd:
        try:
            parent_hwnd = int(args.parent_hwnd, 0)
        except ValueError:
            parser.error("--parent-hwnd must be a numeric HWND (decimal or 0x-prefixed hex)")

    root = tk.Tk()
    app = GuptChat(root, parent_hwnd)
    root.update_idletasks()
    if parent_hwnd and os.name == "nt":
        _embed_window(root.winfo_id(), parent_hwnd)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
