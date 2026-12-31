#!/usr/bin/env python3
"""Measure the per-unit latency breakdown of the live MiniCPM-o duplex pipeline.

Runs the release `magnitude-duplex-serve` on the local Vulkan device with the
real LLM, audio encoder, TTS decoder and token2wav GGUFs, drives it with a
spoken prompt through the realtime WebSocket protocol, and reports the
`response.unit.committed` timings (`audio_ms`, `llm_ms`, `tts_ms`,
`token2wav_ms`, `total_ms`) per unit plus steady-state medians.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

try:
    import websockets
except ImportError:  # the rig's venv has no websockets; the host's system python does
    system = "/usr/bin/python3"
    if os.path.isfile(system) and os.path.realpath(sys.executable) != os.path.realpath(system):
        os.execv(system, [system, *sys.argv])
    raise

MODEL_ROOT = Path(
    "/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/huggingface/hub/"
    "models--openbmb--MiniCPM-o-5_5-gguf/snapshots/409762fc4236f3ed9b1e32bbcd68522a6ca4817f"
)
KCACHE = "/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/magnitude/kcache"
VULKAN = "vulkan:00000000-0300-0000-0000-000000000000"
PORT = 18085
URL = f"ws://127.0.0.1:{PORT}/v1/realtime?model=minicpm-o5-5-realtime"
FIRST_UNIT_SAMPLES = 16480
UNIT_SAMPLES = 16000


def speech_wav(path: Path) -> None:
    espeak = shutil.which("espeak-ng")
    ffmpeg = shutil.which("ffmpeg")
    if espeak and ffmpeg:
        raw = path.with_suffix(".raw.wav")
        subprocess.run(
            [espeak, "-w", str(raw), "Hello robot friend, please tell me a short joke"],
            check=True,
        )
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-ar", "16000", "-ac", "1", str(path)],
            check=True,
        )
        raw.unlink(missing_ok=True)
        return
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack("<16000h", *([0] * 16000)))


def load_wav(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if channels != 1 or rate != 16000:
        raise SystemExit(f"expected 16 kHz mono WAV, got {rate} Hz / {channels} channels")
    if width == 2:
        data = struct.unpack(f"<{len(frames) // 2}h", frames)
        return [value / 32768.0 for value in data]
    if width == 4:
        data = struct.unpack(f"<{len(frames) // 4}i", frames)
        return [value / 2147483648.0 for value in data]
    raise SystemExit(f"unsupported WAV sample width {width}")


def split_units(samples: list[float], extra_silence: int) -> list[list[float]]:
    units = []
    cursor = 0
    want = FIRST_UNIT_SAMPLES
    while cursor < len(samples):
        chunk = samples[cursor : cursor + want]
        if len(chunk) < want:
            chunk = chunk + [0.0] * (want - len(chunk))
        units.append(chunk)
        cursor += want
        want = UNIT_SAMPLES
    if not units:
        units.append([0.0] * FIRST_UNIT_SAMPLES)
    for _ in range(extra_silence):
        units.append([0.0] * UNIT_SAMPLES)
    return units


def encode_pcm(samples: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(samples)}f", *samples)).decode()


def decode_pcm(text: str) -> list[float]:
    raw = base64.b64decode(text)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def write_wav(path: Path, samples: list[float], rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        pcm = [max(-32768, min(32767, int(round(sample * 32767.0)))) for sample in samples]
        handle.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


async def run_client(wav: Path, extra_silence: int, out: Path) -> tuple[list[dict], list[float], float]:
    units = split_units(load_wav(wav), extra_silence)
    committed = []
    output_audio: list[float] = []
    started = time.monotonic()
    async with websockets.connect(
        URL, subprotocols=["map.realtime"], max_size=None, ping_interval=None, ping_timeout=None
    ) as ws:
        first = json.loads(await ws.recv())
        assert first["type"] == "session.queue_done", first
        await ws.send(
            json.dumps(
                {
                    "type": "session.init",
                    "payload": {
                        "fc_duplex": True,
                        "generate_audio": True,
                        "system_prompt": "You are a friendly voice assistant. Keep replies short and natural, and speak them aloud.",
                        "tools": [],
                        "max_spoken_tokens": 24,
                    },
                }
            )
        )
        created = json.loads(await ws.recv())
        if created.get("type") != "session.created":
            raise SystemExit(f"session init failed: {created}")
        for index, unit in enumerate(units):
            await ws.send(
                json.dumps(
                    {
                        "type": "input.append",
                        "input": {"input_id": f"u{index}", "audio_base64": encode_pcm(unit)},
                    }
                )
            )
            while True:
                event = json.loads(await ws.recv())
                kind = event.get("type")
                if kind == "error":
                    raise SystemExit(f"server error: {event}")
                if kind == "response.output.delta" and event.get("kind") == "audio":
                    output_audio.extend(decode_pcm(event["audio"]))
                if kind == "response.unit.committed":
                    timings = dict(event.get("timings", {}))
                    timings["unit"] = event.get("unit", index)
                    timings["audio_samples"] = event.get("audio_samples", 0)
                    timings["audio_tokens"] = event.get("audio_tokens", 0)
                    timings["decision"] = event.get("decision")
                    timings["text"] = event.get("text")
                    timings["wall_ms"] = (time.monotonic() - started) * 1000.0
                    committed.append(timings)
                    break
        await ws.send(json.dumps({"type": "session.close"}))
        try:
            await asyncio.wait_for(ws.recv(), timeout=5)
        except Exception:
            pass
    wall = time.monotonic() - started
    if output_audio:
        write_wav(out, output_audio)
    return committed, output_audio, wall


def main() -> int:
    target = Path(os.environ["MRIG_TARGET"])
    src = Path(os.environ["MRIG_SRC"])
    run_dir = Path(os.environ["MRIG_RUN"])
    binary = target / "release" / "magnitude-duplex-serve"
    if not binary.is_file():
        print(f"missing release server binary: {binary}", file=sys.stderr)
        return 2
    wav = run_dir / "prompt.wav"
    speech_wav(wav)
    log_path = run_dir / "server.log"
    env = dict(os.environ)
    env.update(
        MINICPM_O_MODEL=str(MODEL_ROOT / "MiniCPM-o-5_5-Q4_K_M.gguf"),
        MINICPM_O_AUDIO=str(MODEL_ROOT / "audio" / "MiniCPM-o-5_5-audio-F16.gguf"),
        MINICPM_O_TTS=str(MODEL_ROOT / "tts" / "MiniCPM-o-5_5-tts-F16.gguf"),
        MINICPM_O_TOKEN2WAV_DIR=str(MODEL_ROOT / "token2wav-gguf"),
        MINICPM_O_DEVICE=os.environ.get("MINICPM_O_DEVICE", VULKAN),
        MINICPM_O_KERNEL_CACHE=os.environ.get("MINICPM_O_KERNEL_CACHE", KCACHE),
        MINICPM_O_CONTEXT="4096",
    )
    log = log_path.open("w")
    server = subprocess.Popen(
        [str(binary), "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=src,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            if server.poll() is not None:
                print(f"server exited early with {server.returncode}", file=sys.stderr)
                return 2
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                print("server did not become healthy", file=sys.stderr)
                return 2
            time.sleep(0.2)
        extra_units = int(os.environ.get("DUPLEX_EXTRA_UNITS", "6"))
        committed, audio, wall = asyncio.run(
            run_client(wav, extra_units, run_dir / "reply.wav")
        )
        print(f"session wall {wall:.1f}s, reply {len(audio)} samples")
        if not committed:
            return 1
        print(
            f"  {'unit':>4} {'audio':>8} {'llm':>8} {'tts':>8} {'tok2wav':>9}"
            f" {'enc':>7} {'flow':>7} {'hift':>7} {'total':>9} {'samples':>8}"
        )
        for t in committed:
            print(
                f"  {t['unit']:>4} {t.get('audio_ms', 0):>8.0f} {t.get('llm_ms', 0):>8.0f}"
                f" {t.get('tts_ms', 0):>8.0f} {t.get('token2wav_ms', 0):>9.0f}"
                f" {t.get('t2w_encoder_ms', 0):>7.0f} {t.get('t2w_flow_ms', 0):>7.0f}"
                f" {t.get('t2w_hift_ms', 0):>7.0f} {t.get('total_ms', 0):>9.0f}"
                f" {t.get('audio_samples', 0):>8}"
            )
        keys = (
            "audio_ms",
            "llm_ms",
            "tts_ms",
            "token2wav_ms",
            "t2w_encoder_ms",
            "t2w_flow_ms",
            "t2w_hift_ms",
            "total_ms",
        )

        def summary(label: str, rows: list[dict]) -> None:
            if not rows:
                return
            parts = []
            for key in keys:
                values = [row.get(key, 0.0) for row in rows]
                parts.append(f"{key.removesuffix('_ms')}={statistics.median(values):.0f}ms")
            print(f"  {label} (n={len(rows)}): " + " ".join(parts))

        speaking = [row for row in committed if row.get("tts_ms", 0) > 0]
        summary("all units", committed)
        summary("speak first(cold)", speaking[:1])
        summary("speak steady", speaking[1:])
        return 0
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=10)
        except Exception:
            server.kill()
        log.close()
        if log_path.is_file():
            for line in log_path.read_text().splitlines()[-5:]:
                print(f"server: {line}")


if __name__ == "__main__":
    raise SystemExit(main())
