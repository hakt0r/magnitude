#!/usr/bin/env python3
import argparse
import asyncio
import base64
import json
import struct
import time
import wave

import websockets

FIRST_UNIT_SAMPLES = 16480
UNIT_SAMPLES = 16000

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


def load_wav(path):
    with wave.open(path, "rb") as handle:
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


def split_units(samples):
    units = []
    cursor = 0
    want = FIRST_UNIT_SAMPLES
    while cursor < len(samples):
        chunk = samples[cursor:cursor + want]
        if len(chunk) < want:
            chunk = chunk + [0.0] * (want - len(chunk))
        units.append(chunk)
        cursor += want
        want = UNIT_SAMPLES
    if not units:
        units.append([0.0] * FIRST_UNIT_SAMPLES)
    return units


def encode_pcm(samples):
    return base64.b64encode(struct.pack(f"<{len(samples)}f", *samples)).decode()


def decode_pcm(text):
    raw = base64.b64decode(text)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def write_wav(path, samples, rate=24000):
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        pcm = [max(-32768, min(32767, int(round(sample * 32767.0)))) for sample in samples]
        handle.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


async def run(args):
    samples = load_wav(args.audio)
    units = split_units(samples)
    print(f"input: {len(samples)} samples -> {len(units)} audio units", flush=True)

    async with websockets.connect(
        args.url, subprotocols=["map.realtime"], max_size=None, ping_interval=None, ping_timeout=None
    ) as ws:
        first = json.loads(await ws.recv())
        print(f"event: {first['type']}", flush=True)
        init = {
            "type": "session.init",
            "payload": {
                "fc_duplex": True,
                "generate_audio": args.generate_audio,
                "system_prompt": "You are a helpful duplex voice assistant. Keep replies short and spoken-friendly.",
                "tools": TOOLS,
                "max_spoken_tokens": 24,
            },
        }
        await ws.send(json.dumps(init))
        created = json.loads(await ws.recv())
        print(f"event: {json.dumps(created, ensure_ascii=False)}", flush=True)
        if created.get("type") != "session.created":
            return

        output_audio = []
        tool_results_sent = 0
        all_units = [(f"u{i}", unit) for i, unit in enumerate(units)]
        for index in range(args.extra_silence_units):
            all_units.append((f"silence{index}", [0.0] * UNIT_SAMPLES))

        for input_id, unit in all_units:
            started = time.monotonic()
            message = {
                "type": "input.append",
                "input": {
                    "input_id": input_id,
                    "audio_base64": encode_pcm(unit),
                },
            }
            await ws.send(json.dumps(message))
            events = []
            while True:
                event = json.loads(await ws.recv())
                events.append(event)
                kind = event.get("type")
                if kind == "response.tool_call.done":
                    print(
                        f"  tool_call.done id={event.get('tool_call_id')} name={event.get('name')} "
                        f"args={json.dumps(event.get('arguments'))} error={event.get('error')}",
                        flush=True,
                    )
                    if tool_results_sent < 4:
                        tool_results_sent += 1
                        result = {
                            "type": "input.tool_result",
                            "tool_call_id": event.get("tool_call_id"),
                            "content": {"weather": "Sunny, 24C", "city": "Berlin"},
                        }
                        await ws.send(json.dumps(result))
                        print(f"  sent input.tool_result for {event.get('tool_call_id')}", flush=True)
                elif kind == "response.output.delta" and event.get("kind") == "audio":
                    output_audio.extend(decode_pcm(event["audio"]))
                elif kind == "response.think.delta":
                    print(f"  think: {event.get('text')!r}", flush=True)
                elif kind == "response.unit.committed":
                    break
                elif kind == "error":
                    print(f"  error: {json.dumps(event)}", flush=True)
                    return
            wall_ms = (time.monotonic() - started) * 1000.0
            committed = events[-1]
            reported_types = [event.get("type") for event in events]
            print(
                f"unit {committed.get('unit')} [{input_id}] wall={wall_ms:.1f}ms "
                f"decision={committed.get('decision')} listen={committed.get('is_listen')} "
                f"speaking={committed.get('speaking')} p_speak={committed.get('p_speak')} "
                f"text={committed.get('text')!r} spoken_term={committed.get('spoken_terminator')} "
                f"ns_term={committed.get('terminator')} "
                f"tools={json.dumps(committed.get('tool_calls'))} "
                f"audio_samples={committed.get('audio_samples')} audio_tokens={committed.get('audio_tokens')} "
                f"timings={json.dumps(committed.get('timings'))}",
                flush=True,
            )
            print(f"  events: {reported_types}", flush=True)

        if args.out and output_audio:
            write_wav(args.out, output_audio)
            print(f"wrote {len(output_audio)} output samples to {args.out}", flush=True)

        await ws.send(json.dumps({"type": "session.close"}))
        while True:
            event = json.loads(await ws.recv())
            print(f"event: {json.dumps(event)}", flush=True)
            if event.get("type") == "session.closed":
                break


def main():
    parser = argparse.ArgumentParser(
        description="Drive one MiniCPM-o duplex realtime session over WebSocket."
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8080/v1/realtime?model=minicpm-o5-5-realtime")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--extra-silence-units", type=int, default=3)
    parser.add_argument("--generate-audio", action="store_true", default=True)
    parser.add_argument("--no-generate-audio", dest="generate_audio", action="store_false")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
