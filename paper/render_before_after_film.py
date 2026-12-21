#!/usr/bin/env python3
"""Render the 72-second 1920x1080 Before/After Side-by-Side Three.js Explainer Film (v2).

Serves local `three` ES modules via an ephemeral localhost HTTP server, renders
deterministic frames via `window.renderFrame(t)` in resumable parallel chunks,
synthesizes a beat-synced 72s 48 kHz minimalist stereo score, and muxes into
a streaming `+faststart` 1080p H.264 MP4.
"""

from __future__ import annotations

import argparse
import base64
import http.server
import math
import multiprocessing as mp
import socketserver
import subprocess
import threading
import time
import wave
from pathlib import Path


DURATION_S = 86.0
FPS = 24
WIDTH = 1920
HEIGHT = 1080
THREE_ROOT = Path("/tmp/three_pkg/node_modules/three")


def start_local_server(paper_dir: Path) -> tuple[socketserver.TCPServer, int]:
    paper_root = paper_dir.resolve()
    three_root = THREE_ROOT.resolve()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            clean = path.split("?", 1)[0].split("#", 1)[0]
            if clean.startswith("/three/"):
                return str(three_root / clean[len("/three/"):])
            if clean.startswith("/paper/"):
                return str(paper_root / clean[len("/paper/"):])
            return str(paper_root / clean.lstrip("/"))

        def log_message(self, format: str, *args: object) -> None:
            pass

    class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ReusableTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def synthesize_score_72s(wav_path: Path, duration_s: float = DURATION_S, sr: int = 48000) -> None:
    """Synthesize an 86s 48 kHz stereo minimalist felt-piano / analog score synced to all 8 acts."""
    import numpy as np

    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    def env_smooth(t0: float, t1: float, a: float = 0.85, r: float = 1.1) -> np.ndarray:
        up = np.clip((t - t0) / max(a, 1e-4), 0.0, 1.0)
        dn = np.clip((t1 - t) / max(r, 1e-4), 0.0, 1.0)
        return (up * up * (3.0 - 2.0 * up)) * (dn * dn * (3.0 - 2.0 * dn))

    def add_strings(t0: float, t1: float, freqs: list[float], amp: float = 0.16) -> None:
        e = env_smooth(t0, t1, a=1.2, r=1.4)
        mask = e > 1e-5
        tm, em = t[mask], e[mask]
        sl = np.zeros_like(tm)
        sr_a = np.zeros_like(tm)
        breath = 0.62 + 0.38 * np.sin(2.0 * math.pi * 0.11 * (tm - t0))
        for idx, f in enumerate(freqs):
            ph = idx * 0.85
            det = 0.0026
            sl += np.sin(2.0 * math.pi * f * (1 - det) * tm + ph) + 0.22 * breath * np.sin(4.0 * math.pi * f * tm)
            sr_a += np.sin(2.0 * math.pi * f * (1 + det) * tm + ph + 0.4) + 0.22 * breath * np.sin(4.0 * math.pi * f * tm + 0.25)
        sc = amp / max(1.0, math.sqrt(len(freqs)))
        left[mask] += sl * em * sc
        right[mask] += sr_a * em * sc

    def add_felt(t0: float, freq: float, dur: float = 2.6, amp: float = 0.10, pan: float = 0.0) -> None:
        mask = (t >= t0) & (t < t0 + dur)
        dt = t[mask] - t0
        att = np.clip(dt / 0.018, 0.0, 1.0)
        dec = np.exp(-dt * (2.6 / dur))
        sig = (
            np.sin(2.0 * math.pi * freq * dt)
            + 0.26 * np.exp(-dt * 4.2) * np.sin(4.0 * math.pi * freq * dt)
            + 0.07 * np.exp(-dt * 9.0) * np.sin(6.0 * math.pi * freq * dt)
        ) * att * dec * amp
        left[mask] += sig * math.sqrt(0.5 * (1.0 - pan))
        right[mask] += sig * math.sqrt(0.5 * (1.0 + pan))

    def add_sub(t0: float, f0: float = 135.0, f1: float = 32.0, dur: float = 1.6, amp: float = 0.44) -> None:
        mask = (t >= t0) & (t < t0 + dur)
        dt = t[mask] - t0
        fi = f1 + (f0 - f1) * np.exp(-dt * 8.0)
        ph = 2.0 * math.pi * np.cumsum(fi) / sr
        e = np.exp(-dt * 2.7) * np.clip(dt / 0.005, 0.0, 1.0)
        rng_a = np.random.default_rng(int(t0 * 1000))
        click = rng_a.normal(0.0, 1.0, size=dt.shape) * np.exp(-dt * 60.0) * 0.20
        sig = (np.sin(ph) + click) * e * amp
        left[mask] += sig
        right[mask] += sig

    # Act 00 (0 - 8s): Quiet D minor felt opening
    add_strings(0.0, 8.2, [73.42, 146.83, 220.00, 329.63], amp=0.14)
    for i, f in enumerate([293.66, 349.23, 440.00, 523.25]):
        add_felt(0.7 + i * 1.55, f, dur=2.8, amp=0.088, pan=(i - 1.5) * 0.24)

    # Act 01 (8 - 23s): Principal Bundle M = S^{S-1}(2) x R^f — Monumental A minor 9 -> D maj9 bloom
    add_sub(8.0, f0=92.0, f1=34.0, dur=1.5, amp=0.28)
    add_strings(7.9, 15.8, [55.00, 110.00, 164.81, 220.00, 261.63, 329.63], amp=0.18)
    add_strings(15.2, 23.3, [73.42, 146.83, 220.00, 277.18, 329.63, 440.00], amp=0.19)
    for i, f in enumerate([440.00, 523.25, 659.25, 587.33, 739.99, 880.00, 659.25, 587.33]):
        add_felt(8.6 + i * 1.68, f, dur=2.6, amp=0.072, pan=math.sin(i * 0.85) * 0.36)

    # Act 02 (23 - 34.5s): Split Curved Topology (F maj9 luminous bloom)
    add_sub(23.0, f0=86.0, f1=36.0, dur=1.3, amp=0.25)
    add_strings(22.9, 34.8, [87.31, 174.61, 261.63, 329.63, 392.00, 440.00], amp=0.19)
    for i, f in enumerate([440.00, 523.25, 659.25, 783.99, 659.25, 523.25]):
        add_felt(23.9 + i * 1.65, f, dur=2.5, amp=0.075, pan=math.sin(i * 1.0) * 0.42)

    # Act 03 (34.5 - 46s): Split Causal Subspace Prism + Additive Bayes (G minor 9 crystalline clarity)
    add_sub(34.5, f0=98.0, f1=38.0, dur=1.1, amp=0.24)
    add_strings(34.4, 46.3, [98.00, 196.00, 293.66, 349.23, 440.00], amp=0.18)
    for i, f in enumerate([587.33, 698.46, 880.00, 1046.50, 880.00, 698.46]):
        add_felt(35.5 + i * 1.65, f, dur=2.2, amp=0.074, pan=math.cos(i) * 0.42)

    # Act 04 (46 - 57.5s): Split 9,000 -> 4-8 Fiber Arcs + Procrustes (C maj9)
    add_sub(46.0, f0=92.0, f1=36.0, dur=1.2, amp=0.26)
    add_strings(45.9, 57.8, [65.41, 130.81, 196.00, 246.94, 293.66, 329.63], amp=0.20)
    for i, f in enumerate([523.25, 659.25, 783.99, 987.77, 1318.51, 987.77]):
        add_felt(46.8 + i * 1.65, f, dur=2.5, amp=0.082, pan=(i - 2.5) * 0.22)

    # Act 05 (57.5 - 69s): Blast Door Slam (58.7s) -> <0.15ms Surgery Detonation (59.7s)!
    add_sub(58.70, f0=165.0, f1=28.0, dur=1.8, amp=0.52)
    add_strings(57.5, 59.9, [55.00, 110.00, 164.81, 207.65], amp=0.17)
    add_sub(59.70, f0=125.0, f1=34.0, dur=1.7, amp=0.40)
    for j, f in enumerate([880.00, 1108.73, 1318.51, 1760.00]):
        add_felt(59.72 + j * 0.06, f, dur=2.6, amp=0.092, pan=(j - 1.5) * 0.35)
    add_strings(59.7, 69.3, [73.42, 146.83, 220.00, 277.18, 329.63, 440.00], amp=0.22)

    # Act 06 (69 - 80s): Authoritative Benchmark Revelation (Bb maj9 -> C maj9)
    add_strings(69.0, 74.8, [58.27, 116.54, 174.61, 220.00, 293.66], amp=0.19)
    add_strings(74.2, 80.2, [65.41, 130.81, 196.00, 246.94, 329.63], amp=0.20)
    for i, f in enumerate([440.00, 523.25, 587.33, 659.25, 783.99, 880.00]):
        add_felt(69.8 + i * 1.55, f, dur=2.6, amp=0.070, pan=math.sin(i * 0.9) * 0.35)

    # Act 07 (80 - 86s): Monumental D maj9 Closing Resolution
    add_strings(79.9, 85.6, [73.42, 146.83, 220.00, 277.18, 329.63, 369.99, 440.00], amp=0.24)
    for j, f in enumerate([587.33, 739.99, 880.00, 1108.73]):
        add_felt(80.4 + j * 0.45, f, dur=3.8, amp=0.088, pan=(j - 1.5) * 0.25)

    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    left = np.tanh((left / peak) * 1.12) * 0.85
    right = np.tanh((right / peak) * 1.12) * 0.85
    fade_out = np.clip((duration_s - t) / 1.4, 0.0, 1.0)
    left *= fade_out
    right *= fade_out

    stereo = np.stack([left, right], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"[audio] Synthesized {duration_s:.1f}s 48kHz stereo score -> {wav_path} ({wav_path.stat().st_size/1e6:.2f} MB)")


def _render_chunk(args_tuple: tuple[int, int, int, str, str]) -> tuple[int, str, float]:
    worker_id, f_start, f_end, page_url, chunk_mp4 = args_tuple
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p",
        chunk_mp4,
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert ff.stdin is not None

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=[
                "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist",
            ],
        )
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page.goto(page_url, wait_until="load")
        page.wait_for_function("() => window.__threeReady === true", timeout=30000)
        page.evaluate(f"""() => {{
            window._comp = document.createElement('canvas');
            window._comp.width = {WIDTH}; window._comp.height = {HEIGHT};
            window._cctx = window._comp.getContext('2d');
            window._cctx.imageSmoothingEnabled = true;
            window._cctx.imageSmoothingQuality = 'high';
            window.grabFrame = (t) => {{
                window.renderFrame(t);
                window._cctx.drawImage(document.getElementById('gl'), 0, 0, {WIDTH}, {HEIGHT});
                window._cctx.drawImage(document.getElementById('hud'), 0, 0, {WIDTH}, {HEIGHT});
                return window._comp.toDataURL('image/jpeg', 0.93).slice(23);
            }};
        }}""")
        total = f_end - f_start
        for idx, fi in enumerate(range(f_start, f_end)):
            t_sec = fi / float(FPS)
            b64 = page.evaluate("t => window.grabFrame(t)", t_sec)
            ff.stdin.write(base64.b64decode(b64))
            if (idx + 1) % 64 == 0 or (idx + 1) == total:
                el = time.perf_counter() - t0
                print(f"  [worker {worker_id}] {idx+1:4d}/{total} frames ({(idx+1)/max(el,1e-3):4.1f} fps, {el:5.1f}s)", flush=True)
        browser.close()

    ff.stdin.close()
    rc = ff.wait()
    assert rc == 0, f"ffmpeg chunk {worker_id} failed with rc={rc}"
    return worker_id, chunk_mp4, time.perf_counter() - t0


def render_preview(paper_dir: Path, out_dir: Path) -> None:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    srv, port = start_local_server(paper_dir)
    url = f"http://127.0.0.1:{port}/paper/threejs_before_after.html"
    times = [3.6, 15.5, 28.5, 40.0, 51.5, 59.0, 62.5, 74.5, 83.0]
    t0 = time.perf_counter()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=[
                    "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                    "--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
            page.on("pageerror", lambda e: print("PAGEERROR:", e, flush=True))
            page.on("console", lambda m: print("CONSOLE:", m.type, m.text, flush=True) if m.type == "error" else None)
            page.goto(url, wait_until="load")
            page.wait_for_function("() => window.__threeReady === true", timeout=30000)
            for i, ts in enumerate(times):
                tf = time.perf_counter()
                page.evaluate("t => window.renderFrame(t)", ts)
                out_png = out_dir / f"ba_{i:02d}_t{ts:04.1f}s.png"
                page.screenshot(path=str(out_png), type="png")
                print(f"[preview] t={ts:4.1f}s -> {out_png.name} ({(time.perf_counter()-tf)*1000:.0f} ms)", flush=True)
            browser.close()
    finally:
        srv.shutdown()
    print(f"[preview] Rendered {len(times)} keyframes in {time.perf_counter()-t0:.1f}s")


def render_full(paper_dir: Path, out_mp4: Path, workers: int = 2, num_chunks: int = 6, only_chunks: list[int] | None = None) -> None:
    t0 = time.perf_counter()
    tmp_dir = Path("/tmp/sphere_intact_ba_build")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    wav_path = tmp_dir / "ba_score_72s.wav"
    if not wav_path.exists():
        try:
            synthesize_score_72s(wav_path)
        except ModuleNotFoundError:
            subprocess.check_call(["/tmp/venv_crown_test/bin/python", __file__, "--mode", "audio", "--out", str(wav_path)])

    srv, port = start_local_server(paper_dir)
    url = f"http://127.0.0.1:{port}/paper/threejs_before_after.html"
    try:
        n_frames = int(round(DURATION_S * FPS))
        chunk_size = math.ceil(n_frames / num_chunks)
        all_chunks: list[tuple[int, str]] = []
        todo = []
        for c in range(num_chunks):
            f0 = c * chunk_size
            f1 = min(n_frames, (c + 1) * chunk_size)
            if f0 >= f1:
                continue
            c_mp4 = tmp_dir / f"chunk_{c}.mp4"
            all_chunks.append((c, str(c_mp4)))
            if only_chunks is not None and c not in only_chunks:
                continue
            if c_mp4.exists() and c_mp4.stat().st_size > 10_000:
                print(f"  [chunk {c}] cached ({c_mp4.stat().st_size/1e6:.2f} MB), skipping.", flush=True)
                continue
            todo.append((c, f0, f1, url, str(c_mp4)))

        if todo:
            print(f"[render] Rendering {len(todo)}/{num_chunks} chunks ({n_frames} frames @ {FPS}fps) with {workers} workers...", flush=True)
            with mp.Pool(processes=min(workers, len(todo))) as pool:
                for cid, _, dt in pool.map(_render_chunk, todo):
                    print(f"  [chunk {cid}] finished in {dt:.1f}s", flush=True)
    finally:
        srv.shutdown()

    missing = [c for c, p in all_chunks if not Path(p).exists() or Path(p).stat().st_size < 10_000]
    if missing:
        print(f"[render] Partial batch done in {time.perf_counter()-t0:.1f}s; remaining chunks: {missing}", flush=True)
        return

    concat_txt = tmp_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for _, p in all_chunks) + "\n")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ])
    print(f"[DONE] Encoded {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preview", "full", "audio"], default="preview")
    ap.add_argument("--paper-dir", type=str, default="paper")
    ap.add_argument("--out", type=str, default="docs/doom-jepa/film_v2.mp4")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--num-chunks", type=int, default=6)
    ap.add_argument("--only-chunks", type=str, default="")
    args = ap.parse_args()

    if args.mode == "audio":
        synthesize_score_72s(Path(args.out))
    elif args.mode == "preview":
        render_preview(Path(args.paper_dir), Path("/tmp/ba_preview"))
    else:
        only = [int(x) for x in args.only_chunks.split(",") if x.strip()] if args.only_chunks.strip() else None
        render_full(Path(args.paper_dir), Path(args.out), workers=args.workers, num_chunks=args.num_chunks, only_chunks=only)


if __name__ == "__main__":
    main()
