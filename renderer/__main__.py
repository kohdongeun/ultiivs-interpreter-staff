"""Command-line entry point for the avatar renderer.

Examples (run from the repository root):

  # Render the greeting samples to an MP4 to check the animation
  python -m renderer render --character female --output out/female_demo.mp4

  # Broadcast to the OBS Virtual Camera and play the given audio files
  python -m renderer live --character male --audio assets/samples/male_ko.mp3

  # Live consecutive interpretation: each line typed on stdin is sent to the
  # backend, and the interpreted speech is spoken by the avatar on the camera
  python -m renderer live --character female --backend http://localhost:8000 \\
      --source ko --target id --domain trade
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import urllib.request
from pathlib import Path

from .avatars import AVATARS, ROOT

SAMPLES = ROOT / "assets" / "samples"


def sample_clips(character: str) -> list[tuple[bytes, str, str]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from generate_voice_samples import SAMPLES as TEXTS  # noqa: E402

    clips = []
    for lang in ("ko", "id", "en"):
        path = SAMPLES / f"{character}_{lang}.mp3"
        if path.exists():
            clips.append((path.read_bytes(), TEXTS[character][lang], lang))
    if not clips:
        raise SystemExit(f"No samples in {SAMPLES}; run scripts/generate_voice_samples.py first.")
    return clips


def cmd_render(args: argparse.Namespace) -> None:
    from .engine import render_to_file

    if args.audio:
        clips = [(Path(a).read_bytes(), args.subtitle or "", args.language or "") for a in args.audio]
    else:
        clips = sample_clips(args.character)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    seconds = render_to_file(args.character, clips, args.output, font_path=args.font)
    print(f"Wrote {args.output} ({seconds:.1f}s)")


def interpret_loop(engine, args: argparse.Namespace) -> None:
    url = args.backend.rstrip("/") + "/api/interpret"
    session_id = None
    try:
        req = urllib.request.Request(
            args.backend.rstrip("/") + "/api/sessions",
            data=json.dumps({"domain": args.domain}).encode(),
            headers={"content-type": "application/json"},
        )
        session_id = json.load(urllib.request.urlopen(req))["session_id"]
    except Exception as exc:
        print(f"Could not open a session ({exc}); interpreting without context.")
    print(f"Type {args.source} utterances, one per line (Ctrl-D to quit).")
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        body = {
            "text": text, "source_lang": args.source, "target_lang": args.target,
            "domain": args.domain, "character": args.character, "session_id": session_id,
        }
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}
        )
        try:
            result = json.load(urllib.request.urlopen(req, timeout=120))
        except Exception as exc:
            print(f"  interpretation failed: {exc}")
            continue
        print(f"  -> {result['translation']}")
        if "audio_mp3_base64" in result:
            engine.speak(base64.b64decode(result["audio_mp3_base64"]), result["translation"], args.target)
            engine.wait_until_idle()
        else:
            print(f"  (no audio: {result.get('audio_error', 'unknown error')})")
    engine.stop()


def cmd_live(args: argparse.Namespace) -> None:
    from .engine import AvatarEngine, VirtualCameraSink

    sinks = [VirtualCameraSink(device=args.device)]
    engine = AvatarEngine(args.character, sinks, play_audio=not args.mute, font_path=args.font)
    for audio in args.audio or []:
        engine.speak(Path(audio).read_bytes(), args.subtitle or "", args.language or "")
    if args.backend:
        threading.Thread(target=interpret_loop, args=(engine, args), daemon=True).start()
    print("Broadcasting. Press Ctrl-C to stop.")
    try:
        engine.run()
    except KeyboardInterrupt:
        engine.stop()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m renderer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--character", choices=sorted(AVATARS), default="female")
    common.add_argument("--audio", nargs="*", help="MP3 files to speak")
    common.add_argument("--subtitle", help="Subtitle shown while --audio plays")
    common.add_argument("--language", choices=["ko", "id", "en"], help="Language label for --audio")
    common.add_argument("--font", help="TTF/TTC font with Korean glyphs")

    render = sub.add_parser("render", parents=[common], help="Render to an MP4 file")
    render.add_argument("--output", default="out/avatar_demo.mp4")
    render.set_defaults(func=cmd_render)

    live = sub.add_parser("live", parents=[common], help="Broadcast to the OBS Virtual Camera")
    live.add_argument("--device", help="Virtual camera device (default: OBS Virtual Camera)")
    live.add_argument("--mute", action="store_true", help="Do not play audio locally")
    live.add_argument("--backend", help="Interpreter backend URL, e.g. http://localhost:8000")
    live.add_argument("--source", choices=["ko", "id", "en"], default="ko")
    live.add_argument("--target", choices=["ko", "id", "en"], default="id")
    live.add_argument("--domain", choices=["it", "ai", "trade", "concert"], default="it")
    live.set_defaults(func=cmd_live)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
