"""One-off: synthesize a Chinese prayer with reverent/emotional tone via
gpt-4o-mini-tts, then run the viseme + render + compose pipeline against
that audio.

Generated artifacts:
  prototype/output/audio/prayer_zh.wav
  prototype/output/track2/viseme_frames.json     (overwritten)
  prototype/output/track2/frames/                (overwritten)
  prototype/output/track2/talking_head_v134_prayer.mp4
"""

from __future__ import annotations

import os
import subprocess
import sys
import wave
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "prototype" / "scripts"
OUT_DIR = ROOT / "prototype" / "output" / "track2"
AUDIO_DIR = ROOT / "prototype" / "output" / "audio"
PY = sys.executable
load_dotenv(ROOT / ".env")

PRAYER_ZH = (
    "主耶稣，我们感谢赞美你。\n"
    "\n"
    "主啊，谢谢你赐给我们新的一天，也谢谢你将我们带到你的面前。"
    "我们承认我们需要你，离了你，我们什么都不能作。\n"
    "\n"
    "主，求你充满我们的灵，更新我们的心思，"
    "使我们今天所说的话、所作的事，都能讨你的喜悦。"
    "保守我们住在你里面，享受你的同在，经历你作我们的生命、平安和力量。\n"
    "\n"
    "主啊，也记念你的召会和众圣徒。"
    "愿你继续建造你的身体，使我们在爱里配搭，在生命里长大，成为你荣耀的见证。\n"
    "\n"
    "主耶稣，我们把自己完全交托给你。"
    "愿你在我们身上得着更多地位，愿你的旨意得着成就。\n"
    "\n"
    "奉主耶稣基督宝贵的名祷告，阿们。"
)

# Prayer-tone TTS instructions: reverent, sincere, contemplative.
# gpt-4o-mini-tts handles Chinese well; the `verse` voice is a versatile
# male voice that responds to natural-language tone steering.
TTS_INSTRUCTIONS = (
    "用虔诚、真挚、安静、稍带感情的祷告口吻朗读。"
    "语速放慢，每个分句之间稍作停顿，让人能跟着默想。"
    "不要表演式或戏剧化；要像一个人在主面前安静地祷告。"
    "Read in a reverent, sincere, contemplative tone, as if praying quietly. "
    "Slow pace with soft pauses between clauses. No theatrical delivery."
)


def synthesize_prayer(text: str, out_path: Path) -> None:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    mp3_path = out_path.with_suffix(".mp3")
    print(f"  [tts] gpt-4o-mini-tts → {mp3_path.name}")
    with client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="verse",
        input=text,
        instructions=TTS_INSTRUCTIONS,
    ) as response:
        with open(mp3_path, "wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp3_path),
         "-ar", "16000", "-ac", "1", str(out_path)],
        check=True,
    )
    mp3_path.unlink()
    print(f"  [ok] {out_path}")


def run(label: str, cmd: list[str]) -> None:
    print(f"\n── {label} ──")
    print(f"$ {' '.join(str(c) for c in cmd)}")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"[err] {label} exit {rc}")


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing in .env")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    prayer_wav = AUDIO_DIR / "prayer_zh.wav"

    # 1. TTS.
    synthesize_prayer(PRAYER_ZH, prayer_wav)

    # CLI early so we can read flags here.
    import argparse as _ap
    p = _ap.ArgumentParser()
    p.add_argument("--out", default="talking_head_v134_prayer.mp4")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Render and compose only the first N frames "
                        "(for fast iteration).")
    p.add_argument("--no-dsd-helper", action="store_true",
                   help="Disable the DSD smile-replacement stage even if "
                        "a DSDHelper photo is present in --input-dir.")
    p.add_argument("--dsd-helper-name", default="DSDHelper.jpg",
                   help="Filename of the DSD retracted-teeth helper photo "
                        "inside --input-dir. The stage auto-runs if this "
                        "file exists.")
    cli_args = p.parse_args()

    input_dir = ROOT / "InputPicturesForPrototype - 2"

    # 2a. (optional) DSD smile-replacement stage.
    # Auto-runs if <input_dir>/<dsd_helper_name> exists and --no-dsd-helper
    # is not set. Produces a composite where the helper's retracted-teeth
    # photo is warped (uniform-scale affine via teeth-bbox alignment)
    # into the source mouth_showing_teeth.jpg coordinate frame, with
    # the source's face/lip/background preserved outside the teeth.
    # The composite is consumed by 15_build_mouth_meshes.py via
    # --teeth-photo-override; mouth_showing_teeth.jpg is NEVER modified.
    dsd_helper_path = input_dir / cli_args.dsd_helper_name
    teeth_override_path: Path | None = None
    if dsd_helper_path.exists() and not cli_args.no_dsd_helper:
        teeth_override_path = OUT_DIR / "lips_parted_dsd_replaced.jpg"
        run("dsd smile replace", [
            PY, str(SCRIPTS / "dsd_smile_replace.py"),
            "--input-dir", str(input_dir),
            "--dsd-helper", cli_args.dsd_helper_name,
            "--output", str(teeth_override_path),
            "--save-diag-crop",
        ])
    elif cli_args.no_dsd_helper:
        print(f"\n[dsd] disabled via --no-dsd-helper (helper file would be {dsd_helper_path})")
    else:
        print(f"\n[dsd] no helper at {dsd_helper_path} — using source teeth photo as-is")

    # 2b. Rebuild mouth meshes (picks up any changes to upper/lower
    #     teeth quad bounds, texture sampling, etc.). PREVIOUSLY THIS
    #     STEP WAS SKIPPED — which silently meant texture changes to
    #     the teeth quads never took effect.
    mouth_meshes_cmd = [
        PY, str(SCRIPTS / "15_build_mouth_meshes.py"),
        "--input-dir", str(input_dir),
    ]
    if teeth_override_path is not None:
        mouth_meshes_cmd += ["--teeth-photo-override", str(teeth_override_path)]
    run("mouth meshes", mouth_meshes_cmd)

    # 2b. Rebuild morph rig.
    run("morph rig", [
        PY, str(SCRIPTS / "12_morph_rig.py"),
        "--input-dir", str(input_dir),
    ])

    # 3. Viseme analysis on the prayer audio.
    run("viseme", [
        PY, str(SCRIPTS / "11_audio_viseme.py"),
        "--audio", str(prayer_wav),
    ])

    # 3. Parallel frame render.
    frames_dir = OUT_DIR / "frames"
    if frames_dir.exists():
        import shutil as _sh
        _sh.rmtree(frames_dir)
    render_cmd = [
        PY, str(SCRIPTS / "13_render_frames_parallel.py"),
        "--workers", "6",
    ]
    if cli_args.max_frames is not None:
        render_cmd += ["--max-frames", str(cli_args.max_frames)]
    run("render", render_cmd)

    # 4. Compose with the prayer audio.
    out_mp4 = OUT_DIR / cli_args.out
    compose_cmd = [
        PY, str(SCRIPTS / "14_compose_video.py"),
        "--audio", str(prayer_wav),
        "--out", str(out_mp4),
    ]
    # Audio doesn't need trimming: 14_compose_video.py invokes ffmpeg
    # with -shortest, which clamps to the shorter of (frames, audio).
    # With --max-frames=500 → 20 s of video → audio clamped to 20 s.
    run("compose", compose_cmd)
    print(f"\n[ok] {out_mp4}")


if __name__ == "__main__":
    main()
