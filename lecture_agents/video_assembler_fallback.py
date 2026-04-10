from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def _ffprobe_duration_seconds(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    data = json.loads(proc.stdout)
    return float(data["format"]["duration"])


def assemble(slide_images_dir: Path, audio_dir: Path, output_mp4: Path) -> None:
    slide_images = sorted(slide_images_dir.glob("slide_*.png"))
    if not slide_images:
        raise FileNotFoundError(f"No slide images found in {slide_images_dir}")

    tmp_dir = output_mp4.parent / "_video_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    segment_paths: list[Path] = []
    for img in slide_images:
        stem = img.stem
        audio = audio_dir / f"{stem}.mp3"
        if not audio.exists():
            raise FileNotFoundError(f"Missing audio: {audio}")

        seg = tmp_dir / f"{stem}.mp4"
        segment_paths.append(seg)
        dur = _ffprobe_duration_seconds(audio)

        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(img),
            "-i",
            str(audio),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{dur:.3f}",
            "-shortest",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(seg),
        ]
        print(f"[ffmpeg] segment {stem} ({dur:.2f}s)")
        _run(cmd)

    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text("\n".join([f"file '{p.as_posix()}'" for p in segment_paths]) + "\n", encoding="utf-8")

    cmd_concat = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(output_mp4),
    ]
    print("[ffmpeg] concatenating segments...")
    _run(cmd_concat)
    print(f"[done] wrote {output_mp4}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide_images_dir", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--output_mp4", required=True)
    args = ap.parse_args(argv)

    assemble(
        slide_images_dir=Path(args.slide_images_dir),
        audio_dir=Path(args.audio_dir),
        output_mp4=Path(args.output_mp4),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
