"""Make the voice clips the live monitor plays ("Please wear your helmet" and so on).

Two ways, both writing 16 kHz mono WAV files to voice_clips/<language>/<clip>.wav:

1. Text to speech with Microsoft's free neural voices (needs internet once, then works offline):

       pip install edge-tts
       python scripts/make_voice_clips.py

2. Your own recordings, e.g. a Gujarati speaker reading the sentences into a phone. Name each file
   after its clip and put it in a folder per language (any format ffmpeg reads: m4a, mp3, wav...):

       my_recordings/gu/helmet.m4a, my_recordings/gu/vest.m4a, ... my_recordings/en/clear.m4a
       python scripts/make_voice_clips.py --from-recordings my_recordings

   A file you didn't record keeps the clip already there (or is made by text to speech if you
   leave out --from-recordings on a second run).

    python scripts/make_voice_clips.py --list      # the sentences each clip must say
    python scripts/make_voice_clips.py --lang gu   # only Gujarati

Have a native speaker listen to the Gujarati and Hindi clips before the event.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe_detection.voice import CLIPS, LANGUAGES, PHRASES  # noqa: E402

VOICES = {"gu": "gu-IN-DhwaniNeural", "hi": "hi-IN-SwaraNeural", "en": "en-IN-NeerjaNeural"}
RATE = 16000  # Hz; plenty for speech


def to_wav(src: Path, dst: Path) -> None:
    """Convert any audio file to 16 kHz mono 16-bit WAV, with PyAV (in requirements.txt) or ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        import av  # noqa: F401
    except ImportError:
        av = None
    if av is not None:
        try:
            _to_wav_av(src, dst)
            return
        except Exception as e:  # noqa: BLE001 - try ffmpeg instead
            if not shutil.which("ffmpeg"):
                raise SystemExit(f"Could not convert {src}: {e}")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(RATE),
                        "-sample_fmt", "s16", str(dst)], check=True)
    else:
        raise SystemExit("Need PyAV (pip install av) or ffmpeg to convert audio")


def _to_wav_av(src: Path, dst: Path) -> None:
    import av

    pcm = bytearray()
    with av.open(str(src)) as f:
        stream = f.streams.audio[0]
        res = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in f.decode(stream):
            for out in res.resample(frame):
                pcm += out.to_ndarray().astype("<i2").tobytes()
        for out in res.resample(None):
            pcm += out.to_ndarray().astype("<i2").tobytes()
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(pcm))


async def _speak(text: str, voice: str, out: Path) -> None:
    import edge_tts

    await edge_tts.Communicate(text, voice, rate="-5%").save(str(out))


def synthesise(langs: list[str], out_dir: Path, force: bool) -> int:
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("Text to speech needs edge-tts: pip install edge-tts", file=sys.stderr)
        return 2
    made = 0
    with tempfile.TemporaryDirectory() as tmp:
        for lang in langs:
            for clip in CLIPS:
                dst = out_dir / lang / f"{clip}.wav"
                if dst.exists() and not force:
                    continue
                mp3 = Path(tmp) / f"{lang}-{clip}.mp3"
                try:
                    asyncio.run(_speak(PHRASES[lang][clip], VOICES[lang], mp3))
                except Exception as e:  # noqa: BLE001
                    print(f"{lang}/{clip}: text to speech failed ({e}). Is this computer online?", file=sys.stderr)
                    return 1
                to_wav(mp3, dst)
                made += 1
                print(f"{dst}  {PHRASES[lang][clip]}")
    return 0


def from_recordings(src_dir: Path, langs: list[str], out_dir: Path) -> int:
    made = 0
    for lang in langs:
        for clip in CLIPS:
            found = sorted(p for p in (src_dir / lang).glob(f"{clip}.*") if p.is_file())
            if not found:
                continue
            dst = out_dir / lang / f"{clip}.wav"
            to_wav(found[0], dst)
            made += 1
            print(f"{dst}  <- {found[0]}")
    if not made:
        print(f"No recordings found in {src_dir}/<language>/<clip>.<ext>; clips are: {', '.join(CLIPS)}",
              file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="voice_clips", help="where to write the clips (default voice_clips)")
    ap.add_argument("--lang", nargs="*", choices=list(LANGUAGES), help="only these languages")
    ap.add_argument("--from-recordings", metavar="DIR", help="convert your own recordings instead of text to speech")
    ap.add_argument("--force", action="store_true", help="remake clips that already exist")
    ap.add_argument("--list", action="store_true", help="print the sentence for every clip and stop")
    a = ap.parse_args(argv)
    langs = a.lang or list(LANGUAGES)
    if a.list:
        for lang in langs:
            print(f"\n{LANGUAGES[lang]} ({lang}):")
            for clip in CLIPS:
                print(f"  {clip:8s} {PHRASES[lang][clip]}")
        return 0
    out = Path(a.out)
    rc = from_recordings(Path(a.from_recordings), langs, out) if a.from_recordings else synthesise(langs, out, a.force)
    missing = [f"{lang}/{c}.wav" for lang in langs for c in CLIPS if not (out / lang / f"{c}.wav").exists()]
    if missing:
        print(f"Still missing: {', '.join(missing)}", file=sys.stderr)
    elif rc == 0:
        print(f"All {len(langs) * len(CLIPS)} clips are in {out}.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
