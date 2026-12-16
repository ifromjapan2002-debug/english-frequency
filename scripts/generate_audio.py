#!/usr/bin/env python3
"""Generate and validate English Frequency's static audio (Kokoro-82M, no API)."""
import ast
import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "audio" / "kokoro-v1"
VOICES = {"en-GB": ("b", "bm_george"), "en-US": ("a", "am_michael")}
SAMPLE_RATE = 24000
TEST_TEXT = "Hi! I think you're right. What are you going to do today?"
RECIPE = "kokoro-0.9.4:24000:64k:v1"

def texts():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    rows = json.loads(re.search(r"const DATA=(\[.*?\]);const KEY=", html, re.S)[1])
    forms = re.search(r"const spokenForms=(\{[^;]+\});", html)[1]
    overrides = {int(k): ast.literal_eval(v) for k, v in re.findall(r'''(\d+):('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")''', forms)}
    assert len(rows) == len({d["id"] for d in rows})
    for d in rows:
        phrase = overrides.get(d["rank"], re.sub(r"\s*\([^)]*\)", "", d["phrase"]).replace("…", "").strip())
        examples = [e["en"] for e in d["examples"]]
        assert phrase and len(examples) == 2 and all(examples), d["id"]
        assert not re.search(r"[ぁ-んァ-ヶ一-龯]", phrase), phrase
        yield d["id"], [phrase, *examples]

def mp3(path, samples):
    import numpy as np
    samples = np.asarray(samples, dtype="<f4")
    assert len(samples) > SAMPLE_RATE * 0.1 and np.isfinite(samples).all() and np.max(np.abs(samples)) > 0.001, path
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg","-v","error","-y","-f","f32le","-ar",str(SAMPLE_RATE),"-ac","1","-i","pipe:0","-c:a","libmp3lame","-b:a","64k",str(path)], input=samples.tobytes(), check=True)
    assert path.stat().st_size > 500, path

def fingerprint(voice, strings):
    return hashlib.sha256(json.dumps([RECIPE, voice, strings], ensure_ascii=False).encode()).hexdigest()

def valid_file(path):
    return path.is_file() and path.stat().st_size > 500

def main():
    import numpy as np
    import torch
    from kokoro import KPipeline, KModel
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rows = list(texts())
    manifest_path = OUT / "manifest.json"
    try:
        old = json.loads(manifest_path.read_text())
    except (FileNotFoundError, ValueError):
        old = {}
    manifest = {"recipe": RECIPE, "entries": {}, "voices": {}}
    model = None
    for accent, (lang, voice) in VOICES.items():
        manifest["voices"][accent] = voice
        manifest["entries"][accent] = {}
        pipeline = None
        for ident, strings in [*rows, ("test", [TEST_TEXT])]:
            folder = OUT / accent / ident
            names = ["phrase.mp3","example-1.mp3","example-2.mp3","examples.mp3"] if ident != "test" else ["phrase.mp3"]
            key = fingerprint(voice, strings)
            if old.get("entries",{}).get(accent,{}).get(ident) == key and all(valid_file(folder / name) for name in names):
                manifest["entries"][accent][ident] = key
                continue
            if pipeline is None:
                if model is None:
                    model = KModel(repo_id="hexgrad/Kokoro-82M").to("cpu").eval()
                pipeline = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=model, device="cpu")
            pieces = []
            for text, name in zip(strings, names):
                parts = []
                normalized = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
                if normalized[-1] not in ".?!":
                    normalized += "."
                with torch.inference_mode():
                    for _, _, audio in pipeline(normalized, voice=voice, speed=1.0):
                        if audio is not None:
                            parts.append(np.asarray(audio.detach().cpu() if hasattr(audio,"detach") else audio, dtype=np.float32))
                assert parts, (accent, ident, text)
                samples = np.concatenate(parts)
                mp3(folder / name, samples)
                pieces.append(samples)
            if ident != "test":
                mp3(folder / names[3], np.concatenate([pieces[1], np.zeros(int(SAMPLE_RATE*0.45), dtype=np.float32), pieces[2]]))
            manifest["entries"][accent][ident] = key
            print(accent, ident, "OK", flush=True)
    for accent in VOICES:
        for ident, _ in rows:
            for name in ("phrase.mp3","example-1.mp3","example-2.mp3","examples.mp3"):
                assert valid_file(OUT/accent/ident/name), (accent,ident,name)
        assert valid_file(OUT/accent/"test"/"phrase.mp3")
    print(f"Verified {len(rows)*len(VOICES)*4+len(VOICES)} MP3 files", flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
