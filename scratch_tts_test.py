import os, tempfile, re
from pathlib import Path
os.chdir("/home/user/repos/TheoremExplainAgent")
from dotenv import load_dotenv; load_dotenv()
from src.utils.kokoro_voiceover import KokoroService
from mutagen.mp3 import MP3

src = open("output/bubble_sort/scene2/code/bubble_sort_scene2_v5.py").read()
texts = re.findall(r'voiceover\(text="(.*?)"\)', src)
print("found", len(texts), "texts")
cache = Path(tempfile.mkdtemp())
svc = KokoroService(cache_dir=cache)
for i, t in enumerate(texts):
    try:
        d = svc._wrap_generate_from_text(t)
        fa = cache / d["final_audio"]
        sz = fa.stat().st_size if fa.exists() else 0
        dur = MP3(str(fa)).info.length
        print(f"[{i}] OK   len={len(t):4d} size={sz:7d} dur={dur:.2f}")
    except Exception as e:
        print(f"[{i}] FAIL len={len(t):4d} -> {type(e).__name__}: {e}")
