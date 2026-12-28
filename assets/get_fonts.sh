#!/bin/zsh
# Download the bundled fonts (assets/bundle.txt) listed in assets/google-fonts.json. All are SIL OFL, Apache or UFL licensed.
cd "$(dirname "$0")" && mkdir -p fonts
PY=../.venv/bin/python; [ -x $PY ] || PY=python3
$PY -I - <<'P'
import concurrent.futures as cf, json, pathlib, urllib.parse, urllib.request
ix = json.load(open("google-fonts.json"))
names = [n for n in open("bundle.txt").read().strip().split("|") if n]
bad = [n for n in names if n not in ix]
jobs = [p for n in names if n in ix for p in ix[n]["f"] if ix[n]["kb"] < 6000]
def get(p):
    f = pathlib.Path("fonts") / p.rsplit("/", 1)[-1]
    if f.exists() and f.stat().st_size > 1000:
        return 0
    for _ in range(3):
        try:
            data = urllib.request.urlopen("https://raw.githubusercontent.com/google/fonts/main/" + urllib.parse.quote(p), timeout=60).read()
            f.with_suffix(".part").write_bytes(data)
            f.with_suffix(".part").rename(f)
            return len(data)
        except OSError:
            continue
    print("could not fetch", p)
    return 0
with cf.ThreadPoolExecutor(8) as ex:
    total = sum(ex.map(get, jobs))
print(f"{len(names) - len(bad)} families, {len(jobs)} files, {total / 1e6:.0f} MB downloaded" + (f"; not in the index: {bad}" if bad else ""))
P
