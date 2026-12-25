"""Picks the sheet to work on. One rule for every script:
    python -I pipeline/77_zona.py z01 --sheet teatro-sociale-prospetto      the --sheet option, anywhere on the line
    SHEET=teatro-sociale-prospetto python -I pipeline/77_zona.py z01        or the SHEET environment variable
The name is that of a folder in sheets/ (the path of any folder with a project.json also works).
Whoever imports this module works inside the folder of the sheet: R is that folder, and relative paths (data/raw, work, vector/..., out/...) start from there.
METODO is the folder of the scripts, shared by all sheets; SCRIPT is the folder of the programs that describe this sheet only.
"""

import os, sys, json

METODO = os.path.dirname(os.path.abspath(__file__))
RADICE = os.path.dirname(METODO)


def _scelta():
    if "--sheet" in sys.argv:
        i = sys.argv.index("--sheet")
        n = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
        del sys.argv[i : i + 2]
    else:
        n = os.environ.get("SHEET", "")
    for d in (os.path.join(RADICE, "sheets", n), n):
        if n and os.path.isfile(os.path.join(d, "project.json")):
            return os.path.abspath(d)
    t = os.path.join(RADICE, "sheets")
    c = (
        sorted(k for k in os.listdir(t) if os.path.isfile(os.path.join(t, k, "project.json")))
        if os.path.isdir(t)
        else []
    )
    raise SystemExit(
        "%s: indicare --sheet NOME o la variabile SHEET. Tavole: %s"
        % ("tavola %r non trovata" % n if n else "manca la tavola", ", ".join(c) or "nessuna")
    )


R = _scelta()
SCRIPT = os.path.join(R, "scripts")
PROGETTO = os.path.join(R, "project.json")
os.environ["SHEET"] = R  # the same sheet for the programs started from here
os.chdir(R)


def progetto_grezzo():
    with open(PROGETTO, encoding="utf8") as f:
        return json.load(f)


# tavola.py [KEY]: prints the folder of the sheet, or one value of its project.json
if __name__ == "__main__":
    v = progetto_grezzo()
    for k in sys.argv[1].split(".") if len(sys.argv) > 1 else ():
        v = v[k]
    print(json.dumps(v, ensure_ascii=False) if len(sys.argv) > 1 else R)
