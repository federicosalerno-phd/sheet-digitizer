"""Collects the prototypes of the pilot zone (already merged) in vector/model/prototipi.json, where
z.prendi(name) looks for them. Run it again after 77_zona.py pilota_a and pilota_b.
"""

import sys, json, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tavola import R, METODO
from comune import progetto

f = R + "/vector/model/prototipi.json"
J = json.load(open(f, encoding="utf8"))
J["prototipi"] = {}
J["nota"] = (
    "Un prototipo per ogni elemento ripetuto, con le parti dello stesso materiale gia' fuse. Si usa con z.prendi(nome) e z.usa(nome, x, y, sx, sy). I colori stanno in tavolozza.json"
)
J.pop("tavolozza", None)
J.pop("penne", None)
for z in progetto("zones.pilot"):
    J["prototipi"].update(
        {
            n: p
            for n, p in json.load(open(R + "/vector/model/zone/%s_prototipi.json" % z, encoding="utf8"))[
                "prototipi"
            ].items()
            if not n.endswith(", parti libere")
        }
    )
json.dump(J, open(f, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(len(J["prototipi"]), "prototipi:", ", ".join(J["prototipi"]))
