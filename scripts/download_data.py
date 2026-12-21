"""Descarga temporadas de football-data.co.uk a data/. Uso: python scripts/download_data.py [primera_temporada]
Ejemplo de temporada: 1819 = 2018/19. Requiere acceso a football-data.co.uk."""
import sys, urllib.request
from pathlib import Path

LEAGUES = ["E0", "SP1", "D1", "I1", "F1"]  # Premier, La Liga, Bundesliga, Serie A, Ligue 1
BASE = "https://www.football-data.co.uk"
out = Path(__file__).resolve().parent.parent / "data"
out.mkdir(exist_ok=True)
first = int(sys.argv[1]) if len(sys.argv) > 1 else 18

def get(url, dest):
    try:
        with urllib.request.urlopen(url, timeout=40) as r:
            body = r.read()
        if b"Div" not in body[:40]:
            return False
        dest.write_bytes(body)
        return True
    except Exception as e:
        print("  fallo", url, e)
        return False

for a in range(first, 27):
    s = f"{a:02d}{a+1:02d}"
    for lg in LEAGUES:
        ok = get(f"{BASE}/mmz4281/{s}/{lg}.csv", out / f"{lg}_{s}.csv")
        print(("ok  " if ok else "no  "), lg, s)
print("fixtures:", get(f"{BASE}/fixtures.csv", out / "fixtures.csv"))
