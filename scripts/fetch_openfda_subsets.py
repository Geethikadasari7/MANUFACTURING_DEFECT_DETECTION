"""Fetch targeted public-domain OpenFDA device manufacturing recall subsets."""

import json
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUERIES = {
    "dimensional": "reason_for_recall:(dimension OR tolerance OR diameter OR thickness OR misaligned OR length OR width)",
    "material": "reason_for_recall:(contamination OR moisture OR impurity OR brittle OR delamination OR composition)",
    "process": "reason_for_recall:(temperature OR pressure OR curing OR weld OR sealing)",
    "surface": "reason_for_recall:(crack OR scratch OR corrosion OR pitting OR peeling OR discoloration)",
}


def main() -> None:
    for name, q in QUERIES.items():
        url = "https://api.fda.gov/device/recall.json?search=" + urllib.parse.quote(q) + "&limit=100"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        results = payload.get("results", [])
        out_file = OUT_DIR / f"openfda_{name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"{name}: saved {len(results)} records -> {out_file}")


if __name__ == "__main__":
    main()
