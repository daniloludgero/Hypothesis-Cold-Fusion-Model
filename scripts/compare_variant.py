"""Side-by-side comparison of the reported results with variants/measured/.

Writes variants/measured/COMPARISON.md (Portuguese). Run after scripts/run_variant.py.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "variants" / "measured"


def metrics(path: Path) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\Metric(\w+)\}\{(.*)\}", path.read_text(encoding="utf-8")))


def rows(path: Path) -> list[str]:
    """Data rows of a LaTeX table, as plain cell text."""
    text = path.read_text(encoding="utf-8")
    body = text.split(r"\midrule", 1)[-1].split(r"\bottomrule")[0]
    return [line.strip() for line in body.splitlines() if "&" in line]


def main() -> None:
    old, new = metrics(ROOT / "paper/generated_metrics.tex"), metrics(NEW / "paper/generated_metrics.tex")
    out = [
        "# Calibração atual × calibração medida",
        "",
        "Atual: parâmetros usados no artigo. Medida: difusividades de Völkl et al. (1971) e curva de",
        "resistência SRI de McKubre & Tanzella (2006) a partir de 0,70 de carga. O artigo não foi alterado.",
        "",
        "## Métricas do artigo que mudaram",
        "",
        "| Métrica | Atual | Medida |",
        "|---|---|---|",
    ]
    changed = [k for k in old if k in new and old[k] != new[k]]
    out += [f"| {k} | {old[k]} | {new[k]} |" for k in changed]
    out += ["", f"{len(changed)} de {len(old)} métricas mudaram.", "", "## Tabelas", ""]
    for table in sorted((NEW / "paper/tables").glob("*.tex")):
        a, b = rows(ROOT / "paper/tables" / table.name), rows(table)
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if not diff and len(a) == len(b):
            out.append(f"### {table.name}: sem mudança")
            continue
        out += [f"### {table.name}: {len(diff)} de {len(a)} linhas mudaram", "", "```"]
        for x, y in diff:
            out += [f"atual : {x}", f"medida: {y}"]
        out += ["```", ""]
    (NEW / "COMPARISON.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
