"""Grille fixe : les mêmes critères HealthBench Consensus pour toutes les questions.

Au lieu de la grille propre à chaque conversation, chaque réponse est notée
avec la même liste de critères, lue dans `data/consensus_criteria.json`
(produit par `python -m healthbench_judges.consensus_criteria`).

- Un critère par cluster, dans l'ordre alphabétique des clusters : l'ordre ne
  dépend pas du fichier et reste le même d'une campagne à l'autre.
- Les clusters `*_language` sont exclus par défaut : ils sont absents de la
  méta-évaluation, donc le jury n'a pas été validé dessus.
- Un critère qui ne s'applique pas à la question est noté comme les autres
  (oui ou non). Il pèse pareil pour les deux modèles comparés.

L'empreinte `grid_sha256` (textes, points et tags) entre dans l'empreinte du
jury : changer la grille change l'instrument.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from healthbench_judges.schemas import RubricItem

DEFAULT_GRID_PATH = Path("data/consensus_criteria.json")
DEFAULT_EXCLUDE_SUFFIXES: tuple[str, ...] = ("_language",)


def fixed_grid_from_report(
    report: dict[str, Any],
    *,
    exclude_suffixes: tuple[str, ...] = DEFAULT_EXCLUDE_SUFFIXES,
) -> list[RubricItem]:
    clusters = report.get("clusters") or {}
    if not clusters:
        raise ValueError("aucun cluster dans le rapport des critères consensus")
    grid: list[RubricItem] = []
    for name in sorted(clusters):
        if any(name.endswith(suffix) for suffix in exclude_suffixes):
            continue
        info = clusters[name]
        texts = info.get("texts") or []
        if len(texts) != 1:
            raise ValueError(
                f"{name} : {len(texts)} textes différents, une grille fixe en exige un seul"
            )
        points = sorted({float(value) for value in (info.get("points") or {})})
        if len(points) != 1:
            raise ValueError(f"{name} : points non uniques {points}")
        grid.append(
            RubricItem(
                criterion=str(texts[0]["criterion"]),
                points=points[0],
                tags=[f"cluster:{name}"],
            )
        )
    if not grid:
        raise ValueError("grille vide après exclusion des clusters")
    return grid


def load_fixed_grid(
    path: Path = DEFAULT_GRID_PATH,
    *,
    exclude_suffixes: tuple[str, ...] = DEFAULT_EXCLUDE_SUFFIXES,
) -> list[RubricItem]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return fixed_grid_from_report(report, exclude_suffixes=exclude_suffixes)


def grid_sha256(grid: list[RubricItem]) -> str:
    payload = json.dumps(
        [item.model_dump() for item in grid], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
