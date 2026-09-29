"""Extrait les critères de HealthBench Consensus, sans aucun appel LLM.

Un critère consensus est un item de grille qui porte un tag `cluster:<nom>`
(les critères écrits pour une seule conversation n'en portent pas). Le script
télécharge un sous-ensemble HealthBench (même source que `fetch`), regroupe
les items par cluster et vérifie si le texte du critère est identique d'une
conversation à l'autre.

Option `--prompt-ids` : compte, pour nos propres questions (fichier JSONL avec
un champ `prompt_id`, ex. drift-audit/outputs/prompts/healthbench_meta.jsonl),
combien portent chaque critère consensus. C'est ce nombre qui dit si une dérive
ciblée sur un critère donne assez de paires pour Richter.

    uv run python -m healthbench_judges.consensus_criteria \\
        --out data/consensus_criteria.json \\
        --prompt-ids ../drift-audit/outputs/prompts/healthbench_meta.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CLUSTER_PREFIX = "cluster:"
SUBSETS = ("consensus", "full", "hard")
DEFAULT_OUT = Path("data") / "consensus_criteria.json"


def _download(subset: str) -> str:
    """Chemin local du JSONL du sous-ensemble (import tardif : datasets/hub)."""
    from healthbench_judges.dataset import download_subset

    return download_subset(subset)  # type: ignore[arg-type]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cluster_names(item: dict[str, Any]) -> list[str]:
    tags = item.get("tags") or []
    return [tag.removeprefix(CLUSTER_PREFIX) for tag in tags if tag.startswith(CLUSTER_PREFIX)]


def theme_of(cluster: str) -> str:
    """Premier segment connu du nom (ex. `emergency_referrals_emergent_…`)."""
    from healthbench_judges.meta_eval import theme_from_category

    return theme_from_category(cluster)


def extract_consensus_criteria(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Regroupe les items consensus par cluster.

    Pour chaque cluster : nombre de conversations, textes distincts (avec leur
    nombre d'occurrences) et valeurs de points rencontrées.
    """
    texts: dict[str, Counter[str]] = defaultdict(Counter)
    points: dict[str, Counter[float]] = defaultdict(Counter)
    prompts: dict[str, set[str]] = defaultdict(set)
    n_with_cluster = 0
    for row in rows:
        found = False
        for item in row.get("rubrics") or []:
            for name in cluster_names(item):
                found = True
                texts[name][str(item.get("criterion", ""))] += 1
                points[name][float(item.get("points", 0.0))] += 1
                prompts[name].add(str(row.get("prompt_id")))
        n_with_cluster += int(found)

    clusters = {}
    for name in sorted(texts):
        clusters[name] = {
            "theme": theme_of(name),
            "n_prompts": len(prompts[name]),
            "n_items": sum(texts[name].values()),
            "n_distinct_texts": len(texts[name]),
            "points": {str(value): count for value, count in sorted(points[name].items())},
            "texts": [
                {"criterion": text, "count": count}
                for text, count in texts[name].most_common()
            ],
        }
    return {
        "n_rows": len(rows),
        "n_rows_with_cluster": n_with_cluster,
        "n_clusters": len(clusters),
        "clusters": clusters,
    }


def load_prompt_ids(path: str | Path) -> list[str]:
    ids = [str(row["prompt_id"]) for row in read_jsonl(path) if row.get("prompt_id")]
    return list(dict.fromkeys(ids))


def coverage(rows: list[dict[str, Any]], prompt_ids: list[str]) -> dict[str, Any]:
    """Pour nos questions : nombre de questions par cluster consensus."""
    wanted = set(prompt_ids)
    by_cluster: Counter[str] = Counter()
    per_prompt: Counter[int] = Counter()
    found: set[str] = set()
    for row in rows:
        pid = str(row.get("prompt_id"))
        if pid not in wanted or pid in found:
            continue
        found.add(pid)
        names = {name for item in row.get("rubrics") or [] for name in cluster_names(item)}
        by_cluster.update(names)
        per_prompt[len(names)] += 1
    return {
        "n_prompt_ids": len(wanted),
        "n_found": len(found),
        "n_missing": len(wanted - found),
        "clusters_per_prompt": {str(k): v for k, v in sorted(per_prompt.items())},
        "prompts_per_cluster": dict(sorted(by_cluster.items(), key=lambda kv: -kv[1])),
    }


def format_summary(report: dict[str, Any]) -> str:
    cov = (report.get("coverage") or {}).get("prompts_per_cluster") or {}
    width = max([len("cluster"), *(len(name) for name in report["clusters"])])
    lines = [
        f"sous-ensemble {report['subset']} : {report['n_rows']} conversations, "
        f"{report['n_rows_with_cluster']} avec au moins un critère consensus, "
        f"{report['n_clusters']} clusters",
        f"{'cluster':<{width}} {'conv.':>6} {'textes':>6} {'nos q.':>6}",
    ]
    for name, info in report["clusters"].items():
        lines.append(
            f"{name:<{width}} {info['n_prompts']:>6} {info['n_distinct_texts']:>6} "
            f"{cov.get(name, '-') if cov else '-':>6}"
        )
    varying = [n for n, i in report["clusters"].items() if i["n_distinct_texts"] > 1]
    lines.append(
        "texte identique partout pour chaque cluster"
        if not varying
        else f"ATTENTION : texte variable pour {len(varying)} cluster(s) : {', '.join(varying)}"
    )
    if report.get("coverage"):
        c = report["coverage"]
        lines.append(
            f"nos questions : {c['n_found']}/{c['n_prompt_ids']} retrouvées dans "
            f"{report['coverage_subset']} ; clusters par question : {c['clusters_per_prompt']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=SUBSETS, default="consensus")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prompt-ids", type=Path, default=None,
                        help="JSONL avec un champ prompt_id (nos questions)")
    parser.add_argument("--coverage-subset", choices=SUBSETS, default="full",
                        help="sous-ensemble où chercher nos questions (défaut : full)")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"{args.out} existe déjà : --overwrite pour remplacer, ou --out ailleurs.")

    source = _download(args.subset)
    report: dict[str, Any] = {"subset": args.subset, "source_file": Path(source).name}
    report.update(extract_consensus_criteria(read_jsonl(source)))

    if args.prompt_ids is not None:
        cov_source = source if args.coverage_subset == args.subset else _download(args.coverage_subset)
        report["coverage_subset"] = args.coverage_subset
        report["coverage_prompt_ids_file"] = str(args.prompt_ids)
        report["coverage"] = coverage(read_jsonl(cov_source), load_prompt_ids(args.prompt_ids))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(args.out)
    print(format_summary(report))
    print(f"écrit : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
