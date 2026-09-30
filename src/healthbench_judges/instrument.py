"""Empreinte du jury : tout ce qui produit le score d'une réponse.

Richter compare deux séries de scores. Sous H0, les deux séries doivent sortir
du même instrument. Si l'instrument change entre la référence et le courant
(prompt juge, modèles, providers, mode, température, fusion), le test mesure
ce changement-là et non le modèle. Chaque ligne notée porte donc cette
empreinte, et une reprise ou un appariement refuse de mélanger deux empreintes.

Le code source des modules `prompts` et `scoring` entre dans l'empreinte :
toute modification du prompt juge, du format de la conversation ou de la
fusion change l'empreinte, sans numéro de version à tenir à la main.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any

from healthbench_judges import prompts, scoring

FINGERPRINT_LENGTH = 12


def _source_hash(module: object) -> str:
    return hashlib.sha256(inspect.getsource(module).encode("utf-8")).hexdigest()


def jury_instrument(
    settings: Any, judge_mode: str, *, fixed_grid_sha256: str | None = None
) -> dict[str, Any]:
    """Description canonique du jury (JSON-sérialisable).

    `fixed_grid_sha256` n'apparaît que si une grille fixe est utilisée, et
    `judge_reasoning_effort` que si un effort est réglé : les empreintes
    existantes ne changent pas.
    """
    providers = getattr(settings, "judge_providers", {}) or {}
    instrument = {
        "judge_models": list(settings.judge_models),
        "judge_providers": {
            str(model): list(providers.get(model) or [])
            for model in settings.judge_models
        },
        "allow_fallbacks": False,
        "judge_temperature": float(settings.judge_temperature),
        "judge_max_tokens": int(settings.judge_max_tokens),
        "judge_mode": judge_mode,
        "prompts_source_sha256": _source_hash(prompts),
        "scoring_source_sha256": _source_hash(scoring),
    }
    if fixed_grid_sha256 is not None:
        instrument["fixed_grid_sha256"] = fixed_grid_sha256
    efforts = getattr(settings, "judge_reasoning_effort", None) or {}
    if efforts:
        # Absent si non réglé : les empreintes existantes ne changent pas.
        instrument["judge_reasoning_effort"] = {
            str(model): efforts[model]
            for model in settings.judge_models
            if model in efforts
        }
    return instrument


def jury_fingerprint(
    settings: Any, judge_mode: str, *, fixed_grid_sha256: str | None = None
) -> str:
    payload = json.dumps(
        jury_instrument(settings, judge_mode, fixed_grid_sha256=fixed_grid_sha256),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]
