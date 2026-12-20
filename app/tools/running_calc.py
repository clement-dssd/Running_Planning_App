"""Pure running calculations and deterministic training safety checks."""

from collections.abc import Sequence
from datetime import timedelta
from math import isfinite

from app.models import (
    AlerteSante,
    PlageAllure,
    RecordRecent,
    Seance,
    TypeSeance,
    TypeSemaine,
    VerificationProgression,
    VerificationRecuperation,
    ZonesAllure,
)

_SEANCES_INTENSES = {
    TypeSeance.FRACTIONNE,
    TypeSeance.ALLURE_SPECIFIQUE,
}
_SEMAINES_ASSIMILEES = {
    TypeSemaine.REPRISE,
    TypeSemaine.AFFUTAGE,
    TypeSemaine.ASSIMILATION,
}
_TERMES_SANTE = ("douleur", "blessure", "entorse", "tendinite", "fracture")
_PREFIXES_NEGATION = ("pas de ", "aucune ", "sans ")


def _plage_depuis_vma(vma_kmh: float, fraction_min: float, fraction_max: float) -> PlageAllure:
    """Convert speed fractions of VMA into ascending pace limits."""
    allure_min = round(3600 / (vma_kmh * fraction_max))
    allure_max = round(3600 / (vma_kmh * fraction_min))
    return PlageAllure(
        allure_min_sec_km=allure_min,
        allure_max_sec_km=allure_max,
    )


def calculer_allures(vma_kmh: float) -> ZonesAllure:
    """Calculate EF (60-70%), threshold (80-85%), and VMA (90-100%) paces."""
    if not isfinite(vma_kmh) or vma_kmh <= 0:
        raise ValueError("La VMA doit etre un nombre fini strictement positif.")
    return ZonesAllure(
        endurance_fondamentale=_plage_depuis_vma(vma_kmh, 0.60, 0.70),
        seuil=_plage_depuis_vma(vma_kmh, 0.80, 0.85),
        vma=_plage_depuis_vma(vma_kmh, 0.90, 1.00),
    )


def calculer_vma_depuis_record(record: RecordRecent) -> float:
    """Estimate VMA by extrapolating the race result to a six-minute effort."""
    distance_six_minutes_km = record.distance_km * (
        360 / record.temps_secondes
    ) ** (1 / 1.06)
    return round(distance_six_minutes_km * 10, 2)


def calculer_allures_depuis_record(record: RecordRecent) -> ZonesAllure:
    """Calculate training paces from an estimated VMA based on a race result."""
    return calculer_allures(calculer_vma_depuis_record(record))


def calculer_volume_hebdomadaire(seances: Sequence[Seance]) -> float:
    """Sum the planned distances for one training week."""
    return round(sum(seance.distance_km for seance in seances), 2)


def verifier_progression_volume(
    volume_precedent_km: float,
    volume_suivant_km: float,
    *,
    type_semaine: TypeSemaine = TypeSemaine.STANDARD,
    validation_explicite: bool = False,
) -> VerificationProgression:
    """Require explicit approval for standard-week increases above 10%."""
    if not all(
        isfinite(volume) and volume >= 0
        for volume in (volume_precedent_km, volume_suivant_km)
    ):
        raise ValueError("Les volumes doivent etre finis et positifs ou nuls.")

    if volume_precedent_km == 0:
        augmentation_pct = 0.0 if volume_suivant_km == 0 else None
        depasse_plafond = volume_suivant_km > 0
    else:
        augmentation_pct = (
            (volume_suivant_km - volume_precedent_km) / volume_precedent_km
        ) * 100
        depasse_plafond = augmentation_pct > 10

    validation_requise = (
        depasse_plafond and type_semaine not in _SEMAINES_ASSIMILEES
    )
    return VerificationProgression(
        autorisee=not validation_requise or validation_explicite,
        augmentation_pct=augmentation_pct,
        validation_requise=validation_requise and not validation_explicite,
    )


def verifier_recuperation(seances: Sequence[Seance]) -> VerificationRecuperation:
    """Disallow intense sessions scheduled on consecutive calendar days."""
    intenses = sorted(
        (seance for seance in seances if seance.type_seance in _SEANCES_INTENSES),
        key=lambda seance: seance.date,
    )
    dates_consecutives = [
        (precedente.date, suivante.date)
        for precedente, suivante in zip(intenses, intenses[1:])
        if suivante.date - precedente.date == timedelta(days=1)
    ]
    return VerificationRecuperation(
        autorisee=not dates_consecutives,
        dates_consecutives=dates_consecutives,
    )


def detecter_alerte_sante(note: str) -> AlerteSante:
    """Flag unnegated French pain or injury terms for a cautious response."""
    normalized = " ".join(note.casefold().split())
    signal_detecte = any(
        terme in normalized
        and not any(f"{prefix}{terme}" in normalized for prefix in _PREFIXES_NEGATION)
        for terme in _TERMES_SANTE
    )
    return AlerteSante(
        signal_detecte=signal_detecte,
        reduire_ou_arreter=signal_detecte,
        consulter_professionnel=signal_detecte,
    )
