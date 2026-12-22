"""Pure running calculations and deterministic training safety checks."""

from collections.abc import Sequence
from datetime import timedelta
from math import floor, isclose, isfinite
import unicodedata

from app.models import (
    AlerteSante,
    BlocSeance,
    EstimationVolume,
    EvaluationRetour,
    PlanificationVolume,
    PlageAllure,
    RecordRecent,
    RepartitionVolume,
    ResultatAdaptation,
    RetourSeance,
    RoleBloc,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeSeance,
    TypeRecuperation,
    TypeSemaine,
    TotauxSeance,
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
_TERMES_SANTE = (
    "douleur",
    "blesse",
    "blessure",
    "entorse",
    "tendinite",
    "fracture",
    "mal au",
    "mal a la",
)
_PREFIXES_NEGATION = (
    "pas de ",
    "pas ",
    "aucune ",
    "aucun ",
    "sans ",
)
_TERMES_FATIGUE = ("fatigue", "epuisement", "courbature", "tres lourd")
_POIDS_SEANCES = {
    TypeSeance.FOOTING: 1.0,
    TypeSeance.FRACTIONNE: 0.9,
    TypeSeance.ALLURE_SPECIFIQUE: 0.9,
    TypeSeance.SORTIE_LONGUE: 1.4,
    TypeSeance.RECUPERATION: 0.8,
}


def formater_allure_min_km(allure_sec_km: int) -> str:
    """Format a pace in seconds per kilometer as m:ss/km."""
    if allure_sec_km < 0:
        raise ValueError("L'allure doit etre positive ou nulle.")
    minutes, secondes = divmod(allure_sec_km, 60)
    return f"{minutes}:{secondes:02d}/km"


def calculer_totaux_seance(
    blocs: Sequence[BlocSeance], allure_ef_s_km: float
) -> TotauxSeance:
    """Calculer les totaux ; les récupérations ont lieu entre répétitions."""
    if not blocs or not isfinite(allure_ef_s_km) or allure_ef_s_km <= 0:
        raise ValueError("Des blocs et une allure EF positive et finie sont requis.")
    distance_km = 0.0
    duree_s = 0.0
    descriptions: list[str] = []
    for bloc in blocs:
        allure = bloc.allure_cible_s_km or allure_ef_s_km
        immobile = (
            bloc.role == RoleBloc.RECUPERATION
            and bloc.recup_type in {TypeRecuperation.MARCHE, TypeRecuperation.ARRET}
        )
        if immobile and bloc.distance_m is not None:
            raise ValueError("Une récupération marche/arrêt doit être exprimée en durée.")
        distance = (
            0.0 if immobile else
            bloc.distance_m / 1000 if bloc.distance_m is not None else
            bloc.duree_min * 60 / allure
        )
        duree = (
            bloc.duree_min * 60 if bloc.duree_min is not None else
            distance * allure
        )
        distance_km += bloc.repetitions * distance
        duree_s += bloc.repetitions * duree
        quantite = (
            f"{bloc.distance_m} m" if bloc.distance_m is not None
            else f"{bloc.duree_min:g} min"
        )
        repetition = f"{bloc.repetitions} × " if bloc.repetitions > 1 else ""
        label = bloc.role.value.replace("_", " ")
        indication = (
            f"{label} {repetition}{quantite}"
            + (f" ({bloc.recup_type.value})" if immobile else
               f" à {formater_allure_min_km(round(allure))}")
        )
        if bloc.recup_duree_s is not None and bloc.recup_type is not None:
            nombre = bloc.repetitions - 1
            duree_s += nombre * bloc.recup_duree_s
            if bloc.recup_type == TypeRecuperation.TROT:
                distance_km += nombre * bloc.recup_duree_s / allure_ef_s_km
            indication += f" (récupération {bloc.recup_duree_s:g} s {bloc.recup_type.value} entre répétitions)"
        descriptions.append(indication)
    if distance_km <= 0:
        raise ValueError("Une séance doit comporter une distance de course positive.")
    total_distance = round(distance_km, 2)
    total_duree = round(duree_s / 60, 2)
    description = " + ".join(descriptions)
    description += f" — total {total_distance:g} km, {total_duree:g} min."
    return TotauxSeance(
        distance_totale_km=total_distance,
        duree_totale_min=total_duree,
        description=description,
    )


def estimer_volume_hebdo(
    vma: float,
    distance_objectif_km: float,
    temps_objectif_s: float | None,
    volume_actuel_km: float | None = None,
) -> EstimationVolume:
    """Retourner les exemples indicatifs connus, jamais un volume de départ déduit."""
    valeurs = [vma, distance_objectif_km]
    valeurs += [v for v in (temps_objectif_s, volume_actuel_km) if v is not None]
    if not all(isfinite(v) and v > 0 for v in valeurs):
        raise ValueError("Les données d'estimation doivent être positives et finies.")
    repere_vma = (50.0, 65.0) if isclose(vma, 16.5, abs_tol=0.01) else None
    repere_objectif = None
    if isclose(distance_objectif_km, 42.195, abs_tol=0.01) and temps_objectif_s:
        if temps_objectif_s < 3 * 3600:
            repere_objectif = (90.0, 110.0)
        elif temps_objectif_s <= 3.5 * 3600:
            repere_objectif = (70.0, 90.0)
    return EstimationVolume(
        volume_actuel_km=volume_actuel_km,
        repere_vma_km=repere_vma,
        repere_objectif_km=repere_objectif,
    )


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


def calculer_volume_cible(
    volume_base_km: float,
    volume_precedent_km: float,
    numero_semaine: int,
    nombre_semaines: int,
    fraction_semaine: float = 1,
) -> PlanificationVolume:
    """Set a gradual weekly target with periodic recovery and a final taper."""
    volumes = (volume_base_km, volume_precedent_km)
    if not all(isfinite(volume) and volume > 0 for volume in volumes):
        raise ValueError("Les volumes de base et precedent doivent etre positifs.")
    if not isfinite(fraction_semaine) or not 0 < fraction_semaine <= 1:
        raise ValueError("La fraction de semaine doit etre comprise entre 0 et 1.")
    if nombre_semaines < 1 or not 1 <= numero_semaine <= nombre_semaines:
        raise ValueError("Le numero de semaine doit etre compris dans le plan.")

    if numero_semaine == 1:
        volume_cible = volume_base_km
        type_semaine = TypeSemaine.STANDARD
    elif nombre_semaines >= 2 and numero_semaine == nombre_semaines:
        volume_cible = volume_precedent_km * 0.65
        type_semaine = TypeSemaine.AFFUTAGE
    elif nombre_semaines >= 3 and numero_semaine == nombre_semaines - 1:
        volume_cible = volume_precedent_km * 0.8
        type_semaine = TypeSemaine.AFFUTAGE
    elif numero_semaine % 4 == 0:
        volume_cible = volume_precedent_km * 0.8
        type_semaine = TypeSemaine.ASSIMILATION
    else:
        volume_cible = volume_precedent_km * 1.1
        type_semaine = TypeSemaine.STANDARD

    volume_cible *= fraction_semaine
    if volume_cible > volume_precedent_km and type_semaine == TypeSemaine.STANDARD:
        plafond_km = floor(volume_precedent_km * 1.1 * 100 + 1e-9) / 100
        volume_cible = min(round(volume_cible, 2), plafond_km)
    else:
        volume_cible = round(volume_cible, 2)
    progression = verifier_progression_volume(
        volume_precedent_km,
        volume_cible,
        type_semaine=type_semaine,
    )
    if not progression.autorisee:
        raise ValueError("La progression de volume depasse le plafond autorise.")
    return PlanificationVolume(
        volume_km=round(volume_cible, 2),
        type_semaine=type_semaine,
        progression=progression,
    )


def bornes_volume_cible(volume_cible_km: float) -> tuple[float, float]:
    """Return the inclusive ±15% weekly-volume range accepted at plan creation."""
    if not isfinite(volume_cible_km) or volume_cible_km <= 0:
        raise ValueError("Le volume cible doit etre positif et fini.")
    # Rounding keeps exact bounds inclusive despite binary float error.
    return round(volume_cible_km * 0.85, 2), round(volume_cible_km * 1.15, 2)


def repartir_volume(
    volume_km: float,
    types_seances: Sequence[TypeSeance],
) -> RepartitionVolume:
    """Allocate distances by session type without exceeding the target volume."""
    if not isfinite(volume_km) or volume_km <= 0:
        raise ValueError("Le volume hebdomadaire doit etre positif et fini.")
    if not types_seances:
        raise ValueError("Au moins une seance est necessaire pour repartir le volume.")

    poids = [_POIDS_SEANCES[type_seance] for type_seance in types_seances]
    poids_total = sum(poids)
    distances = [
        floor(volume_km * poids_seance / poids_total * 10 + 1e-9) / 10
        for poids_seance in poids[:-1]
    ]
    distances.append(floor((volume_km - sum(distances)) * 10 + 1e-9) / 10)
    if any(distance <= 0 for distance in distances):
        raise ValueError("Le volume est trop faible pour cette repartition.")
    return RepartitionVolume(distances_km=distances)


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
        plafond_km = volume_precedent_km * 1.1
        depasse_plafond = volume_suivant_km > plafond_km and not isclose(
            volume_suivant_km,
            plafond_km,
            abs_tol=1e-9,
        )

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
    normalized = _normaliser(note)
    signal_detecte = False
    for terme in _TERMES_SANTE:
        start = normalized.find(terme)
        while start != -1:
            preceding = normalized[max(0, start - 24) : start]
            if not any(preceding.endswith(prefix) for prefix in _PREFIXES_NEGATION):
                signal_detecte = True
                break
            start = normalized.find(terme, start + len(terme))
        if signal_detecte:
            break
    return AlerteSante(
        signal_detecte=signal_detecte,
        reduire_ou_arreter=signal_detecte,
        consulter_professionnel=signal_detecte,
    )


def evaluer_retour(
    retour: RetourSeance | None,
    note_supplementaire: str,
    historique_rpe: Sequence[int],
) -> EvaluationRetour:
    """Identify pain and fatigue from the current note and recent RPEs."""
    note = note_supplementaire
    rpe_actuel: int | None = None
    if retour is not None:
        note = f"{note} {retour.note_libre}"
        rpe_actuel = retour.rpe

    normalized = _normaliser(note)
    rpe_recents = [*historique_rpe, *([rpe_actuel] if rpe_actuel is not None else [])]
    return EvaluationRetour(
        alerte_sante=detecter_alerte_sante(note),
        fatigue_detectee=(
            any(terme in normalized for terme in _TERMES_FATIGUE)
            or (rpe_actuel is not None and rpe_actuel >= 8)
        ),
        fatigue_repetee=sum(rpe >= 9 for rpe in rpe_recents) >= 2,
    )


def adapter_semaine(
    semaine: SemaineEntrainement,
    retour: RetourSeance | None,
    note_supplementaire: str,
    historique_rpe: Sequence[int],
) -> ResultatAdaptation:
    """Apply a session result and conservatively adapt the remaining week."""
    evaluation = evaluer_retour(retour, note_supplementaire, historique_rpe)
    if retour is None and not (
        evaluation.alerte_sante.signal_detecte or evaluation.fatigue_detectee
    ):
        raise ValueError("Un retour de seance ou un signal de fatigue/douleur est requis.")

    sessions = [session.model_copy(deep=True) for session in semaine.seances]
    date_cible = None
    if retour is not None:
        cible = next(
            (seance for seance in sessions if seance.date.isoformat() == retour.seance_id),
            None,
        )
        if cible is None:
            raise ValueError("La seance du retour est introuvable dans la semaine.")
        date_cible = cible.date
        if retour.statut == StatutSeance.SAUTEE:
            sessions.remove(cible)
        elif retour.statut == StatutSeance.RACCOURCIE:
            distance = retour.distance_realisee_km
            cible.distance_km = round(
                min(cible.distance_km, distance)
                if distance is not None and distance > 0
                else cible.distance_km * 0.5,
                1,
            )
            cible.blocs = None
            cible.duree_minutes = retour.duree_reelle_minutes
            cible.description = f"Séance raccourcie : {cible.distance_km:g} km réalisés."

    updated: list[Seance] = []
    for session in sessions:
        if date_cible is not None and session.date <= date_cible:
            updated.append(session)
            continue
        if evaluation.alerte_sante.signal_detecte:
            session.distance_km = round(session.distance_km * 0.5, 1)
            session.type_seance = TypeSeance.RECUPERATION
            session.description = "Recuperation adaptee; arreter si la douleur persiste."
            session.blocs = None
            session.duree_minutes = None
        elif evaluation.fatigue_detectee:
            facteur = 0.7 if evaluation.fatigue_repetee else 0.8
            session.distance_km = round(session.distance_km * facteur, 1)
            if session.type_seance in _SEANCES_INTENSES:
                session.type_seance = TypeSeance.RECUPERATION
            session.description = "Seance allegee en raison de la fatigue."
            session.blocs = None
            session.duree_minutes = None
        updated.append(session)

    result_week = semaine.model_copy(update={"seances": updated}, deep=True)
    if not verifier_recuperation(result_week.seances).autorisee:
        raise ValueError("L'adaptation laisse deux seances intenses consecutives.")
    return ResultatAdaptation(semaine=result_week, evaluation=evaluation)


def _normaliser(texte: str) -> str:
    texte_sans_accents = unicodedata.normalize("NFKD", texte.casefold())
    return " ".join(
        "".join(caractere for caractere in texte_sans_accents if not unicodedata.combining(caractere)).split()
    )
