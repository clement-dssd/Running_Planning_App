"""Validated domain models for running plans and training feedback."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Modele(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DistanceObjectif(StrEnum):
    """Supported race goals."""

    CINQ_KM = "5km"
    DIX_KM = "10km"
    SEMI_MARATHON = "semi_marathon"
    MARATHON = "marathon"


class JourSemaine(StrEnum):
    """Days available for training."""

    LUNDI = "lundi"
    MARDI = "mardi"
    MERCREDI = "mercredi"
    JEUDI = "jeudi"
    VENDREDI = "vendredi"
    SAMEDI = "samedi"
    DIMANCHE = "dimanche"


class TypeSeance(StrEnum):
    """Session types used to apply training safety rules."""

    FOOTING = "footing"
    FRACTIONNE = "fractionne"
    ALLURE_SPECIFIQUE = "allure_specifique"
    SORTIE_LONGUE = "sortie_longue"
    RECUPERATION = "recuperation"


class StatutSeance(StrEnum):
    """Completion status reported by a runner."""

    FAITE = "faite"
    RACCOURCIE = "raccourcie"
    SAUTEE = "sautee"


class TypeSemaine(StrEnum):
    """Training-cycle weeks with different load-progression behavior."""

    STANDARD = "standard"
    REPRISE = "reprise"
    AFFUTAGE = "affutage"
    ASSIMILATION = "assimilation"


class RecordRecent(Modele):
    """A recent race result."""

    distance_km: float = Field(gt=0, allow_inf_nan=False)
    temps_secondes: int = Field(gt=0)


class ProfilCoureur(Modele):
    """Runner profile and goal constraints."""

    objectif: DistanceObjectif
    date_objectif: date | None = None
    nombre_semaines: int | None = Field(default=None, ge=1, le=52)
    vma_kmh: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    record_recent: RecordRecent | None = None
    seances_par_semaine: int = Field(ge=1, le=7)
    jours_preferes: list[JourSemaine] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def valider_base_et_echeance(self) -> "ProfilCoureur":
        """Require one fitness baseline and one goal timeframe."""
        if (self.vma_kmh is None) == (self.record_recent is None):
            raise ValueError("Fournir une VMA ou un record recent, mais pas les deux.")
        if (self.date_objectif is None) == (self.nombre_semaines is None):
            raise ValueError("Fournir une date objectif ou un nombre de semaines.")
        if self.seances_par_semaine > len(set(self.jours_preferes)):
            raise ValueError("Le nombre de seances ne peut depasser les jours preferes.")
        return self


class Seance(Modele):
    """One planned training session."""

    date: date
    type_seance: TypeSeance
    distance_km: float = Field(gt=0, allow_inf_nan=False)
    duree_minutes: int | None = Field(default=None, gt=0)
    description: str = Field(min_length=1, max_length=500)


class SemaineEntrainement(Modele):
    """A week's sessions and its place in a training cycle."""

    numero: int = Field(ge=1)
    type_semaine: TypeSemaine = TypeSemaine.STANDARD
    seances: list[Seance] = Field(default_factory=list)


class RetourSeance(Modele):
    """Runner feedback after a planned session."""

    seance_id: str = Field(
        min_length=1,
        description="Date de la seance au format ISO (AAAA-MM-JJ).",
    )
    statut: StatutSeance
    rpe: int = Field(ge=1, le=10)
    distance_realisee_km: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    duree_reelle_minutes: int | None = Field(default=None, ge=0)
    note_libre: str = Field(default="", max_length=2000)


class Plan(Modele):
    """Complete plan generated for a runner."""

    profil: ProfilCoureur
    semaines: list[SemaineEntrainement] = Field(min_length=1, max_length=52)


class PlageAllure(Modele):
    """Inclusive pace range in seconds per kilometer."""

    allure_min_sec_km: int = Field(gt=0)
    allure_max_sec_km: int = Field(gt=0)


class ZonesAllure(Modele):
    """Training pace ranges derived from running speed."""

    endurance_fondamentale: PlageAllure
    seuil: PlageAllure
    vma: PlageAllure


class VerificationProgression(Modele):
    """Result of the weekly-volume progression guard."""

    autorisee: bool
    augmentation_pct: float | None
    validation_requise: bool


class VerificationRecuperation(Modele):
    """Result of checking for intense sessions on consecutive days."""

    autorisee: bool
    dates_consecutives: list[tuple[date, date]]


class AlerteSante(Modele):
    """Conservative response to a pain or injury mention."""

    signal_detecte: bool
    reduire_ou_arreter: bool
    consulter_professionnel: bool


class PlanificationVolume(Modele):
    """Target training load and the progression check for one week."""

    volume_km: float = Field(gt=0, allow_inf_nan=False)
    type_semaine: TypeSemaine
    progression: VerificationProgression


class RepartitionVolume(Modele):
    """Per-session distances bounded by a target weekly volume."""

    distances_km: list[float] = Field(min_length=1)


class EvaluationRetour(Modele):
    """Deterministic fatigue and health assessment of training feedback."""

    alerte_sante: AlerteSante
    fatigue_detectee: bool
    fatigue_repetee: bool


class ResultatAdaptation(Modele):
    """Updated week and safety assessment after applying feedback."""

    semaine: SemaineEntrainement
    evaluation: EvaluationRetour
