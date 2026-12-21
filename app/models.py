"""Validated domain models for running plans and training feedback."""

from datetime import date, datetime, timezone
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


class RecordRecentBrouillon(Modele):
    """Partial race result parsed before strict profile validation."""

    distance_km: float | None = None
    temps_secondes: int | None = None


class ProfilBrouillon(Modele):
    """Partial profile parsed from chat before strict domain validation."""

    objectif: DistanceObjectif | None = None
    date_objectif: date | None = None
    nombre_semaines: int | None = None
    vma_kmh: float | None = None
    record_recent: RecordRecentBrouillon | None = None
    seances_par_semaine: int | None = None
    jours_preferes: list[JourSemaine] | None = None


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


class ChatRole(StrEnum):
    """Roles stored in the coach conversation history."""

    USER = "user"
    COACH = "coach"


class ChatRequest(Modele):
    """A free-form message sent to the running coach."""

    message: str = Field(min_length=1, max_length=4000)


class ModificationType(StrEnum):
    """Supported targeted changes to an existing planned session."""

    DEPLACER = "deplacer"
    ALLEGER = "alleger"
    REMPLACER = "remplacer"
    REPOS = "repos"
    AJOUTER = "ajouter"


class ModificationSeance(Modele):
    """One explicit, narrowly-scoped session change proposed by the coach."""

    action: ModificationType
    date_seance: date | None = None
    nouvelle_date: date | None = None
    type_seance: TypeSeance | None = None
    distance_km: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    description: str | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def valider_champs_action(self) -> "ModificationSeance":
        """Require the fields specific to each operation."""
        if self.action == ModificationType.DEPLACER:
            if self.date_seance is None or self.nouvelle_date is None:
                raise ValueError("Un deplacement exige une date source et une nouvelle date.")
            if any(
                valeur is not None
                for valeur in (self.type_seance, self.distance_km, self.description)
            ):
                raise ValueError("Un deplacement ne peut modifier d'autres champs.")
        elif self.action == ModificationType.ALLEGER:
            if self.date_seance is None or self.distance_km is None:
                raise ValueError("Un allegement exige une date et une distance cible.")
            if any(
                valeur is not None
                for valeur in (self.nouvelle_date, self.type_seance, self.description)
            ):
                raise ValueError("Un allegement ne peut modifier d'autres champs.")
        elif self.action == ModificationType.REMPLACER:
            if (
                self.date_seance is None
                or self.type_seance is None
                or self.distance_km is None
                or self.description is None
            ):
                raise ValueError("Un remplacement exige une date et une seance complete.")
            if self.nouvelle_date is not None:
                raise ValueError("Un remplacement ne peut deplacer la seance.")
        elif self.action == ModificationType.REPOS:
            if self.date_seance is None:
                raise ValueError("Un repos exige la date de la seance a retirer.")
            if any(
                valeur is not None
                for valeur in (
                    self.nouvelle_date,
                    self.type_seance,
                    self.distance_km,
                    self.description,
                )
            ):
                raise ValueError("Un repos ne peut contenir de seance de remplacement.")
        elif self.action == ModificationType.AJOUTER:
            if (
                self.date_seance is not None
                or self.nouvelle_date is None
                or self.type_seance is None
                or self.distance_km is None
                or self.description is None
            ):
                raise ValueError("Un ajout exige une date et une seance complete.")
        return self


class ChatIntent(StrEnum):
    """Structured intent used to keep advice separate from plan updates."""

    CONSEIL = "conseil"
    AJUSTEMENT = "ajustement"
    CLARIFICATION = "clarification"
    CREATION_PLAN = "creation_plan"


class PropositionChat(Modele):
    """Structured LLM proposal; no plan is mutated before validation."""

    intention: ChatIntent
    reponse: str = Field(min_length=1, max_length=4000)
    question_clarification: str | None = Field(default=None, max_length=1000)
    modifications: list[ModificationSeance] = Field(default_factory=list, max_length=14)
    profil_initial: ProfilBrouillon | None = Field(
        default=None,
        description=(
            "Profil initial complet, uniquement pour une creation de plan. "
            "Les champs peuvent etre incomplets; pour une clarification, utiliser "
            "profil_initial=null si aucune information de profil n'est disponible."
        ),
    )

    @model_validator(mode="after")
    def valider_coherence_intention(self) -> "PropositionChat":
        """Reject contradictory combinations of intent and proposed changes."""
        if self.intention == ChatIntent.AJUSTEMENT:
            if not self.modifications:
                raise ValueError("Un ajustement doit inclure au moins une modification.")
            if self.profil_initial is not None:
                raise ValueError("Un ajustement ne peut pas definir de profil initial.")
        elif self.modifications:
            raise ValueError("Seule une intention d'ajustement peut modifier le plan.")
        if (
            self.intention != ChatIntent.CREATION_PLAN
            and self.profil_initial is not None
        ):
            raise ValueError("Seule la creation d'un plan accepte un profil initial.")
        if (
            self.intention == ChatIntent.CLARIFICATION
            and not self.question_clarification
        ):
            raise ValueError("Une clarification doit poser une question.")
        if (
            self.intention == ChatIntent.CREATION_PLAN
            and self.question_clarification is not None
        ):
            raise ValueError("Une creation de plan ne peut pas demander de clarification.")
        return self


class ChatMessage(Modele):
    """A persisted message in the running-coach conversation."""

    role: ChatRole
    content: str = Field(min_length=1, max_length=4000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatHistoryResponse(Modele):
    """Recent chat messages returned by the history endpoint."""

    messages: list[ChatMessage]


class ChatResponse(Modele):
    """Coach reply and auditable summary of any plan changes."""

    coach_message: str = Field(min_length=1, max_length=4000)
    plan_updated: bool
    changes_summary: str = Field(default="", max_length=2000)
    modified_sessions: list[Seance] = Field(default_factory=list, max_length=14)
    clarification_needed: bool = False

    @model_validator(mode="after")
    def valider_changements(self) -> "ChatResponse":
        """Keep advice/clarification responses free from plan-change claims."""
        if self.clarification_needed and self.plan_updated:
            raise ValueError("Une clarification ne peut pas modifier le plan.")
        if not self.plan_updated and (self.changes_summary or self.modified_sessions):
            raise ValueError("Une reponse sans modification ne peut lister des changements.")
        if self.plan_updated and not self.changes_summary:
            raise ValueError("Un plan modifie doit inclure un resume des changements.")
        return self
