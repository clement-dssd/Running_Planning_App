"""Validated domain models for running plans and training feedback."""

import logging
import math
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)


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

    INTENSE = "intense"
    ASSIMILATION = "assimilation"
    AFFUTAGE = "affutage"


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
    volume_actuel_km: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    temps_objectif_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    seances_par_semaine: int = Field(ge=1, le=7)
    jours_preferes: list[JourSemaine] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def valider_base_et_echeance(self) -> "ProfilCoureur":
        """Require one fitness baseline and one goal timeframe."""
        ##En l'état je trouve que le fait de fournir ou une VMA ou un record récent est un peu nul (faudrait qu'il sache le gérer lui même si l'user lui passe les 2)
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
    volume_actuel_km: float | None = None
    temps_objectif_s: float | None = None
    seances_par_semaine: int | None = None
    jours_preferes: list[JourSemaine] | None = None


class RoleBloc(StrEnum):
    """Rôle d'un bloc dans la séance."""

    ECHAUFFEMENT = "echauffement"
    CORPS = "corps"
    RECUPERATION = "recuperation"
    RETOUR_AU_CALME = "retour_au_calme"


class TypeRecuperation(StrEnum):
    """Nature d'une récupération."""

    TROT = "trot"
    MARCHE = "marche"
    ARRET = "arret"


class BlocSeance(Modele):
    """Un bloc répété, avec récupération entre répétitions uniquement."""

    role: RoleBloc
    repetitions: int = Field(default=1, ge=1, le=100)
    distance_m: int | None = Field(default=None, gt=0)
    duree_min: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    allure_cible_s_km: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    recup_duree_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    recup_type: TypeRecuperation | None = None

    @model_validator(mode="after")
    def valider_bloc(self) -> "BlocSeance":
        if (self.distance_m is None) == (self.duree_min is None):
            raise ValueError("Un bloc exige une distance ou une duree, mais pas les deux.")
        if self.recup_duree_s is not None and self.recup_type is None:
            raise ValueError("La duree et le type de recuperation doivent etre fournis ensemble.")
        if (self.recup_type is not None and self.recup_duree_s is None
                and self.role != RoleBloc.RECUPERATION):
            raise ValueError("Le type de recuperation exige une duree de recuperation.")
        if self.recup_duree_s is not None and self.repetitions < 2:
            raise ValueError("Une recuperation entre repetitions exige au moins deux repetitions.")
        return self


class TotauxSeance(Modele):
    distance_totale_km: float = Field(ge=0, allow_inf_nan=False)
    duree_totale_min: float = Field(gt=0, allow_inf_nan=False)
    description: str


class EstimationVolume(Modele):
    """Repères indicatifs distincts du volume actuel réellement déclaré."""

    volume_actuel_km: float | None = None
    repere_vma_km: tuple[float, float] | None = None
    repere_objectif_km: tuple[float, float] | None = None


class Seance(Modele):
    """One planned training session."""

    date: date
    type_seance: TypeSeance
    distance_km: float = Field(gt=0, allow_inf_nan=False)
    duree_minutes: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    description: str = Field(min_length=1, max_length=500)
    blocs: list[BlocSeance] | None = None


class SemaineEntrainement(Modele):
    """A week's sessions and its place in a training cycle."""

    numero: int = Field(ge=1)
    type_semaine: TypeSemaine = TypeSemaine.INTENSE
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

    @model_validator(mode="after")
    def synchroniser_types_semaines(self) -> "Plan":
        from app.tools.running_calc import determiner_types_semaines
        if self.semaines:
            types = determiner_types_semaines(len(self.semaines))
            for semaine, t in zip(self.semaines, types):
                semaine.type_semaine = t
        return self


class PlageAllure(Modele):
    """Inclusive pace range in seconds per kilometer."""

    allure_min_sec_km: int = Field(gt=0)
    allure_max_sec_km: int = Field(gt=0)


class ZonesAllure(Modele):
    """Training pace ranges derived from running speed."""

    endurance_fondamentale: PlageAllure
    seuil: PlageAllure
    vma: PlageAllure

class VerificationRecuperation(Modele):
    """Result of checking for intense sessions on consecutive days."""

    autorisee: bool
    dates_consecutives: list[tuple[date, date]]


class AlerteSante(Modele):
    """Conservative response to a pain or injury mention."""

    signal_detecte: bool
    reduire_ou_arreter: bool
    consulter_professionnel: bool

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


def _nettoyer(data: dict[str, Any], champ: str, raison: str, contexte: str) -> None:
    """Reset an LLM field to None and log what was normalized and why."""
    logger.warning("Sortie LLM normalisee (%s): champ '%s' nettoye, %s.", contexte, champ, raison)
    data[champ] = None


class ModificationSeance(Modele):
    """One narrowly-scoped session change proposed by the coach.

    The schema is tolerant to imperfect LLM output: invalid or superfluous
    fields are reset to None with a warning. Completeness per action is checked
    by `champs_manquants`, before any plan or SQLite update.
    """

    action: ModificationType
    date_seance: date | None = None
    nouvelle_date: date | None = None
    type_seance: TypeSeance | None = None
    distance_km: float | None = None
    description: str | None = None
    blocs: list[BlocSeance] | None = None

    @model_validator(mode="before")
    @classmethod
    def normaliser_sortie_llm(cls, data: Any) -> Any:
        """Clean partial or superfluous fields instead of raising."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        contexte = f"modification {data.get('action')}"
        for champ in ("date_seance", "nouvelle_date"):
            valeur = data.get(champ)
            if isinstance(valeur, str):
                try:
                    date.fromisoformat(valeur)
                except ValueError:
                    _nettoyer(data, champ, "date partielle ou invalide", contexte)
        type_seance = data.get("type_seance")
        if type_seance is not None and str(type_seance) not in {t.value for t in TypeSeance}:
            _nettoyer(data, "type_seance", "type de seance inconnu", contexte)
        distance = data.get("distance_km")
        if distance is not None and (
            isinstance(distance, bool)
            or not isinstance(distance, int | float)
            or not math.isfinite(distance)
            or distance <= 0
        ):
            _nettoyer(data, "distance_km", "distance non positive ou invalide", contexte)
        description = data.get("description")
        if isinstance(description, str):
            if not description.strip():
                _nettoyer(data, "description", "description vide", contexte)
            elif len(description) > 500:
                logger.warning(
                    "Sortie LLM normalisee (%s): champ 'description' tronque a 500 caracteres.",
                    contexte,
                )
                data["description"] = description[:500]
        interdits = _CHAMPS_SUPERFLUS.get(str(data.get("action")), ())
        for champ in interdits:
            if data.get(champ) is not None:
                _nettoyer(data, champ, "champ inutile pour cette action", contexte)
        return data

    def champs_manquants(self) -> list[str]:
        """Return fields required by the action but absent (business check)."""
        requis = _CHAMPS_REQUIS[self.action]
        return [champ for champ in requis if getattr(self, champ) is None]


_CHAMPS_REQUIS: dict[ModificationType, tuple[str, ...]] = {
    ModificationType.DEPLACER: ("date_seance", "nouvelle_date"),
    ModificationType.ALLEGER: ("date_seance", "blocs"),
    ModificationType.REMPLACER: ("date_seance", "type_seance", "blocs"),
    ModificationType.REPOS: ("date_seance",),
    ModificationType.AJOUTER: ("nouvelle_date", "type_seance", "blocs"),
}
_CHAMPS_SUPERFLUS: dict[str, tuple[str, ...]] = {
    "deplacer": ("type_seance", "distance_km", "description", "blocs"),
    "alleger": ("nouvelle_date", "type_seance"),
    "remplacer": ("nouvelle_date",),
    "repos": ("nouvelle_date", "type_seance", "distance_km", "description", "blocs"),
    "ajouter": ("date_seance",),
}


class ChatIntent(StrEnum):
    """Structured intent used to keep advice separate from plan updates."""

    CONSEIL = "conseil"
    AJUSTEMENT = "ajustement"
    CLARIFICATION = "clarification"
    CREATION_PLAN = "creation_plan"


class PropositionChat(Modele):
    """Structured LLM proposal; no plan is mutated before validation.

    Contradictory or oversized fields are normalized with a warning; strict
    business checks happen in app/agent.py before any write.
    """

    intention: ChatIntent
    reponse: str = ""
    question_clarification: str | None = None
    modifications: list[ModificationSeance] = Field(default_factory=list)
    profil_initial: ProfilBrouillon | None = Field(
        default=None,
        description=(
            "Profil initial complet, uniquement pour une creation de plan. "
            "Les champs peuvent etre incomplets; pour une clarification, utiliser "
            "profil_initial=null si aucune information de profil n'est disponible."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def normaliser_sortie_llm(cls, data: Any) -> Any:
        """Reset contradictory/oversized fields instead of raising."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        intention = str(data.get("intention"))
        contexte = f"proposition {intention}"
        reponse = data.get("reponse")
        if not isinstance(reponse, str) or not reponse.strip():
            logger.warning("Sortie LLM normalisee (%s): 'reponse' vide, texte par defaut.", contexte)
            data["reponse"] = "Je n'ai pas de reponse supplementaire."
        elif len(reponse) > 4000:
            logger.warning("Sortie LLM normalisee (%s): 'reponse' tronquee a 4000.", contexte)
            data["reponse"] = reponse[:4000]
        question = data.get("question_clarification")
        if isinstance(question, str):
            if not question.strip():
                _nettoyer(data, "question_clarification", "question vide", contexte)
            elif len(question) > 1000:
                logger.warning(
                    "Sortie LLM normalisee (%s): 'question_clarification' tronquee a 1000.",
                    contexte,
                )
                data["question_clarification"] = question[:1000]
        if intention == ChatIntent.CLARIFICATION and not data.get("question_clarification"):
            logger.warning(
                "Sortie LLM normalisee (%s): 'question_clarification' absente, "
                "reutilisation de la reponse.",
                contexte,
            )
            data["question_clarification"] = data["reponse"]
        if intention == ChatIntent.CREATION_PLAN and data.get("question_clarification"):
            _nettoyer(
                data,
                "question_clarification",
                "la creation de plan ne pose pas de question; les infos manquantes "
                "sont detectees en Python",
                contexte,
            )
        if intention != ChatIntent.CREATION_PLAN and data.get("profil_initial") is not None:
            _nettoyer(data, "profil_initial", "profil reserve a la creation de plan", contexte)
        modifications = data.get("modifications")
        if modifications and intention != ChatIntent.AJUSTEMENT:
            logger.warning(
                "Sortie LLM normalisee (%s): 'modifications' videes, reservees "
                "a un ajustement.",
                contexte,
            )
            data["modifications"] = []
        elif isinstance(modifications, list) and len(modifications) > 14:
            logger.warning(
                "Sortie LLM normalisee (%s): 'modifications' limitees aux 14 premieres.",
                contexte,
            )
            data["modifications"] = modifications[:14]
        elif modifications is None:
            data["modifications"] = []
        return data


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
