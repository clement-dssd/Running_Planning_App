"""LangGraph workflow for creating and adapting running plans."""

import json
import logging
import math
import os
from collections.abc import Callable
from datetime import date, timedelta
from enum import StrEnum
from typing import Literal, TypedDict, Any

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError, model_validator, field_validator

from app.models import (
    AlerteSante,
    BlocSeance,
    ChatHistoryResponse,
    ChatIntent,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatRole,
    DistanceObjectif,
    ModificationSeance,
    ModificationType,
    JourSemaine,
    Modele,
    Plan,
    PropositionChat,
    ProfilBrouillon,
    ProfilCoureur,
    RetourSeance,
    RoleBloc,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeRecuperation,
    TypeSeance,
    ZonesAllure,
)
from app.tools.running_calc import (
    adapter_semaine,
    calculer_allures,
    calculer_allures_depuis_record,
    calculer_totaux_seance,
    calculer_vma_depuis_record,
    calculer_volume_hebdomadaire,
    detecter_alerte_sante,
    evaluer_retour,
    estimer_volume_hebdo,
    verifier_recuperation,
    TypeSemaine,
    determiner_types_semaines
)

logger = logging.getLogger(__name__)

StructuredCaller = Callable[[type[BaseModel], str], BaseModel]
_JOURS_PYTHON = {
    JourSemaine.LUNDI: 0,
    JourSemaine.MARDI: 1,
    JourSemaine.MERCREDI: 2,
    JourSemaine.JEUDI: 3,
    JourSemaine.VENDREDI: 4,
    JourSemaine.SAMEDI: 5,
    JourSemaine.DIMANCHE: 6,
}


class ActionAgent(StrEnum):
    """Kinds of structured agent response."""

    PLAN_GENERE = "plan_genere"
    SEMAINE_ADAPTEE = "semaine_adaptee"
    INFORMATION = "information"


class ReponseAgent(Modele):
    """Structured response returned by the planning graph."""

    action: ActionAgent
    message: str
    plan: Plan | None = None
    semaine_courante: SemaineEntrainement | None = None
    zones_allure: ZonesAllure | None = None
    alerte_sante: AlerteSante | None = None

class AgentState(Modele):
    """Validated state passed between LangGraph nodes."""

    profil: ProfilCoureur | None = None
    plan: Plan | None = None
    semaine_courante: SemaineEntrainement | None = None
    historique_retours: list[RetourSeance] = Field(default_factory=list)
    retour_seance: RetourSeance | None = None
    message_utilisateur: str = ""
    reponse: ReponseAgent | None = None
    date_debut: date = Field(default_factory=date.today)
    validation_explicite_charge: bool = Field(
        default=False,
        description="Validation explicite d'une progression de volume superieure a 10%.",
    )
    volume_base_hebdomadaire_km: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Volume hebdomadaire actuel déclaré, si absent du profil.",
    )

    @model_validator(mode="after")
    def valider_profil_du_plan(self) -> "AgentState":
        """Require a profile whenever the state contains a training plan."""
        if self.plan is not None and self.plan.profil != self.profil:
            raise ValueError("Le profil de l'etat doit correspondre au profil du plan.")
        return self


class _BrouillonSeance(Modele):
    """LLM-generated session kind and short, non-numerical title."""

    jour: JourSemaine
    type_seance: TypeSeance
    description: str = Field(min_length=1, max_length=350)
    blocs: list[BlocSeance] = Field(min_length=1, max_length=12)
    distance_km: float | None = None

    @field_validator("jour", mode="before")
    @classmethod
    def normaliser_jour(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class _BrouillonSemaine(Modele):
    """One weekly pattern; distance and pace are intentionally excluded."""

    seances: list[_BrouillonSeance] = Field(min_length=1, max_length=7)


class _ExtractionBloc(BaseModel):
    """Bloc extrait sans contraintes métier."""

    role: str
    repetitions: int = 1
    distance_m: int | None = None
    duree_min: float | None = None
    recup_duree_s: float | None = None
    recup_type: str | None = None


class _ExtractionSeance(BaseModel):
    """Séance proposée par le modèle."""

    jour: str
    type_seance: str
    description: str
    blocs: list[_ExtractionBloc]


class _ExtractionSemaine(BaseModel):
    """Proposition hebdomadaire pour la sortie structurée."""

    seances: list[_ExtractionSeance]


class _AgentInput(TypedDict):
    profil: ProfilCoureur | None
    plan: Plan | None
    semaine_courante: SemaineEntrainement | None
    historique_retours: list[RetourSeance]
    retour_seance: RetourSeance | None
    message_utilisateur: str
    reponse: ReponseAgent | None
    date_debut: date
    volume_base_hebdomadaire_km: float | None
    validation_explicite_charge: bool


def _creer_caller_langchain() -> StructuredCaller:
    """Create a lazy structured-output caller configured from the environment."""
    model: BaseChatModel | None = None

    def call(schema: type[BaseModel], prompt: str) -> BaseModel:
        nonlocal model
        if model is None:
            provider = os.getenv("LLM_PROVIDER", "google_genai").strip()
            model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
            if not provider or not model_name:
                raise ValueError("LLM_PROVIDER et LLM_MODEL doivent etre renseignes.")
            from langchain.chat_models import init_chat_model

            model = init_chat_model(
                model_name,
                model_provider=provider,
                temperature=0,
            )
        result = model.with_structured_output(schema).invoke(
            [
                SystemMessage(
                    content=(
                        "Respecte strictement le schema structure demande. "
                        "Ne calcule ni allure, ni volume, ni charge; ces calculs "
                        "sont reserves aux outils Python. Pour PropositionChat, "
                        "ne renseigne profil_initial que si la VMA ou le record "
                        "recent est explicitement connu; sinon, surtout en cas de "
                        "clarification, retourne profil_initial=null et ne devine "
                        "ni ne complete aucune valeur du profil. Dans toute "
                        "reponse textuelle et toute description de seance, exprime "
                        "les allures uniquement au format m:ss/km, jamais en s/km. "
                        "Les seances doivent etre directement actionnables: footing "
                        "et sortie longue avec distance ou duree; VMA avec "
                        "echauffement, repetitions x distance/duree, recuperation "
                        "(duree et nature) et retour au calme; allure specifique/"
                        "seuil avec echauffement, blocs x distance/duree, "
                        "recuperation et retour au calme. N'invente aucune allure "
                        "cible: les outils Python l'ajoutent."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )
        return schema.model_validate(result)

    return call


def _nombre_semaines(profil: ProfilCoureur, debut: date) -> int:
    if profil.nombre_semaines is not None:
        return profil.nombre_semaines
    if profil.date_objectif is None or profil.date_objectif <= debut:
        raise ValueError("La date objectif doit etre posterieure au debut du plan.")
    semaines = math.ceil((profil.date_objectif - debut).days / 7)
    if semaines > 52:
        raise ValueError("La date objectif est a plus de 52 semaines.")
    return semaines


def _calculer_zones_profil(profil: ProfilCoureur) -> ZonesAllure:
    """Derive pace zones from the runner's declared fitness baseline."""
    if profil.vma_kmh is not None:
        return calculer_allures(profil.vma_kmh)
    if profil.record_recent is not None:
        return calculer_allures_depuis_record(profil.record_recent)
    raise ValueError("Une VMA ou un record recent est necessaire.")


def _date_seance(debut_semaine: date, jour: JourSemaine) -> date:
    decalage = (_JOURS_PYTHON[jour] - debut_semaine.weekday()) % 7
    return debut_semaine + timedelta(days=decalage)


def _valider_brouillon(
    brouillon: _BrouillonSemaine,
    jours_disponibles: list[JourSemaine],
    nombre_seances: int,
) -> None:
    jours = [seance.jour for seance in brouillon.seances]
    if len(jours) != nombre_seances:
        raise ValueError("Le LLM doit proposer le nombre de seances demande.")
    if len(set(jours)) != len(jours):
        raise ValueError("Le LLM a propose plusieurs seances le meme jour.")
    if not set(jours).issubset(jours_disponibles):
        raise ValueError("Le LLM a propose un jour non disponible.")
    if any(
        "/km" in seance.description.lower()
        for seance in brouillon.seances
    ):
        raise ValueError("Les allures cibles sont ajoutees par les outils Python.")

def _calculer_volume_cible_et_regle(
    type_semaine: TypeSemaine,
    volume_base_km: float,
    dernier_volume_intense: float | None,
) -> tuple[float, str]:
    """Calcule le volume cible indicatif et la consigne textuelle associée."""
    if type_semaine == TypeSemaine.INTENSE:
        if dernier_volume_intense is None:
            cible = round(volume_base_km, 1)
            consigne = (
                f"Semaine intense initiale : vise un volume d'environ {cible:g} km "
                f"(base de départ : {volume_base_km:g} km)."
            )
        else:
            cible = round(dernier_volume_intense * 1.10, 1)
            consigne = (
                f"Semaine intense : augmente le volume d'environ +10 % par rapport à la "
                f"dernière semaine intense ({dernier_volume_intense:g} km -> cible ~{cible:g} km)."
                "Ne t'éloigne pas de + ou - 5 km par rapport à cette cible."
            )
        return cible, consigne

    base_ref = (
        dernier_volume_intense
        if dernier_volume_intense is not None
        else volume_base_km
    )

    if type_semaine == TypeSemaine.ASSIMILATION:
        cible = round(base_ref * 0.70, 1)
        consigne = (
            f"Semaine d'assimilation / récupération : baisse le volume d'environ 30 % "
            f"par rapport à la dernière semaine intense ({base_ref:g} km -> cible ~{cible:g} km)."
            "Ne t'éloigne pas de + ou - 5 km par rapport à cette cible."
        )
        return cible, consigne

    # TypeSemaine.AFFUTAGE
    cible = round(base_ref * 0.50, 1)
    consigne = (
        f"Semaine d'affûtage : baisse le volume d'environ 50 % par rapport à la "
        f"dernière semaine intense ({base_ref:g} km -> cible ~{cible:g} km)."
        "Ne t'éloigne pas de + ou - 5 km par rapport à cette cible."
    )
    return cible, consigne


def _construire_plan(
    profil: ProfilCoureur,
    debut: date,
    volume_base_km: float,
    call_structured: StructuredCaller,
    zones: ZonesAllure,
    message_utilisateur: str,
) -> Plan:
    nombre_semaines = _nombre_semaines(profil, debut)
    types_semaines = determiner_types_semaines(nombre_semaines)

    semaines: list[SemaineEntrainement] = []
    historique_semaines: list[dict[str, float | str | int]] = []
    dernier_volume_intense: float | None = None
    volume_precedent = volume_base_km

    for numero in range(1, nombre_semaines + 1):
        logger.warning("Semaine %s en cours de génération", numero)
        debut_semaine = debut + timedelta(days=(numero - 1) * 7)
        jours_disponibles = [
            jour for jour in profil.jours_preferes
            if profil.date_objectif is None
            or _date_seance(debut_semaine, jour) < profil.date_objectif
        ]
        nombre_seances = min(profil.seances_par_semaine, len(jours_disponibles))
        if not nombre_seances:
            raise ValueError("Aucune seance disponible avant la date objectif.")

        type_semaine = types_semaines[numero - 1]
        if numero == 1:
            volume_precedent = volume_base_km
        else:
            volume_precedent = calculer_volume_hebdomadaire(semaines[-1].seances)

        volume_cible_km, consigne_volume = _calculer_volume_cible_et_regle(
            type_semaine=type_semaine,
            volume_base_km=volume_base_km,
            dernier_volume_intense=dernier_volume_intense,
        )

        # Historique des 3 semaines précédentes (ou moins en début de plan)
        dernieres_semaines = historique_semaines[-3:]
        if dernieres_semaines:
            resume_historique = "\n".join(
                f"- Semaine {item['numero']} ({item['type_semaine']}) : {item['volume_km']:g} km"
                for item in dernieres_semaines
            )
        else:
            resume_historique = f"- Aucune semaine précédente (volume de base initial : {volume_base_km:g} km)"

        prompt = (
            "Propose une semaine de course à pied avec une description concrete et actionnable "
            "et des blocs structurés pour chaque séance. Respecte les jours disponibles, "
            "le nombre de séances et l'absence de séances intenses consécutives. "
            f"Il s'agit d'une semaine de type '{type_semaine.value}'. "
            f"{consigne_volume}\n"
            f"Historique des semaines précédentes :\n{resume_historique}\n"
            "Utilise uniquement une distance en mètres ou une durée en minutes par bloc, "
            "et indique les répétitions et la récupération entre répétitions. "
            "Les jours sont lundi, mardi, mercredi, jeudi, vendredi, samedi ou dimanche. "
            "Les types de séance sont footing, fractionne, allure_specifique, sortie_longue "
            "ou recuperation. Les rôles de bloc sont echauffement, corps, recuperation "
            "ou retour_au_calme ; les types de récupération sont trot, marche ou arret. "
            "Chaque séance contient 1 à 12 blocs et chaque bloc 1 à 100 répétitions. "
            "Distances et durées doivent être positives. La récupération entre répétitions "
            "exige une durée, un type et au moins deux répétitions. "
            "Ne fournis aucune allure cible : Python les attribue selon le type de séance. "
            "Ne propose aucune allure chiffrée dans la description.\n"
            f"Objectif: {profil.objectif.value}\n"
            f"Nombre de semaines restantes avant la course: {nombre_semaines - numero + 1}\n"
            f"Seances par semaine: {nombre_seances}\n"
            f"Jours preferes: {', '.join(jour.value for jour in jours_disponibles)}\n"
            f"Allures calculées par les outils (secondes/km): {zones.model_dump_json()}\n"
            f"Message: {message_utilisateur}"
        )

        seances: list[Seance] = []
        for tentative in range(3):
            try:
                extraction = call_structured(_ExtractionSemaine, prompt)
                brouillon = _BrouillonSemaine.model_validate(extraction.model_dump())
            except _ERREURS_PLAN_LLM as error:
                logger.exception("Echec de l'appel LLM ou du parsing du plan.")
                raise RuntimeError(
                    "La generation du plan est temporairement indisponible."
                ) from error

            _valider_brouillon(brouillon, jours_disponibles, nombre_seances)
            pattern = sorted(
                brouillon.seances,
                key=lambda seance: _JOURS_PYTHON[seance.jour],
            )
            seances = [
                _seance_depuis_blocs(
                    _date_seance(debut_semaine, seance.jour),
                    seance.type_seance, seance.blocs, zones,
                )
                for seance in pattern
            ]
            volume_reel = calculer_volume_hebdomadaire(seances)

            if (volume_cible_km - 10) <= volume_reel <= (volume_cible_km + 10):
                break

            logger.warning(
                "Volume de la semaine %s hors cible : %.2f km pour %.2f km (essai %s/3).",
                numero, volume_reel, volume_cible_km, tentative + 1,
            )

            prompt += (
                f"\nLe calcul Python de la proposition précédente donne {volume_reel:g} km "
                f"au total, au lieu de {volume_cible_km:g} km. "
                f"Distances calculées par séance : "
                f"{[(s.date.isoformat(), s.distance_km) for s in seances]}. "
                f"Proposition précédente : {brouillon.model_dump_json()}. "
                "Révise les blocs pour te rapprocher de la cible sans t'en éloigner strictement de + ou - 10 km."
            )
        else:
            raise ValueError(
                "Les blocs proposes ne correspondent pas au volume cible de la semaine; "
                "le plan ne peut pas etre genere sans nouvelle proposition."
            )

        semaines.append(
            SemaineEntrainement(
                numero=numero,
                type_semaine=type_semaine,
                seances=seances,
            )
        )

        if type_semaine == TypeSemaine.INTENSE:
            dernier_volume_intense = volume_reel

        historique_semaines.append({
            "numero": numero,
            "type_semaine": type_semaine.value,
            "volume_km": volume_reel,
        })
        volume_precedent = volume_reel

    plan = Plan(profil=profil, semaines=semaines)
    verification = verifier_recuperation(
        [seance for semaine in plan.semaines for seance in semaine.seances]
    )
    if not verification.autorisee:
        raise ValueError(
            "Le modele a propose des seances intenses consecutives; "
            "le plan n'a pas ete publie."
        )
    return plan

def _allures_blocs(
    blocs: list[BlocSeance], type_seance: TypeSeance, zones: ZonesAllure
) -> list[BlocSeance]:
    """Attribuer les allures exclusivement à partir des zones calculées."""
    resultat = []
    for bloc in blocs:
        if (
            bloc.role == RoleBloc.RECUPERATION
            and bloc.recup_type in {TypeRecuperation.MARCHE, TypeRecuperation.ARRET}
        ):
            allure = None
        elif bloc.role == RoleBloc.CORPS and type_seance == TypeSeance.FRACTIONNE:
            allure = zones.vma.allure_max_sec_km
        elif bloc.role == RoleBloc.CORPS and type_seance == TypeSeance.ALLURE_SPECIFIQUE:
            allure = zones.seuil.allure_max_sec_km
        else:
            allure = zones.endurance_fondamentale.allure_max_sec_km
        resultat.append(bloc.model_copy(update={"allure_cible_s_km": allure}))
    return resultat


def _seance_depuis_blocs(
    jour: date, type_seance: TypeSeance, blocs: list[BlocSeance], zones: ZonesAllure
) -> Seance:
    if not blocs:
        raise ValueError("Les blocs de la seance sont requis.")
    blocs_calcules = _allures_blocs(blocs, type_seance, zones)
    totaux = calculer_totaux_seance(
        blocs_calcules, zones.endurance_fondamentale.allure_max_sec_km
    )
    return Seance(
        date=jour,
        type_seance=type_seance,
        distance_km=totaux.distance_totale_km,
        duree_minutes=totaux.duree_totale_min,
        description=totaux.description,
        blocs=blocs_calcules,
    )


def creer_agent(
    structured_caller: StructuredCaller | None = None,
) -> Runnable[_AgentInput, AgentState]:
    """Build and compile the LangGraph plan-generation and adaptation workflow."""
    call_structured = structured_caller or _creer_caller_langchain()

    def route(state: AgentState) -> Literal["generer_plan", "adapter_semaine", "repondre"]:
        if state.plan is None:
            return "generer_plan"
        evaluation = evaluer_retour(
            state.retour_seance,
            state.message_utilisateur,
            [retour.rpe for retour in state.historique_retours],
        )
        if (
            state.retour_seance is not None
            or evaluation.alerte_sante.signal_detecte
            or evaluation.fatigue_detectee
        ):
            return "adapter_semaine"
        return "repondre"

    def generer_plan(state: AgentState) -> dict[str, object]:
        if state.profil is None:
            raise ValueError("Un profil coureur complet est necessaire pour creer un plan.")
        _nombre_semaines(state.profil, state.date_debut)
        zones = _calculer_zones_profil(state.profil)
        volume_base = state.profil.volume_actuel_km or state.volume_base_hebdomadaire_km
        if volume_base is None:
            raise ValueError("Le volume hebdomadaire actuel est nécessaire pour créer le plan.")
        plan = _construire_plan(
            state.profil,
            state.date_debut,
            volume_base,
            call_structured,
            zones,
            state.message_utilisateur,
        )
        semaine = plan.semaines[0]
        vma = state.profil.vma_kmh
        if vma is None and state.profil.record_recent is not None:
            vma = calculer_vma_depuis_record(state.profil.record_recent)
        if vma is None:
            raise ValueError("Une VMA ou un record recent est necessaire.")
        distance_objectif = {
            DistanceObjectif.CINQ_KM: 5.0,
            DistanceObjectif.DIX_KM: 10.0,
            DistanceObjectif.SEMI_MARATHON: 21.0975,
            DistanceObjectif.MARATHON: 42.195,
        }[state.profil.objectif]
        estimation = estimer_volume_hebdo(
            vma, distance_objectif, state.profil.temps_objectif_s, volume_base
        )
        reperes = []
        if estimation.repere_vma_km:
            bas, haut = estimation.repere_vma_km
            reperes.append(f"VMA : {bas:g}–{haut:g} km/semaine")
        if estimation.repere_objectif_km:
            bas, haut = estimation.repere_objectif_km
            reperes.append(f"pic lié à l'objectif : {bas:g}–{haut:g} km/semaine")
        response = ReponseAgent(
            action=ActionAgent.PLAN_GENERE,
            message=(
                f"Plan de {len(plan.semaines)} semaines genere. "
                f"Le volume de depart est de "
                f"{volume_base:g} km/semaine; "
                "allures et volumes sont calcules par les outils metier. "
                + (
                    "Ce volume est inférieur à 6 km par séance ; il est conservé "
                    "pour éviter une hausse brutale. "
                    if calculer_volume_hebdomadaire(semaine.seances) < len(semaine.seances) * 6
                    else ""
                ) +
                (
                    f"Repères non personnalisés : {'; '.join(reperes)} ; "
                    "ils ne constituent pas une prescription ni un volume de départ. "
                    if reperes else ""
                ) +
                "Utilise la date ISO de la seance comme identifiant de retour."
            ),
            plan=plan,
            semaine_courante=semaine,
            zones_allure=zones,
        )
        return {"plan": plan, "semaine_courante": semaine, "reponse": response}

    def adapter(state: AgentState) -> dict[str, object]:
        if state.plan is None:
            raise ValueError("Un plan existant est necessaire pour l'adapter.")
        retour = state.retour_seance
        semaine_cible = state.semaine_courante
        if retour is not None:
            semaine_cible = next(
                (
                    semaine
                    for semaine in state.plan.semaines
                    if any(
                        seance.date.isoformat() == retour.seance_id
                        for seance in semaine.seances
                    )
                ),
                None,
            )
        if semaine_cible is None:
            raise ValueError("La semaine a adapter est introuvable.")

        historique_rpe = [
            item.rpe
            for item in state.historique_retours
            if retour is None or item.seance_id != retour.seance_id
        ]
        adaptation = adapter_semaine(
            semaine_cible,
            retour,
            state.message_utilisateur,
            historique_rpe,
        )
        semaines_precedentes = [
            semaine
            for semaine in state.plan.semaines
            if semaine.numero < semaine_cible.numero
        ]
        
        updated_weeks = [
            adaptation.semaine if semaine.numero == semaine_cible.numero else semaine
            for semaine in state.plan.semaines
        ]
        plan = state.plan.model_copy(update={"semaines": updated_weeks}, deep=True)
        history = list(state.historique_retours)
        if retour is not None and not any(
            item.seance_id == retour.seance_id for item in history
        ):
            history.append(retour)

        if adaptation.evaluation.alerte_sante.signal_detecte:
            message = (
                "Douleur ou blessure signalee: reduis ou suspends temporairement "
                "l'entrainement et consulte un medecin ou un kinesitherapeute. "
                "La semaine restante a ete remplacee par de la recuperation."
            )
        elif adaptation.evaluation.fatigue_detectee:
            message = (
                "La semaine a ete allegee pour tenir compte de la fatigue; "
                "les seances intenses restantes sont remplacees par de la recuperation."
            )
        elif retour is not None and retour.statut == StatutSeance.SAUTEE:
            message = "La seance sautee a ete retiree; les autres seances ne sont pas decalees."
        elif retour is not None and retour.statut == StatutSeance.RACCOURCIE:
            message = "La distance de la seance raccourcie a ete ajustee au retour fourni."
        else:
            message = "Le retour a ete enregistre; la semaine reste inchangée."

        response = ReponseAgent(
            action=ActionAgent.SEMAINE_ADAPTEE,
            message=message,
            plan=plan,
            semaine_courante=adaptation.semaine,
            alerte_sante=adaptation.evaluation.alerte_sante,
        )
        return {
            "plan": plan,
            "semaine_courante": adaptation.semaine,
            "historique_retours": history,
            "reponse": response,
        }

    def repondre(state: AgentState) -> dict[str, object]:
        response = ReponseAgent(
            action=ActionAgent.INFORMATION,
            message=(
                "Aucun retour de seance, signal de fatigue ou signal de douleur "
                "a adapter. Fournis un retour ou une contrainte pour modifier le plan."
            ),
            plan=state.plan,
            semaine_courante=state.semaine_courante,
        )
        return {"reponse": response}

    workflow = StateGraph(AgentState)
    workflow.add_node("generer_plan", generer_plan)
    workflow.add_node("adapter_semaine", adapter)
    workflow.add_node("repondre", repondre)
    workflow.add_conditional_edges(
        START,
        route,
        {
            "generer_plan": "generer_plan",
            "adapter_semaine": "adapter_semaine",
            "repondre": "repondre",
        },
    )
    workflow.add_edge("generer_plan", END)
    workflow.add_edge("adapter_semaine", END)
    workflow.add_edge("repondre", END)
    return workflow.compile()


def executer_agent(
    state: AgentState,
    structured_caller: StructuredCaller | None = None,
) -> AgentState:
    """Invoke the graph and return its validated Pydantic state."""
    agent = creer_agent(structured_caller)
    result = agent.invoke(state.model_dump())
    return AgentState.model_validate(result)


class ChatAgentResult(Modele):
    """Validated chat response and the resulting plan state."""

    response: ChatResponse
    agent_state: AgentState


class _ChatGraphState(Modele):
    """State passed through the chat-specific LangGraph."""

    agent_state: AgentState
    message: ChatRequest
    historique: list[ChatMessage] = Field(default_factory=list)
    proposition: PropositionChat | None = None
    resultat: ChatAgentResult | None = None


def _risque_sante(message: str) -> bool:
    """Require clarification before any plan edit when pain/injury is mentioned."""
    return detecter_alerte_sante(message).signal_detecte


def _informations_profil_manquantes(
    profil: ProfilBrouillon | None,
) -> list[str]:
    """List the required profile details that prevent initial plan generation."""
    missing: list[str] = []
    if profil is None or profil.objectif is None:
        missing.append("l'objectif de course (5 km, 10 km, semi-marathon ou marathon)")
    if profil is None or (
        profil.date_objectif is None and profil.nombre_semaines is None
    ):
        missing.append("la date de l'objectif ou le nombre de semaines")
    if profil is None or profil.vma_kmh is None:
        record = profil.record_recent if profil is not None else None
        if record is None:
            missing.append("la VMA ou un record récent")
        elif record.distance_km is None or record.temps_secondes is None:
            missing.append("la distance et le temps du record récent")
    if profil is None or profil.seances_par_semaine is None:
        missing.append("le nombre de séances par semaine")
    if profil is None or profil.volume_actuel_km is None:
        missing.append("le volume de course actuel en kilomètres par semaine")
    if profil is None or not profil.jours_preferes:
        missing.append("les jours disponibles pour courir")
    return missing


def _construire_prompt_chat(
    state: AgentState,
    message: ChatRequest,
    historique: list[ChatMessage],
) -> str:
    """Build a bounded prompt with the current plan and recent conversation."""
    weeks = (
        [
            week
            for week in state.plan.semaines
            if state.semaine_courante is None
            or week.numero >= state.semaine_courante.numero
        ]
        if state.plan is not None
        else []
    )
    return (
        "Tu es un coach running prudent. Reponds en francais, simplement. "
        "Decide entre conseil pur, ajustement cible, creation_plan, ou clarification. "
        "Sans plan existant, propose creation_plan avec profil_initial uniquement "
        "si toutes les informations essentielles sont presentes: objectif, date "
        "ou duree, VMA ou record recent, volume de course actuel en km par semaine, "
        "nombre de seances et jours disponibles. "
        "Si l'utilisateur indique un temps objectif, renseigne temps_objectif_s ; "
        "il reste facultatif. "
        "Sinon, demande une clarification precise sur les informations manquantes "
        "et ne propose aucune modification. Avec un plan existant, ne le remplace "
        "jamais et ne le supprime jamais: propose seulement des changements cibles.\n"
        "Une demande de blessure, douleur, report incertain ou indisponibilite "
        "ambigue doit conduire a une clarification et aucun changement. "
        "Ne modifie que les dates explicitement concernees et les seances utiles "
        "a la demande; ne supprime jamais le plan ni ne reecris les semaines "
        "sans rapport. Les dates doivent rester dans la periode du plan. "
        "Les operations sont deplacer, alleger, remplacer, repos, ajouter. "
        "Respecte les jours sans deux seances intenses consecutives et ne depasse "
        "pas +10% de volume hebdomadaire hors semaine de reprise/affutage/"
        "assimilation. Ne propose aucune allure ou distance devinee; indique une "
        "distance seulement si l'utilisateur la demande ou si elle est deja dans "
        "le plan. Toutes les allures exprimees dans la reponse ou une description "
        "de seance doivent etre en m:ss/km, jamais en s/km. Une seance allegee, "
        "remplacee ou ajoutee doit inclure des blocs structures avec echauffement, "
        "repetitions, recuperation et retour au calme selon son type. Ne donne pas "
        "d'allure cible : Python la calcule et recalcule les totaux des blocs. Pour toute "
        "ambiguite, pose une question et n'inclus aucune modification.\n"
        f"Profil: {state.profil.model_dump_json() if state.profil is not None else 'aucun'}\n"
        f"Debut du plan: {state.date_debut.isoformat()}\n"
        f"Semaines pertinentes: {[week.model_dump(mode='json') for week in weeks]}\n"
        "Conversation recente: "
        f"{[message.model_dump(mode='json') for message in historique[-12:]]}\n"
        f"Demande: {message.message}"
    )


def _semaine_pour_date(state: AgentState, jour: date) -> SemaineEntrainement:
    """Find a plan week by its offset from the stored plan start date."""
    if state.plan is None:
        raise ValueError("Aucun plan n'est disponible.")
    delta_days = (jour - state.date_debut).days
    if delta_days < 0:
        raise ValueError("Une modification ne peut viser une date avant le plan.")
    numero = delta_days // 7 + 1
    semaine = next(
        (week for week in state.plan.semaines if week.numero == numero),
        None,
    )
    if semaine is None:
        raise ValueError("La date de modification est hors de la periode du plan.")
    if (
        state.semaine_courante is not None
        and numero < state.semaine_courante.numero
    ):
        raise ValueError("Une modification ne peut viser une semaine deja passee.")
    return semaine


def appliquer_modifications_chat(
    state: AgentState,
    modifications: list[ModificationSeance],
) -> tuple[Plan, SemaineEntrainement, list[Seance], str]:
    """Apply validated targeted changes to a copy of the active/future plan."""
    if state.plan is None:
        raise ValueError("Aucun plan n'est disponible pour un ajustement.")
    if not modifications:
        raise ValueError("La proposition d'ajustement est vide.")

    plan = state.plan.model_copy(deep=True)
    modifications_cibles: set[date] = set()
    nouvelles_dates: set[date] = set()
    descriptions: list[str] = []
    modified_sessions: list[Seance] = []
    semaines_modifiees: set[int] = set()
    zones = _calculer_zones_profil(plan.profil)

    for modification in modifications:
        manquants = modification.champs_manquants()
        if manquants:
            raise ValueError(
                f"Modification '{modification.action}' incomplete: "
                f"{', '.join(manquants)} manquant(s)."
            )
        cible_date = modification.date_seance
        if cible_date is not None:
            if cible_date in modifications_cibles:
                raise ValueError("Une seance ne peut etre modifiee deux fois.")
            modifications_cibles.add(cible_date)
            semaine = _semaine_pour_date(state, cible_date)
            seance = next(
                (item for item in semaine.seances if item.date == cible_date),
                None,
            )
            if seance is None:
                raise ValueError("La seance cible n'existe pas dans le plan.")
            semaine_copie = next(item for item in plan.semaines if item.numero == semaine.numero)
            cible = next(item for item in semaine_copie.seances if item.date == cible_date)
            semaines_modifiees.add(semaine.numero)

            if modification.action == ModificationType.DEPLACER:
                assert modification.nouvelle_date is not None
                semaine_destination = _semaine_pour_date(state, modification.nouvelle_date)
                if modification.nouvelle_date in nouvelles_dates:
                    raise ValueError("Plusieurs seances sont deplacees vers la meme date.")
                nouvelles_dates.add(modification.nouvelle_date)
                semaine_destination_copie = next(
                    item
                    for item in plan.semaines
                    if item.numero == semaine_destination.numero
                )
                if any(
                    item.date == modification.nouvelle_date
                    and item is not cible
                    for item in semaine_destination_copie.seances
                ):
                    raise ValueError("La nouvelle date contient deja une seance.")
                semaine_copie.seances.remove(cible)
                semaine_destination_copie.seances.append(cible)
                cible.date = modification.nouvelle_date
                semaines_modifiees.add(semaine_destination.numero)
                descriptions.append(
                    f"{cible_date.isoformat()} deplacee au {modification.nouvelle_date.isoformat()}"
                )
                modified_sessions.append(cible)
            elif modification.action == ModificationType.ALLEGER:
                assert modification.blocs is not None
                nouvelle = _seance_depuis_blocs(cible.date, cible.type_seance, modification.blocs, zones)
                if nouvelle.distance_km >= cible.distance_km:
                    raise ValueError("Un allegement doit reduire la distance prevue.")
                semaine_copie.seances[semaine_copie.seances.index(cible)] = nouvelle
                cible = nouvelle
                descriptions.append(
                    f"{cible_date.isoformat()} allegee a {cible.distance_km:g} km"
                )
            elif modification.action == ModificationType.REMPLACER:
                assert modification.type_seance is not None
                assert modification.blocs is not None
                nouvelle = _seance_depuis_blocs(cible.date, modification.type_seance, modification.blocs, zones)
                semaine_copie.seances[semaine_copie.seances.index(cible)] = nouvelle
                cible = nouvelle
                descriptions.append(f"{cible_date.isoformat()} remplacee")
            elif modification.action == ModificationType.REPOS:
                semaine_copie.seances.remove(cible)
                descriptions.append(f"{cible_date.isoformat()} remplacee par du repos")
            if modification.action != ModificationType.DEPLACER:
                modified_sessions.append(cible)
        else:
            assert modification.action == ModificationType.AJOUTER
            assert modification.nouvelle_date is not None
            assert modification.type_seance is not None
            assert modification.blocs is not None
            if modification.nouvelle_date in nouvelles_dates:
                raise ValueError("Plusieurs seances sont ajoutees a la meme date.")
            nouvelles_dates.add(modification.nouvelle_date)
            semaine = _semaine_pour_date(state, modification.nouvelle_date)
            semaine_copie = next(
                item for item in plan.semaines if item.numero == semaine.numero
            )
            new_session = _seance_depuis_blocs(
                modification.nouvelle_date, modification.type_seance,
                modification.blocs, zones,
            )
            semaine_copie.seances.append(new_session)
            semaines_modifiees.add(semaine.numero)
            modified_sessions.append(new_session)
            descriptions.append(
                f"seance ajoutee le {modification.nouvelle_date.isoformat()}"
            )

    if sum(len(week.seances) for week in plan.semaines) == 0:
        raise ValueError("L'ajustement ne peut pas effacer l'integralite du plan.")

    validated_plan = Plan.model_validate(plan.model_dump())
    all_dates = [
        session.date
        for week in validated_plan.semaines
        for session in week.seances
    ]
    if len(all_dates) != len(set(all_dates)):
        raise ValueError("Deux seances ne peuvent etre planifiees le meme jour.")
    for week in validated_plan.semaines:
        if not week.seances and week.numero in semaines_modifiees:
            raise ValueError("Une adaptation ne peut vider une semaine entiere.")
    verification = verifier_recuperation(
        [session for week in validated_plan.semaines for session in week.seances]
    )
    if not verification.autorisee:
        raise ValueError("L'ajustement cree deux seances intenses consecutives.")

    current_week = next(
        (
            week
            for week in validated_plan.semaines
            if state.semaine_courante is not None
            and week.numero == state.semaine_courante.numero
        ),
        validated_plan.semaines[0],
    )
    return validated_plan, current_week, modified_sessions, "; ".join(descriptions)


_ERREURS_LLM: tuple[type[BaseException], ...] = (
    ValidationError,
    OutputParserException,
    json.JSONDecodeError,
    httpx.HTTPError,
    OSError,
)
try:
    from google.api_core.exceptions import GoogleAPIError

    _ERREURS_LLM += (GoogleAPIError,)
except ImportError:  # pragma: no cover - optional provider dependency
    pass

try:
    from google.genai.errors import APIError as GoogleGenAIError

    _ERREURS_LLM += (GoogleGenAIError,)
except ImportError:  # pragma: no cover - optional provider dependency
    pass

_ERREURS_PLAN_LLM = (*_ERREURS_LLM, ValueError, TypeError, RuntimeError)


def _proposer_via_llm(
    call_structured: "StructuredCaller",
    prompt: str,
    message: str,
) -> PropositionChat:
    """Call the LLM and parse its proposal; degrade to a clarification on failure."""
    try:
        return PropositionChat.model_validate(call_structured(PropositionChat, prompt))
    except _ERREURS_LLM:
        logger.exception(
            "Echec de l'appel LLM ou du parsing de PropositionChat "
            "(message utilisateur tronque: %r).",
            message[:200],
        )
        return PropositionChat(
            intention=ChatIntent.CLARIFICATION,
            reponse=(
                "Je n'ai pas pu traiter ta demande correctement; ton plan n'a "
                "pas ete modifie."
            ),
            question_clarification="Peux-tu reformuler ta demande en la precisant ?",
        )


def executer_chat(
    state: AgentState,
    message: ChatRequest,
    historique: list[ChatMessage] | None = None,
    structured_caller: StructuredCaller | None = None,
) -> ChatAgentResult:
    """Run a structured LangGraph chat turn and safely apply plan changes."""
    call_structured = structured_caller or _creer_caller_langchain()
    initial = _ChatGraphState(
        agent_state=state,
        message=message,
        historique=historique or [],
    )

    def proposer(current: _ChatGraphState) -> dict[str, object]:
        if _risque_sante(current.message.message):
            proposal = PropositionChat(
                intention=ChatIntent.CLARIFICATION,
                reponse=(
                    "Par prudence, ne force pas et suspends les seances qui "
                    "provoquent la douleur. En cas de douleur aiguë ou de blessure, "
                    "consulte un medecin ou un kinesitherapeute."
                ),
                question_clarification=(
                    "Peux-tu preciser la douleur, son intensite et les seances "
                    "que tu souhaites reporter?"
                ),
            )
        else:
            prompt = _construire_prompt_chat(
                current.agent_state,
                current.message,
                current.historique,
            )
            proposal = _proposer_via_llm(call_structured, prompt, current.message.message)
        if current.agent_state.plan is None and proposal.intention == ChatIntent.AJUSTEMENT:
            proposal = PropositionChat(
                intention=ChatIntent.CLARIFICATION,
                reponse="Je n'ai pas encore de plan enregistré.",
                question_clarification=(
                    "Souhaites-tu créer un plan ? Pour le préparer, indique ton "
                    "objectif, ton niveau (VMA ou record récent), la durée visée, "
                    "le nombre de séances et tes jours disponibles."
                ),
            )
        elif (
            current.agent_state.plan is not None
            and proposal.intention == ChatIntent.CREATION_PLAN
        ):
            proposal = PropositionChat(
                intention=ChatIntent.CLARIFICATION,
                reponse="Je conserve ton plan actuel et ne le remplace pas.",
                question_clarification=(
                    "Souhaites-tu plutôt un ajustement ciblé de certaines séances ?"
                ),
            )
        return {"proposition": proposal}

    def appliquer(current: _ChatGraphState) -> dict[str, object]:
        proposal = current.proposition
        if proposal is None:
            raise ValueError("La proposition de chat est absente.")
        if proposal.intention == ChatIntent.CREATION_PLAN:
            if current.agent_state.plan is not None:
                raise ValueError(
                    "La creation initiale exige l'absence d'un plan existant."
                )
            missing = _informations_profil_manquantes(proposal.profil_initial)
            if missing:
                response = ChatResponse(
                    coach_message=(
                        f"{proposal.reponse}\n\nPour préparer ton plan, il me manque "
                        f"{'; '.join(missing)}. Peux-tu me préciser ces informations ?"
                    ),
                    plan_updated=False,
                    clarification_needed=True,
                )
                return {
                    "resultat": ChatAgentResult(
                        response=response,
                        agent_state=current.agent_state,
                    )
                }
            if proposal.profil_initial is None:
                raise ValueError("Le profil initial est requis apres verification.")
            try:
                profil = ProfilCoureur.model_validate(
                    proposal.profil_initial.model_dump(exclude_none=True)
                )
            except ValidationError as error:
                response = ChatResponse(
                    coach_message=(
                        f"{proposal.reponse}\n\nLes informations du profil sont "
                        "incohérentes. Peux-tu les vérifier et préciser les "
                        f"éléments manquants ? ({error})"
                    ),
                    plan_updated=False,
                    clarification_needed=True,
                )
                return {
                    "resultat": ChatAgentResult(
                        response=response,
                        agent_state=current.agent_state,
                    )
                }
            initial_state = current.agent_state.model_copy(
                update={
                    "profil": profil,
                    "message_utilisateur": current.message.message,
                    "plan": None,
                    "semaine_courante": None,
                    "reponse": None,
                },
                deep=True,
            )
            generated_state = executer_agent(
                initial_state,
                structured_caller=call_structured,
            )
            plan = generated_state.plan
            current_week = generated_state.semaine_courante
            if plan is None or current_week is None:
                raise ValueError("La generation n'a pas produit de plan exploitable.")
            response = ChatResponse(
                coach_message=(
                    f"{proposal.reponse}\n\n{generated_state.reponse.message}"
                    if generated_state.reponse is not None
                    else proposal.reponse
                ),
                plan_updated=True,
                changes_summary=(
                    f"Plan initial de {len(plan.semaines)} semaines créé; "
                    "la première semaine est prête."
                ),
                modified_sessions=current_week.seances,
            )
            return {
                "resultat": ChatAgentResult(
                    response=response,
                    agent_state=generated_state,
                )
            }
        if proposal.intention != ChatIntent.AJUSTEMENT:
            question = (
                f"\n{proposal.question_clarification}"
                if proposal.question_clarification
                else ""
            )
            response = ChatResponse(
                coach_message=f"{proposal.reponse}{question}",
                plan_updated=False,
                clarification_needed=(
                    proposal.intention == ChatIntent.CLARIFICATION
                ),
            )
            return {
                "resultat": ChatAgentResult(
                    response=response,
                    agent_state=current.agent_state,
                )
            }

        try:
            plan, current_week, modified, summary = appliquer_modifications_chat(
                current.agent_state,
                proposal.modifications,
            )
        except ValueError as error:
            response = ChatResponse(
                coach_message=(
                    "Je ne peux pas appliquer cet ajustement sans risquer "
                    f"de perturber le plan ({error}). Peux-tu preciser ta demande?"
                ),
                plan_updated=False,
                clarification_needed=True,
            )
            return {
                "resultat": ChatAgentResult(
                    response=response,
                    agent_state=current.agent_state,
                )
            }

        updated_state = current.agent_state.model_copy(
            update={
                "plan": plan,
                "semaine_courante": current_week,
                "message_utilisateur": current.message.message,
            },
            deep=True,
        )
        response = ChatResponse(
            coach_message=proposal.reponse,
            plan_updated=True,
            changes_summary=summary,
            modified_sessions=modified,
        )
        return {
            "resultat": ChatAgentResult(
                response=response,
                agent_state=updated_state,
            )
        }

    workflow = StateGraph(_ChatGraphState)
    workflow.add_node("proposer", proposer)
    workflow.add_node("appliquer", appliquer)
    workflow.add_edge(START, "proposer")
    workflow.add_edge("proposer", "appliquer")
    workflow.add_edge("appliquer", END)
    result = workflow.compile().invoke(initial.model_dump())
    return ChatAgentResult.model_validate(result["resultat"])
