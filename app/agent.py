"""LangGraph workflow for creating and adapting running plans."""

import math
import os
from collections.abc import Callable
from datetime import date, timedelta
from enum import StrEnum
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.models import (
    AlerteSante,
    JourSemaine,
    Modele,
    Plan,
    ProfilCoureur,
    RetourSeance,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeSeance,
    ZonesAllure,
)
from app.tools.running_calc import (
    adapter_semaine,
    calculer_allures,
    calculer_allures_depuis_record,
    calculer_volume_cible,
    calculer_volume_hebdomadaire,
    evaluer_retour,
    repartir_volume,
    verifier_progression_volume,
    verifier_recuperation,
)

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

    profil: ProfilCoureur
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
    volume_base_hebdomadaire_km: float = Field(
        default=15,
        gt=0,
        allow_inf_nan=False,
        description="Volume de depart prudent en km/semaine, ajustable par l'appelant.",
    )


class _BrouillonSeance(Modele):
    """LLM-generated session kind and short, non-numerical title."""

    jour: JourSemaine
    type_seance: TypeSeance
    description: str = Field(min_length=1, max_length=350)


class _BrouillonSemaine(Modele):
    """One weekly pattern; distance and pace are intentionally excluded."""

    seances: list[_BrouillonSeance] = Field(min_length=1, max_length=7)


class _AgentInput(TypedDict):
    profil: ProfilCoureur
    plan: Plan | None
    semaine_courante: SemaineEntrainement | None
    historique_retours: list[RetourSeance]
    retour_seance: RetourSeance | None
    message_utilisateur: str
    reponse: ReponseAgent | None
    date_debut: date
    volume_base_hebdomadaire_km: float
    validation_explicite_charge: bool


def _creer_caller_langchain() -> StructuredCaller:
    """Create a lazy structured-output caller configured from the environment."""
    model: BaseChatModel | None = None

    def call(schema: type[BaseModel], prompt: str) -> BaseModel:
        nonlocal model
        if model is None:
            provider = os.getenv("LLM_PROVIDER", "google_genai").strip()
            model_name = os.getenv("LLM_MODEL", "gemini-2.5-flash-lite").strip()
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
                        "Tu proposes uniquement la structure des seances. "
                        "Ne calcule ni distance, ni allure, ni charge."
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


def _date_seance(debut_semaine: date, jour: JourSemaine) -> date:
    decalage = (_JOURS_PYTHON[jour] - debut_semaine.weekday()) % 7
    return debut_semaine + timedelta(days=decalage)


def _valider_brouillon(
    brouillon: _BrouillonSemaine,
    profil: ProfilCoureur,
) -> None:
    jours = [seance.jour for seance in brouillon.seances]
    if len(jours) != profil.seances_par_semaine:
        raise ValueError("Le LLM doit proposer le nombre de seances demande.")
    if len(set(jours)) != len(jours):
        raise ValueError("Le LLM a propose plusieurs seances le meme jour.")
    if not set(jours).issubset(profil.jours_preferes):
        raise ValueError("Le LLM a propose un jour non disponible.")
    if any(
        any(caractere.isdigit() for caractere in seance.description)
        for seance in brouillon.seances
    ):
        raise ValueError("Les descriptions du LLM ne doivent pas contenir de valeurs numeriques.")


def _construire_plan(
    profil: ProfilCoureur,
    debut: date,
    volume_base_km: float,
    brouillon: _BrouillonSemaine,
    zones: ZonesAllure,
) -> Plan:
    _valider_brouillon(brouillon, profil)
    nombre_semaines = _nombre_semaines(profil, debut)
    semaines: list[SemaineEntrainement] = []
    volume_precedent = volume_base_km

    for numero in range(1, nombre_semaines + 1):
        debut_semaine = debut + timedelta(days=(numero - 1) * 7)
        pattern = sorted(
            brouillon.seances,
            key=lambda seance: _JOURS_PYTHON[seance.jour],
        )
        seances_actives = [
            seance
            for seance in pattern
            if _date_seance(debut_semaine, seance.jour) >= debut
            and (
                profil.date_objectif is None
                or _date_seance(debut_semaine, seance.jour) < profil.date_objectif
            )
        ]
        if not seances_actives:
            raise ValueError("Aucune seance disponible avant la date objectif.")
        cible = calculer_volume_cible(
            volume_base_km,
            volume_precedent,
            numero,
            nombre_semaines,
            fraction_semaine=len(seances_actives) / len(pattern),
        )
        repartition = repartir_volume(
            cible.volume_km,
            [seance.type_seance for seance in seances_actives],
        )
        seances = [
            Seance(
                date=_date_seance(debut_semaine, seance.jour),
                type_seance=seance.type_seance,
                distance_km=distance,
                description=_description_avec_allure(
                    seance.description,
                    seance.type_seance,
                    zones,
                ),
            )
            for seance, distance in zip(
                seances_actives,
                repartition.distances_km,
                strict=True,
            )
        ]
        semaines.append(
            SemaineEntrainement(
                numero=numero,
                type_semaine=cible.type_semaine,
                seances=seances,
            )
        )
        volume_precedent = calculer_volume_hebdomadaire(seances)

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


def _description_avec_allure(
    description: str,
    type_seance: TypeSeance,
    zones: ZonesAllure,
) -> str:
    if type_seance == TypeSeance.FRACTIONNE:
        label = "VMA"
        plage = zones.vma
    elif type_seance == TypeSeance.ALLURE_SPECIFIQUE:
        label = "seuil"
        plage = zones.seuil
    else:
        label = "EF"
        plage = zones.endurance_fondamentale
    allure = f"{label}: {plage.allure_min_sec_km}-{plage.allure_max_sec_km} s/km"
    return f"{description[:400]} (allure calculee: {allure})."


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
        _nombre_semaines(state.profil, state.date_debut)
        if state.profil.vma_kmh is not None:
            zones = calculer_allures(state.profil.vma_kmh)
        elif state.profil.record_recent is not None:
            zones = calculer_allures_depuis_record(state.profil.record_recent)
        else:
            raise ValueError("Une VMA ou un record recent est necessaire.")
        prompt = (
            "Propose un modele hebdomadaire pour ce profil de course a pied. "
            "Respecte strictement les jours preferes et le nombre de seances. "
            "Alterne footing, fractionne, allure specifique, sortie longue et "
            "recuperation selon le niveau et l'objectif. Evite deux seances "
            "intenses consecutives. Pour chaque seance, donne uniquement le jour, "
            "le type et une description courte sans chiffres, distance, duree, "
            "allure ou volume. Les calculs seront faits par les outils Python.\n"
            f"Objectif: {state.profil.objectif.value}\n"
            f"Seances par semaine: {state.profil.seances_par_semaine}\n"
            "Jours preferes: "
            f"{', '.join(jour.value for jour in state.profil.jours_preferes)}\n"
            f"Message: {state.message_utilisateur}"
        )
        brouillon = _BrouillonSemaine.model_validate(
            call_structured(_BrouillonSemaine, prompt)
        )
        plan = _construire_plan(
            state.profil,
            state.date_debut,
            state.volume_base_hebdomadaire_km,
            brouillon,
            zones,
        )
        semaine = plan.semaines[0]
        response = ReponseAgent(
            action=ActionAgent.PLAN_GENERE,
            message=(
                f"Plan de {len(plan.semaines)} semaines genere. "
                f"Le volume de depart est de "
                f"{state.volume_base_hebdomadaire_km:g} km/semaine; "
                "allures et volumes sont calcules par les outils metier. "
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
        if semaines_precedentes:
            precedente = max(semaines_precedentes, key=lambda semaine: semaine.numero)
            progression = verifier_progression_volume(
                calculer_volume_hebdomadaire(precedente.seances),
                calculer_volume_hebdomadaire(adaptation.semaine.seances),
                type_semaine=adaptation.semaine.type_semaine,
                validation_explicite=state.validation_explicite_charge,
            )
            if not progression.autorisee:
                raise ValueError(
                    "L'adaptation depasse le plafond de progression hebdomadaire "
                    "et requiert une validation explicite."
                )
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
