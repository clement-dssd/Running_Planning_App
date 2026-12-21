"""Tests for the LangGraph workflow with a deterministic structured LLM stub."""

from datetime import date

import pytest
from pydantic import BaseModel

from app.agent import (
    ActionAgent,
    AgentState,
    _BrouillonSeance,
    _BrouillonSemaine,
    creer_agent,
)
from app.models import (
    DistanceObjectif,
    JourSemaine,
    ProfilCoureur,
    RecordRecent,
    RetourSeance,
    StatutSeance,
    TypeSeance,
    TypeSemaine,
)


def _profil() -> ProfilCoureur:
    return ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=4,
        vma_kmh=15,
        seances_par_semaine=3,
        jours_preferes=[
            JourSemaine.LUNDI,
            JourSemaine.MERCREDI,
            JourSemaine.VENDREDI,
        ],
    )


def _brouillon() -> _BrouillonSemaine:
    return _BrouillonSemaine(
        seances=[
            _BrouillonSeance(
                jour=JourSemaine.LUNDI,
                type_seance=TypeSeance.FOOTING,
                description="Footing facile",
            ),
            _BrouillonSeance(
                jour=JourSemaine.MERCREDI,
                type_seance=TypeSeance.FRACTIONNE,
                description=(
                    "Échauffement 15 min + 2 x 6 x 400 m "
                    "(récupération 45 s trot) + retour au calme 10 min"
                ),
            ),
            _BrouillonSeance(
                jour=JourSemaine.VENDREDI,
                type_seance=TypeSeance.SORTIE_LONGUE,
                description="Sortie longue",
            ),
        ]
    )


def _caller(schema: type[BaseModel], prompt: str) -> BaseModel:
    assert "description concrete et actionnable" in prompt
    if schema is _BrouillonSemaine:
        return _brouillon()
    raise AssertionError(f"Schema inattendu: {schema.__name__}")


def _creer_plan() -> AgentState:
    state = AgentState(
        profil=_profil(),
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=18,
    )
    return AgentState.model_validate(creer_agent(_caller).invoke(state.model_dump()))


def test_agent_genere_plan_et_calcule_distances_et_allures() -> None:
    result = _creer_plan()
    assert result.plan is not None
    assert result.reponse is not None
    assert result.reponse.action == ActionAgent.PLAN_GENERE
    assert len(result.plan.semaines) == 4
    assert result.semaine_courante is not None
    assert sum(session.distance_km for session in result.semaine_courante.seances) == 18
    assert all("/km" in session.description for session in result.semaine_courante.seances)
    assert all("s/km" not in session.description for session in result.semaine_courante.seances)
    assert "km à EF " in result.semaine_courante.seances[0].description
    assert "2 x 6 x 400 m" in result.semaine_courante.seances[1].description
    assert "récupération 45 s trot" in result.semaine_courante.seances[1].description
    assert "retour au calme 10 min" in result.semaine_courante.seances[1].description
    assert result.plan.semaines[3].type_semaine == TypeSemaine.AFFUTAGE


def test_agent_calcule_les_allures_depuis_un_record() -> None:
    profil = ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=1,
        record_recent=RecordRecent(distance_km=5, temps_secondes=1500),
        seances_par_semaine=3,
        jours_preferes=[
            JourSemaine.LUNDI,
            JourSemaine.MERCREDI,
            JourSemaine.VENDREDI,
        ],
    )
    state = AgentState(
        profil=profil,
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=18,
    )

    result = AgentState.model_validate(creer_agent(_caller).invoke(state.model_dump()))

    assert result.reponse is not None
    assert result.reponse.zones_allure is not None
    assert result.reponse.zones_allure.vma.allure_min_sec_km == 277


def test_agent_adapte_seance_sautee_et_douleur_avec_garde_fou() -> None:
    initial = _creer_plan()
    assert initial.plan is not None
    assert initial.semaine_courante is not None
    initial.historique_retours = [
        RetourSeance(
            seance_id="2026-01-02",
            statut=StatutSeance.FAITE,
            rpe=9,
        )
    ]
    initial.retour_seance = RetourSeance(
        seance_id="2026-01-05",
        statut=StatutSeance.SAUTEE,
        rpe=9,
        note_libre="douleur aiguë au mollet",
    )

    result = AgentState.model_validate(creer_agent(_caller).invoke(initial.model_dump()))

    assert result.reponse is not None
    assert result.reponse.action == ActionAgent.SEMAINE_ADAPTEE
    assert result.reponse.alerte_sante is not None
    assert result.reponse.alerte_sante.consulter_professionnel
    assert "medecin ou un kinesitherapeute" in result.reponse.message
    assert result.semaine_courante is not None
    assert all(session.date.isoformat() != "2026-01-05" for session in result.semaine_courante.seances)
    assert all(session.type_seance == TypeSeance.RECUPERATION for session in result.semaine_courante.seances)
    assert len(result.historique_retours) == 2


def test_agent_adapte_la_semaine_en_cas_de_fatigue() -> None:
    initial = _creer_plan()
    assert initial.plan is not None
    initial.retour_seance = RetourSeance(
        seance_id="2026-01-05",
        statut=StatutSeance.FAITE,
        rpe=8,
        note_libre="fatigue importante",
    )

    result = AgentState.model_validate(creer_agent(_caller).invoke(initial.model_dump()))

    assert result.semaine_courante is not None
    assert result.semaine_courante.seances[1].type_seance == TypeSeance.RECUPERATION
    assert result.semaine_courante.seances[1].distance_km < 6
    assert result.reponse is not None
    assert "fatigue" in result.reponse.message


def test_agent_reduit_davantage_apres_deux_rpe_eleves() -> None:
    initial = _creer_plan()
    assert initial.semaine_courante is not None
    distance_prevue = initial.semaine_courante.seances[1].distance_km
    initial.historique_retours = [
        RetourSeance(
            seance_id="2026-01-02",
            statut=StatutSeance.FAITE,
            rpe=9,
        )
    ]
    initial.retour_seance = RetourSeance(
        seance_id="2026-01-05",
        statut=StatutSeance.FAITE,
        rpe=9,
        note_libre="fatigue",
    )

    result = AgentState.model_validate(creer_agent(_caller).invoke(initial.model_dump()))

    assert result.semaine_courante is not None
    assert result.semaine_courante.seances[1].distance_km == pytest.approx(
        round(distance_prevue * 0.7, 1)
    )


def test_agent_n_accepte_un_saut_de_charge_qu_avec_validation_explicite() -> None:
    initial = _creer_plan()
    assert initial.plan is not None
    semaine = initial.plan.semaines[1].model_copy(deep=True)
    for seance in semaine.seances:
        seance.distance_km = 10
    semaines = [*initial.plan.semaines]
    semaines[1] = semaine
    initial.plan = initial.plan.model_copy(update={"semaines": semaines}, deep=True)
    initial.semaine_courante = semaine
    initial.retour_seance = RetourSeance(
        seance_id=semaine.seances[0].date.isoformat(),
        statut=StatutSeance.FAITE,
        rpe=5,
    )

    with pytest.raises(ValueError, match="validation explicite"):
        creer_agent(_caller).invoke(initial.model_dump())

    initial.validation_explicite_charge = True
    result = AgentState.model_validate(creer_agent(_caller).invoke(initial.model_dump()))

    assert result.reponse is not None
    assert result.reponse.action == ActionAgent.SEMAINE_ADAPTEE


def test_agent_adapte_un_signal_de_douleur_sans_retour_seance() -> None:
    initial = _creer_plan()
    initial.message_utilisateur = "Je ressens une douleur au genou."

    result = AgentState.model_validate(creer_agent(_caller).invoke(initial.model_dump()))

    assert result.reponse is not None
    assert result.reponse.alerte_sante is not None
    assert result.reponse.alerte_sante.signal_detecte
    assert result.semaine_courante is not None
    assert all(session.type_seance == TypeSeance.RECUPERATION for session in result.semaine_courante.seances)


def test_agent_refuse_un_brouillon_avec_jours_non_disponibles() -> None:
    def invalid_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        return _BrouillonSemaine(
            seances=[
                _BrouillonSeance(
                    jour=JourSemaine.DIMANCHE,
                    type_seance=TypeSeance.FOOTING,
                    description="Footing",
                )
            ]
        )

    state = AgentState(
        profil=_profil(),
        date_debut=date(2026, 1, 5),
    )
    with pytest.raises(ValueError, match="nombre de seances"):
        creer_agent(invalid_caller).invoke(state.model_dump())


def test_agent_planifie_avant_la_date_objectif() -> None:
    profil = ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        date_objectif=date(2026, 1, 7),
        vma_kmh=15,
        seances_par_semaine=3,
        jours_preferes=[
            JourSemaine.LUNDI,
            JourSemaine.MERCREDI,
            JourSemaine.VENDREDI,
        ],
    )
    state = AgentState(
        profil=profil,
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=18,
    )

    result = AgentState.model_validate(creer_agent(_caller).invoke(state.model_dump()))

    assert result.plan is not None
    assert len(result.plan.semaines) == 1
    assert [session.date for session in result.plan.semaines[0].seances] == [
        date(2026, 1, 5)
    ]
    assert sum(session.distance_km for session in result.plan.semaines[0].seances) == 6


def test_agent_refuse_allures_cibles_proposees_par_le_llm() -> None:
    def pace_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        draft = _brouillon()
        draft.seances[0].description = "Footing à 4:30/km"
        return draft

    state = AgentState(profil=_profil(), date_debut=date(2026, 1, 5))

    with pytest.raises(ValueError, match="allures cibles"):
        creer_agent(pace_caller).invoke(state.model_dump())
