"""Tests for the LangGraph workflow with a deterministic structured LLM stub."""

from datetime import date
import re

import pytest
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.agent import (
    ActionAgent,
    AgentState,
    _BrouillonSeance,
    _BrouillonSemaine,
    _ExtractionSemaine,
    _creer_caller_langchain,
    creer_agent,
)
from app.models import (
    DistanceObjectif,
    BlocSeance,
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


def _brouillon(volume: float = 18) -> _BrouillonSemaine:
    dizaines = round(volume * 100)
    distances = [dizaines // 3 * 10, dizaines // 3 * 10, (dizaines - 2 * (dizaines // 3)) * 10]
    return _BrouillonSemaine(
        seances=[
            _BrouillonSeance(
                jour=JourSemaine.LUNDI,
                type_seance=TypeSeance.FOOTING,
                description="Footing facile",
                blocs=[BlocSeance(role="corps", distance_m=distances[0])],
            ),
            _BrouillonSeance(
                jour=JourSemaine.MERCREDI,
                type_seance=TypeSeance.FRACTIONNE,
                description=(
                    "Échauffement 15 min + 2 x 6 x 400 m "
                    "(récupération 45 s trot) + retour au calme 10 min"
                ),
                blocs=[BlocSeance(role="corps", distance_m=distances[1])],
            ),
            _BrouillonSeance(
                jour=JourSemaine.VENDREDI,
                type_seance=TypeSeance.SORTIE_LONGUE,
                description="Sortie longue",
                blocs=[BlocSeance(role="corps", distance_m=distances[2])],
            ),
        ]
    )


def _caller(schema: type[BaseModel], prompt: str) -> BaseModel:
    assert "description concrete et actionnable" in prompt
    if schema is _ExtractionSemaine:
        match = re.search(r"semaine est ([\d.]+) km", prompt)
        assert match is not None
        if "Seances par semaine: 1" in prompt:
            return _BrouillonSemaine(seances=[
                _BrouillonSeance(
                    jour=JourSemaine.LUNDI, type_seance=TypeSeance.FOOTING,
                    description="Footing", blocs=[
                        BlocSeance(role="corps", distance_m=int(float(match.group(1)) * 1000))
                    ],
                )
            ])
        return _brouillon(float(match.group(1)))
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
    assert all(session.blocs for session in result.semaine_courante.seances)
    assert result.plan.semaines[3].type_semaine == TypeSemaine.AFFUTAGE


def test_generation_schema_leger_et_calculs_python(monkeypatch: pytest.MonkeyPatch) -> None:
    schemas: list[dict[str, object]] = []

    class FakeStructuredModel:
        def invoke(self, messages: list[BaseMessage]) -> dict[str, object]:
            return {"seances": [{
                "jour": "lundi", "type_seance": "footing", "description": "Footing",
                "blocs": [{
                    "role": "corps", "repetitions": 3, "distance_m": 2000,
                    "recup_duree_s": 60, "recup_type": "arret",
                }],
            }]}

    class FakeModel:
        def with_structured_output(self, schema: type[BaseModel]) -> FakeStructuredModel:
            assert schema is _ExtractionSemaine
            schemas.append(schema.model_json_schema())
            return FakeStructuredModel()

    monkeypatch.setattr("langchain.chat_models.init_chat_model", lambda *a, **kw: FakeModel())
    profil = ProfilCoureur(
        objectif="marathon", nombre_semaines=1, vma_kmh=16.5,
        temps_objectif_s=11700, seances_par_semaine=1,
        jours_preferes=["lundi"], volume_actuel_km=6,
    )
    state = AgentState(profil=profil, date_debut=date(2026, 1, 5))
    result = AgentState.model_validate(
        creer_agent(_creer_caller_langchain()).invoke(state.model_dump())
    )

    schema_json = str(schemas[0])
    for constraint in ("minimum", "maximum", "minLength", "maxLength", "pattern", "enum"):
        assert constraint not in schema_json
    assert "allure_cible_s_km" not in schema_json
    assert result.semaine_courante is not None
    assert result.reponse is not None and result.reponse.zones_allure is not None
    seance = result.semaine_courante.seances[0]
    allure = result.reponse.zones_allure.endurance_fondamentale.allure_max_sec_km
    assert seance.distance_km == 6
    assert seance.duree_minutes == pytest.approx(round((6 * allure + 120) / 60, 2))
    assert seance.blocs is not None and seance.blocs[0].allure_cible_s_km == allure
    assert "total 6 km" in seance.description
    assert "50–65 km/semaine" in result.reponse.message
    assert "70–90 km/semaine" in result.reponse.message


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


def test_agent_utilise_volume_actuel_et_progresse_sans_saut() -> None:
    profil = _profil().model_copy(update={
        "volume_actuel_km": 55,
        "nombre_semaines": 8,
        "objectif": DistanceObjectif.MARATHON,
        "vma_kmh": 16.5,
        "temps_objectif_s": 11700,
    })
    state = AgentState(
        profil=profil, date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=18,
    )
    result = AgentState.model_validate(creer_agent(_caller).invoke(state.model_dump()))
    assert result.plan is not None
    assert result.reponse is not None
    assert "50–65 km/semaine" in result.reponse.message
    assert "70–90 km/semaine" in result.reponse.message
    volumes = [round(sum(s.distance_km for s in w.seances), 2) for w in result.plan.semaines]
    assert volumes[0] == 55
    assert volumes[3] == pytest.approx(volumes[2] * 0.8, abs=0.02)
    for index in (1, 2, 4, 5):
        assert 1.08 <= volumes[index] / volumes[index - 1] <= 1.10


def test_agent_signale_volume_actuel_faible_sans_l_augmenter() -> None:
    profil = _profil().model_copy(update={"volume_actuel_km": 15})
    state = AgentState(profil=profil, date_debut=date(2026, 1, 5))
    result = AgentState.model_validate(creer_agent(_caller).invoke(state.model_dump()))
    assert result.reponse is not None
    assert "inférieur à 6 km par séance" in result.reponse.message
    assert result.semaine_courante is not None
    assert sum(s.distance_km for s in result.semaine_courante.seances) == 15


def test_agent_ignore_distance_approximation_llm_et_refuse_depassement() -> None:
    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        brouillon = _brouillon(18)
        brouillon.seances[0].distance_km = 2.7
        return brouillon

    state = AgentState(profil=_profil(), date_debut=date(2026, 1, 5), volume_base_hebdomadaire_km=18)
    # En affûtage la cible chute ; une proposition inchangée sort de la marge.
    with pytest.raises(ValueError, match="volume cible"):
        creer_agent(caller).invoke(state.model_dump())
    one_week = state.model_copy(update={"profil": _profil().model_copy(update={"nombre_semaines": 1})})
    result = AgentState.model_validate(creer_agent(caller).invoke(one_week.model_dump()))
    assert result.semaine_courante is not None
    assert result.semaine_courante.seances[0].distance_km == 6


def _generer_une_semaine(volumes: list[float]) -> tuple[AgentState, list[str]]:
    """Generate one week targeting 18 km from successive LLM proposals."""
    prompts: list[str] = []

    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        prompts.append(prompt)
        return _brouillon(volumes[len(prompts) - 1])

    profil = _profil().model_copy(update={"nombre_semaines": 1})
    state = AgentState(profil=profil, date_debut=date(2026, 1, 5), volume_base_hebdomadaire_km=18)
    result = AgentState.model_validate(creer_agent(caller).invoke(state.model_dump()))
    return result, prompts


@pytest.mark.parametrize("volume", [16.2, 19.8])
def test_agent_accepte_dix_pourcent_d_ecart_sans_retry(
    volume: float, caplog: pytest.LogCaptureFixture
) -> None:
    result, prompts = _generer_une_semaine([volume])
    assert len(prompts) == 1
    assert result.semaine_courante is not None
    assert sum(s.distance_km for s in result.semaine_courante.seances) == pytest.approx(volume)
    assert not caplog.records


@pytest.mark.parametrize("volume", [14.4, 21.6])
def test_agent_corrige_vingt_pourcent_d_ecart_au_retry(
    volume: float, caplog: pytest.LogCaptureFixture
) -> None:
    result, prompts = _generer_une_semaine([volume, 18])
    assert len(prompts) == 2
    assert f"{volume:g} km au total, au lieu de 18 km" in prompts[1]
    assert "±15 %, soit de 15.3 à 20.7 km" in prompts[1]
    assert result.semaine_courante is not None
    assert sum(s.distance_km for s in result.semaine_courante.seances) == 18
    assert [r.levelname for r in caplog.records] == ["WARNING"]


def test_agent_rejette_apres_deux_tentatives_hors_marge(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="volume cible"):
        _generer_une_semaine([21.6, 21.6])
    assert [r.levelname for r in caplog.records] == ["WARNING", "ERROR"]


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


def test_agent_accepte_un_retour_sur_une_semaine_deja_au_dessus_de_dix_pourcent() -> None:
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
                    blocs=[BlocSeance(role="corps", distance_m=1000)],
                )
            ]
        )

    state = AgentState(
        profil=_profil(),
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=18,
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

    state = AgentState(profil=_profil(), date_debut=date(2026, 1, 5), volume_base_hebdomadaire_km=18)

    with pytest.raises(ValueError, match="allures cibles"):
        creer_agent(pace_caller).invoke(state.model_dump())
