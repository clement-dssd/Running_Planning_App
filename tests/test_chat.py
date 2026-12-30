"""Tests for structured running-coach chat and safe plan adjustments."""

from datetime import date
import re

import pytest
from langchain_core.messages import BaseMessage
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from pydantic import BaseModel

from app.agent import (
    AgentState,
    ChatAgentResult,
    _ExtractionSemaine,
    _creer_caller_langchain,
    _risque_sante,
    executer_chat,
)
from app.main import create_app
from app.models import (
    BlocSeance,
    ChatHistoryResponse,
    ChatIntent,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    DistanceObjectif,
    JourSemaine,
    ModificationSeance,
    ModificationType,
    Plan,
    ProfilBrouillon,
    ProfilCoureur,
    PropositionChat,
    Seance,
    SemaineEntrainement,
    TypeSeance,
)
from app.storage import SQLiteStorage


def _plan() -> Plan:
    profil = ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=4,
        vma_kmh=14,
        seances_par_semaine=2,
        jours_preferes=[JourSemaine.LUNDI, JourSemaine.JEUDI],
    )
    semaines = [
        SemaineEntrainement(
            numero=numero,
            seances=[
                Seance(
                    date=date(2026, 1, 5 + 7 * (numero - 1)),
                    type_seance=TypeSeance.FOOTING,
                    distance_km=5,
                    description=f"Footing semaine {numero}",
                ),
                Seance(
                    date=date(2026, 1, 8 + 7 * (numero - 1)),
                    type_seance=TypeSeance.SORTIE_LONGUE,
                    distance_km=4,
                    description=f"Sortie longue semaine {numero}",
                ),
            ],
        )
        for numero in range(1, 5)
    ]
    return Plan(profil=profil, semaines=semaines)


def _state() -> AgentState:
    plan = _plan()
    return AgentState(
        profil=plan.profil,
        plan=plan,
        semaine_courante=plan.semaines[1],
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=9,
    )


def _caller_for(proposal: PropositionChat):
    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        assert schema is PropositionChat
        assert "Semaines pertinentes" in prompt
        return proposal

    return caller


def test_chat_advice_does_not_change_plan() -> None:
    state = _state()
    original_plan = state.plan.model_copy(deep=True)
    proposal = PropositionChat(
        intention=ChatIntent.CONSEIL,
        reponse="Garde une allure confortable pendant ton footing.",
    )

    result = executer_chat(
        state,
        ChatRequest(message="Comment gérer mon footing facile?"),
        structured_caller=_caller_for(proposal),
    )

    assert not result.response.plan_updated
    assert not result.response.modified_sessions
    assert result.agent_state.plan == original_plan


def test_chat_adjusts_multiple_current_and_next_week_sessions_only() -> None:
    state = _state()
    original = state.plan.model_copy(deep=True)
    proposal = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="J’ai allégé cette semaine et déplacé la sortie.",
        modifications=[
            ModificationSeance(
                action=ModificationType.DEPLACER,
                date_seance=date(2026, 1, 15),
                nouvelle_date=date(2026, 1, 20),
            ),
            ModificationSeance(
                action=ModificationType.REPOS,
                date_seance=date(2026, 1, 19),
            ),
            ModificationSeance(
                action=ModificationType.ALLEGER,
                date_seance=date(2026, 1, 22),
                distance_km=1,
                blocs=[BlocSeance(role="corps", distance_m=1000)],
            ),
        ],
    )

    result = executer_chat(
        state,
        ChatRequest(message="Je ne peux pas m’entraîner jeudi; reporte et allège la semaine suivante."),
        structured_caller=_caller_for(proposal),
    )

    assert result.response.plan_updated
    assert result.response.changes_summary
    updated = result.agent_state.plan
    assert updated is not None
    assert updated.semaines[0] == original.semaines[0]
    assert updated.semaines[3] == original.semaines[3]
    assert any(item.date == date(2026, 1, 20) for item in updated.semaines[2].seances)
    assert not any(item.date == date(2026, 1, 15) for item in updated.semaines[1].seances)
    assert not any(item.date == date(2026, 1, 19) for item in updated.semaines[2].seances)
    assert next(item for item in updated.semaines[2].seances if item.date == date(2026, 1, 22)).distance_km == 1


def test_chat_asks_clarification_on_pain_without_calling_llm() -> None:
    def forbidden_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        raise AssertionError("A health-risk request is handled conservatively first.")

    state = _state()
    result = executer_chat(
        state,
        ChatRequest(message="J’ai une douleur aiguë au genou."),
        structured_caller=forbidden_caller,
    )

    assert result.response.clarification_needed
    assert not result.response.plan_updated
    assert "medecin" in result.response.coach_message
    assert result.agent_state.plan == state.plan
    assert _risque_sante("Je ressens une douleur au mollet")


def test_invalid_structured_proposal_does_not_mutate_input_plan() -> None:
    state = _state()
    original = state.plan.model_copy(deep=True)

    def invalid_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        return PropositionChat.model_construct(
            intention=ChatIntent.AJUSTEMENT,
            reponse="Je modifie le plan.",
            modifications=[],
        )

    result = executer_chat(
        state,
        ChatRequest(message="Change mes séances."),
        structured_caller=invalid_caller,
    )

    assert result.response.plan_updated is False
    assert result.response.clarification_needed is True
    assert state.plan == original


def test_chat_accepts_adjustment_with_changed_weekly_load() -> None:
    state = _state()
    proposal = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="J’ajoute une sortie.",
        modifications=[
            ModificationSeance(
                action=ModificationType.AJOUTER,
                nouvelle_date=date(2026, 1, 16),
                type_seance=TypeSeance.SORTIE_LONGUE,
                distance_km=10,
                description="Sortie longue",
                blocs=[BlocSeance(role="corps", distance_m=10000)],
            )
        ],
    )

    result = executer_chat(
        state,
        ChatRequest(message="Ajoute une sortie longue."),
        structured_caller=_caller_for(proposal),
    )

    assert not result.response.clarification_needed
    assert result.response.plan_updated
    assert result.agent_state.plan is not None
    assert sum(
        session.distance_km
        for session in result.agent_state.plan.semaines[1].seances
    ) == 19


def test_chat_requests_clarification_when_adjustment_breaks_recovery() -> None:
    state = _state()
    assert state.plan is not None
    state.plan.semaines[1].seances[1].type_seance = TypeSeance.FRACTIONNE
    proposal = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="J’ai déplacé les séances.",
        modifications=[
            ModificationSeance(
                action=ModificationType.REMPLACER,
                date_seance=date(2026, 1, 12),
                type_seance=TypeSeance.FRACTIONNE,
                distance_km=5,
                description="Fractionné",
                blocs=[BlocSeance(role="corps", distance_m=5000)],
            ),
            ModificationSeance(
                action=ModificationType.DEPLACER,
                date_seance=date(2026, 1, 15),
                nouvelle_date=date(2026, 1, 13),
            ),
        ],
    )

    result = executer_chat(
        state,
        ChatRequest(message="Décale les séances pour moi."),
        structured_caller=_caller_for(proposal),
    )

    assert result.response.clarification_needed
    assert not result.response.plan_updated
    assert result.agent_state.plan == state.plan


def test_chat_replacement_adds_tool_calculated_pace_to_session_description() -> None:
    state = _state()
    proposal = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="J’ai remplacé la séance par du fractionné.",
        modifications=[
            ModificationSeance(
                action=ModificationType.REMPLACER,
                date_seance=date(2026, 1, 12),
                type_seance=TypeSeance.FRACTIONNE,
                distance_km=4,
                description=(
                    "Échauffement 15 min + 6 x 400 m "
                    "(récupération 45 s trot) + retour au calme 10 min"
                ),
                blocs=[
                    BlocSeance(role="echauffement", distance_m=500),
                    BlocSeance(role="corps", repetitions=6, distance_m=400, recup_duree_s=45, recup_type="trot"),
                    BlocSeance(role="retour_au_calme", distance_m=500),
                ],
            )
        ],
    )

    result = executer_chat(
        state,
        ChatRequest(message="Remplace lundi par une séance de fractionné."),
        structured_caller=_caller_for(proposal),
    )

    assert result.response.plan_updated
    assert result.agent_state.plan is not None
    description = result.agent_state.plan.semaines[1].seances[0].description
    assert "6 × 400 m" in description
    assert "retour au calme 500 m" in description
    assert "/km" in description
    assert "s/km" not in description


def test_chat_endpoint_persists_conversation_and_adjusted_plan(
    tmp_path,
) -> None:
    storage = SQLiteStorage(tmp_path / "chat.db")
    state = _state()
    storage.save_agent_state(state)
    proposal = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="J’ai allégé la séance.",
        modifications=[
            ModificationSeance(
                action=ModificationType.ALLEGER,
                date_seance=date(2026, 1, 12),
                distance_km=2,
                blocs=[BlocSeance(role="corps", distance_m=4000)],
            )
        ],
    )

    def runner(
        agent_state: AgentState,
        request: ChatRequest,
        history: list[ChatMessage],
    ) -> ChatAgentResult:
        return executer_chat(
            agent_state,
            request,
            history,
            structured_caller=_caller_for(proposal),
        )

    with TestClient(create_app(storage=storage, chat_runner=runner)) as client:
        response = client.post("/chat", json={"message": "Allège lundi."})
        history = client.get("/chat/history")
        restored = storage.get_plan()

    assert response.status_code == 200
    assert response.json()["plan_updated"]
    assert history.status_code == 200
    messages = ChatHistoryResponse.model_validate(history.json()).messages
    assert [message.role.value for message in messages] == ["user", "coach"]
    assert messages[0].content == "Allège lundi."
    assert restored is not None
    assert restored.semaines[1].seances[0].distance_km == 4
    storage.close()


def test_chat_creates_initial_plan_from_empty_database(tmp_path) -> None:
    storage = SQLiteStorage(tmp_path / "initial-chat-plan.db")
    profile = ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=4,
        vma_kmh=14,
        volume_actuel_km=15,
        seances_par_semaine=2,
        jours_preferes=[JourSemaine.LUNDI, JourSemaine.JEUDI],
    )
    proposal = PropositionChat(
        intention=ChatIntent.CREATION_PLAN,
        reponse="J’ai préparé ton plan de course.",
        profil_initial=ProfilBrouillon.model_validate(profile.model_dump()),
    )

    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        if schema is PropositionChat:
            return proposal
        if schema is _ExtractionSemaine:
            match = (
                re.search(r"cible\s*~?\s*([\d.]+)\s*km", prompt, re.IGNORECASE)
                or re.search(r"vise un volume d'environ\s*([\d.]+)\s*km", prompt, re.IGNORECASE)
                or re.search(r"volume de base initial\s*:\s*([\d.]+)\s*km", prompt, re.IGNORECASE)
            )
            assert match is not None
            metres = int(float(match.group(1)) * 1000)
            return schema.model_validate(
                {
                    "seances": [
                        {
                            "jour": "lundi",
                            "type_seance": "footing",
                            "description": "Footing facile",
                            "blocs": [{"role": "corps", "distance_m": metres // 2}],
                        },
                        {
                            "jour": "jeudi",
                            "type_seance": "sortie_longue",
                            "description": "Sortie longue progressive",
                            "blocs": [{"role": "corps", "distance_m": metres - metres // 2}],
                        },
                    ]
                }
            )
        raise AssertionError(f"Unexpected structured schema: {schema}")

    def runner(
        agent_state: AgentState,
        request: ChatRequest,
        history: list[ChatMessage],
    ) -> ChatAgentResult:
        return executer_chat(agent_state, request, history, structured_caller=caller)

    assert storage.load_chat_state().plan is None
    with TestClient(create_app(storage=storage, chat_runner=runner)) as client:
        response = client.post(
            "/chat",
            json={
                "message": (
                    "Je prépare un 10 km dans 4 semaines, ma VMA est de 14 km/h. "
                    "Je peux courir lundi et jeudi."
                )
            },
        )
        history = client.get("/chat/history").json()["messages"]

    saved_plan = storage.get_plan()
    restored_state = storage.load_agent_state()
    assert response.status_code == 200
    assert response.json()["plan_updated"]
    assert response.json()["changes_summary"]
    assert response.json()["modified_sessions"]
    assert saved_plan is not None
    assert saved_plan.profil == profile
    assert len(saved_plan.semaines) == 4
    assert restored_state is not None
    assert restored_state.date_debut == date.today()
    assert [message["role"] for message in history] == ["user", "coach"]
    storage.close()


def test_chat_plan_llm_failure_returns_502_without_persisting(tmp_path, caplog) -> None:
    storage = SQLiteStorage(tmp_path / "chat-llm-error.db")
    profile = _plan().profil.model_copy(update={"volume_actuel_km": 15})
    proposal = PropositionChat(
        intention=ChatIntent.CREATION_PLAN,
        reponse="Je prépare ton plan.",
        profil_initial=ProfilBrouillon.model_validate(profile.model_dump()),
    )

    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        if schema is PropositionChat:
            return proposal
        raise ClientError(400, {"error": {"message": "schema too complex"}})

    def runner(
        agent_state: AgentState, request: ChatRequest, history: list[ChatMessage],
    ) -> ChatAgentResult:
        return executer_chat(agent_state, request, history, structured_caller=caller)

    with TestClient(create_app(storage=storage, chat_runner=runner)) as client:
        response = client.post("/chat", json={"message": "Crée mon plan."})
        history = client.get("/chat/history").json()["messages"]

    assert response.status_code == 502
    assert storage.get_plan() is None
    assert history == []
    assert any("Echec de l'appel LLM ou du parsing du plan" in r.message and r.exc_info
               for r in caplog.records)
    storage.close()


def test_chat_asks_for_profile_details_before_initial_plan(tmp_path) -> None:
    storage = SQLiteStorage(tmp_path / "clarify-initial-chat.db")
    proposal = PropositionChat(
        intention=ChatIntent.CLARIFICATION,
        reponse="Je peux préparer ton plan.",
        question_clarification="Quel est ton objectif et ta VMA ou ton record récent ?",
    )

    def runner(
        agent_state: AgentState,
        request: ChatRequest,
        history: list[ChatMessage],
    ) -> ChatAgentResult:
        return executer_chat(
            agent_state,
            request,
            history,
            structured_caller=_caller_for(proposal),
        )

    with TestClient(create_app(storage=storage, chat_runner=runner)) as client:
        response = client.post("/chat", json={"message": "Je veux commencer à courir."})

    assert response.status_code == 200
    assert response.json()["clarification_needed"]
    assert not response.json()["plan_updated"]
    assert storage.get_plan() is None
    assert storage.get_profile() is None
    assert len(storage.get_chat_history()) == 2
    storage.close()


def test_chat_demande_volume_actuel_avant_creation() -> None:
    proposal = PropositionChat(
        intention=ChatIntent.CREATION_PLAN,
        reponse="Je peux préparer ton plan.",
        profil_initial=ProfilBrouillon(
            objectif=DistanceObjectif.DIX_KM,
            nombre_semaines=4,
            vma_kmh=14,
            seances_par_semaine=2,
            jours_preferes=[JourSemaine.LUNDI, JourSemaine.JEUDI],
        ),
    )
    result = executer_chat(
        AgentState(), ChatRequest(message="Prépare mon plan."),
        structured_caller=_caller_for(proposal),
    )
    assert not result.response.plan_updated
    assert result.response.clarification_needed
    assert "volume de course actuel" in result.response.coach_message
    assert result.agent_state.plan is None


def test_chat_requests_missing_goal_timeframe_without_crashing() -> None:
    proposal = PropositionChat.model_validate(
        {
            "intention": "creation_plan",
            "reponse": "Je peux préparer ton plan.",
            "profil_initial": {
                "objectif": "10km",
                "vma_kmh": 14,
                "seances_par_semaine": 2,
                "jours_preferes": ["lundi", "jeudi"],
            },
        }
    )
    result = executer_chat(
        AgentState(),
        ChatRequest(message="Prépare-moi un plan de 10 km."),
        structured_caller=_caller_for(proposal),
    )

    assert result.response.clarification_needed
    assert not result.response.plan_updated
    assert "date de l'objectif ou le nombre de semaines" in result.response.coach_message
    assert result.agent_state.plan is None


def test_chat_clarification_keeps_unknown_initial_profile_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_system_messages: list[str] = []

    class FakeStructuredModel:
        def invoke(self, messages: list[BaseMessage]) -> dict[str, object]:
            captured_system_messages.append(str(messages[0].content))
            return {
                "intention": "clarification",
                "reponse": "Je peux préparer ton plan.",
                "question_clarification": "Quelle est ta VMA ou ton record récent ?",
                "profil_initial": None,
            }

    class FakeModel:
        def with_structured_output(
            self,
            schema: type[BaseModel],
        ) -> FakeStructuredModel:
            assert schema is PropositionChat
            return FakeStructuredModel()

    def fake_init_chat_model(
        model_name: str,
        *,
        model_provider: str,
        temperature: float,
    ) -> FakeModel:
        return FakeModel()

    monkeypatch.setattr(
        "langchain.chat_models.init_chat_model",
        fake_init_chat_model,
    )
    result = executer_chat(
        AgentState(),
        ChatRequest(message="Je voudrais un plan de course."),
        structured_caller=_creer_caller_langchain(),
    )

    assert result.response.clarification_needed
    assert not result.response.plan_updated
    assert result.agent_state.profil is None
    assert len(captured_system_messages) == 1
    assert "profil_initial=null" in captured_system_messages[0]
    assert "VMA ou le record recent" in captured_system_messages[0]


def test_chat_does_not_replace_existing_plan_with_initial_creation_request() -> None:
    state = _state()
    original_plan = state.plan.model_copy(deep=True)
    proposal = PropositionChat(
        intention=ChatIntent.CREATION_PLAN,
        reponse="Je vais créer un nouveau plan.",
        profil_initial=ProfilBrouillon.model_validate(state.profil.model_dump()),
    )

    result = executer_chat(
        state,
        ChatRequest(message="Recommence mon plan."),
        structured_caller=_caller_for(proposal),
    )

    assert result.response.clarification_needed
    assert not result.response.plan_updated
    assert result.agent_state.plan == original_plan


def test_invalid_proposal_does_not_write_messages_or_update_plan(tmp_path) -> None:
    storage = SQLiteStorage(tmp_path / "invalid-chat.db")
    state = _state()
    storage.save_agent_state(state)
    original = state.plan.model_copy(deep=True)

    def runner(
        agent_state: AgentState,
        request: ChatRequest,
        history: list[ChatMessage],
    ) -> ChatAgentResult:
        return executer_chat(
            agent_state,
            request,
            history,
            structured_caller=lambda schema, prompt: PropositionChat.model_construct(
                intention=ChatIntent.AJUSTEMENT,
                reponse="Tentative invalide",
                modifications=[],
            ),
        )

    with TestClient(create_app(storage=storage, chat_runner=runner)) as client:
        response = client.post("/chat", json={"message": "Change le plan."})
        history = client.get("/chat/history").json()

    assert response.status_code == 200
    assert response.json()["plan_updated"] is False
    assert len(history["messages"]) == 2
    assert storage.get_plan() == original
    storage.close()


def test_chat_history_endpoint_validates_limit(tmp_path) -> None:
    storage = SQLiteStorage(tmp_path / "history.db")
    with TestClient(create_app(storage=storage)) as client:
        response = client.get("/chat/history?limit=201")

    assert response.status_code == 422
    storage.close()


def test_imperfect_llm_output_is_normalized_with_warnings(caplog) -> None:
    caplog.set_level("WARNING")

    proposition = PropositionChat.model_validate(
        {
            "intention": "ajustement",
            "reponse": "OK",
            "question_clarification": "",
            "profil_initial": {"objectif": None},
            "modifications": [
                {
                    "action": "repos",
                    "date_seance": "2026-01-14",
                    "type_seance": "footing",
                    "distance_km": 0,
                    "description": "",
                    "nouvelle_date": None,
                },
                {"action": "deplacer", "date_seance": "2026-01", "nouvelle_date": None},
            ],
        }
    )

    repos, deplacement = proposition.modifications
    assert proposition.question_clarification is None
    assert repos.type_seance is None and repos.distance_km is None
    assert repos.description is None and repos.champs_manquants() == []
    assert deplacement.date_seance is None
    assert deplacement.champs_manquants() == ["date_seance", "nouvelle_date"]
    assert "champ 'type_seance' nettoye" in caplog.text
    assert "champ 'date_seance' nettoye" in caplog.text


def test_contradictory_llm_proposals_are_normalized() -> None:
    clarification = PropositionChat.model_validate(
        {
            "intention": "clarification",
            "reponse": "Précise.",
            "modifications": [{"action": "repos", "date_seance": "2026-01-14"}],
            "profil_initial": {"vma_kmh": 15},
        }
    )
    creation = PropositionChat.model_validate(
        {"intention": "creation_plan", "reponse": "Je crée.", "question_clarification": "?"}
    )

    assert clarification.modifications == [] and clarification.profil_initial is None
    assert clarification.question_clarification == "Précise."
    assert creation.question_clarification is None


def test_incomplete_modification_does_not_touch_plan() -> None:
    state = _state()
    original = state.plan.model_copy(deep=True)
    proposition = PropositionChat(
        intention=ChatIntent.AJUSTEMENT,
        reponse="Je remplace.",
        modifications=[
            ModificationSeance(action=ModificationType.ALLEGER, date_seance=date(2026, 1, 14))
        ],
    )

    result = executer_chat(
        state,
        ChatRequest(message="Allège."),
        structured_caller=lambda schema, prompt: proposition,
    )

    assert result.response.plan_updated is False
    assert state.plan == original


def test_llm_parsing_failure_is_logged_and_degrades_cleanly(caplog) -> None:
    state = _state()

    def failing_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        PropositionChat.model_validate({"intention": "inconnue"})
        raise AssertionError("unreachable")

    result = executer_chat(
        state,
        ChatRequest(message="Décale ma séance de mercredi."),
        structured_caller=failing_caller,
    )

    assert result.response.plan_updated is False
    assert "reformuler" in result.response.coach_message
    assert any(
        "Echec de l'appel LLM" in r.message and r.exc_info for r in caplog.records
    )


def test_python_bugs_are_not_masked_by_llm_safety_net() -> None:
    def buggy_caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        executer_chat(
            _state(), ChatRequest(message="Question."), structured_caller=buggy_caller
        )
