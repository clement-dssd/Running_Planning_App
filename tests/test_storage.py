"""Tests for the SQLite repository."""

from datetime import date
from pathlib import Path

import pytest

from app.agent import ActionAgent, AgentState, ReponseAgent
from app.models import (
    ChatRequest,
    ChatResponse,
    DistanceObjectif,
    JourSemaine,
    Plan,
    ProfilCoureur,
    RetourSeance,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeSeance,
    TypeSemaine,
)
from app.storage import SQLiteStorage


def _profil() -> ProfilCoureur:
    return ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=4,
        vma_kmh=14.5,
        seances_par_semaine=2,
        jours_preferes=[JourSemaine.MARDI, JourSemaine.SAMEDI],
    )


def _plan() -> Plan:
    profil = _profil()
    semaines = [
        SemaineEntrainement(
            numero=numero,
            type_semaine=TypeSemaine.STANDARD,
            seances=[
                Seance(
                    date=date(2026, 1, 6 + 7 * (numero - 1)),
                    type_seance=TypeSeance.FOOTING,
                    distance_km=5,
                    description="Footing facile",
                ),
                Seance(
                    date=date(2026, 1, 10 + 7 * (numero - 1)),
                    type_seance=TypeSeance.SORTIE_LONGUE,
                    distance_km=8,
                    description="Sortie longue",
                ),
            ],
        )
        for numero in range(1, 5)
    ]
    return Plan(profil=profil, semaines=semaines)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStorage:
    return SQLiteStorage(tmp_path / "running_coach.db")


def test_profile_and_plan_round_trip(store: SQLiteStorage) -> None:
    plan = _plan()
    current_week = plan.semaines[1]

    store.save_plan(plan, current_week)

    assert store.get_profile() == plan.profil
    assert store.get_plan() == plan
    assert store.get_current_week() == current_week


def test_feedback_is_validated_persisted_and_deduplicated(store: SQLiteStorage) -> None:
    feedback = RetourSeance(
        seance_id="2026-01-06",
        statut=StatutSeance.RACCOURCIE,
        rpe=7,
        distance_realisee_km=3.5,
        duree_reelle_minutes=25,
        note_libre="Fatigue",
    )

    store.save_feedback(feedback)
    store.save_feedback(feedback)

    assert store.list_feedback() == [feedback]


def test_adaptation_round_trip_updates_current_plan(store: SQLiteStorage) -> None:
    plan = _plan()
    week = plan.semaines[1]
    adapted_week = week.model_copy(deep=True)
    adapted_week.seances[0].distance_km = 2.5
    adapted_plan = plan.model_copy(deep=True)
    adapted_plan.semaines[1] = adapted_week
    response = ReponseAgent(
        action=ActionAgent.SEMAINE_ADAPTEE,
        message="Semaine allegee suite a une fatigue.",
        plan=adapted_plan,
        semaine_courante=adapted_week,
    )

    store.save_adaptation(response)
    store.save_adaptation(response)

    assert store.get_plan() == adapted_plan
    assert store.get_current_week() == adapted_week
    assert store.list_adaptations() == [response]


def test_agent_state_round_trip_preserves_history_and_runtime_metadata(
    store: SQLiteStorage,
) -> None:
    plan = _plan()
    feedback = RetourSeance(
        seance_id="2026-01-06",
        statut=StatutSeance.FAITE,
        rpe=5,
    )
    state = AgentState(
        profil=plan.profil,
        plan=plan,
        semaine_courante=plan.semaines[0],
        historique_retours=[feedback],
        message_utilisateur="Séance effectuée",
        date_debut=date(2026, 1, 5),
        volume_base_hebdomadaire_km=22.5,
        validation_explicite_charge=True,
    )

    store.save_agent_state(state)
    restored = store.load_agent_state()

    assert restored is not None
    assert restored.profil == state.profil
    assert restored.plan == state.plan
    assert restored.semaine_courante == state.semaine_courante
    assert restored.historique_retours == [feedback]
    assert restored.date_debut == state.date_debut
    assert restored.volume_base_hebdomadaire_km == 22.5
    assert restored.validation_explicite_charge


def test_storage_reopens_persisted_file(store: SQLiteStorage, tmp_path: Path) -> None:
    store.save_profile(_profil())

    reopened = SQLiteStorage(tmp_path / "running_coach.db")

    assert reopened.get_profile() == _profil()
    assert reopened.load_agent_state() is not None


def test_storage_uses_database_path_environment_variable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "configured" / "coach.db"
    monkeypatch.setenv("DATABASE_PATH", str(database_path))

    SQLiteStorage.from_environment().save_profile(_profil())

    assert database_path.is_file()


def test_storage_supports_in_memory_database() -> None:
    store = SQLiteStorage(":memory:")
    try:
        store.save_profile(_profil())
        assert store.get_profile() == _profil()
    finally:
        store.close()


def test_storage_default_path_is_local_running_coach_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_PATH", raising=False)

    SQLiteStorage.from_environment().save_profile(_profil())

    assert (tmp_path / "data" / "running_coach.db").is_file()


def test_invalid_current_week_is_rejected(store: SQLiteStorage) -> None:
    plan = _plan()
    invalid_week = plan.semaines[0].model_copy(update={"numero": 8})

    with pytest.raises(ValueError, match="correspondre a une semaine du plan"):
        store.save_plan(plan, invalid_week)


def test_empty_store_has_no_agent_state(store: SQLiteStorage) -> None:
    assert store.get_profile() is None
    assert store.get_plan() is None
    assert store.get_current_week() is None
    assert store.load_agent_state() is None


def test_chat_exchange_persists_both_messages_in_chronological_order(
    store: SQLiteStorage,
) -> None:
    request = ChatRequest(message="Je suis fatigué cette semaine.")
    response = ChatResponse(
        coach_message="Allège ta séance et privilégie la récupération.",
        plan_updated=False,
    )

    store.save_chat_exchange(request, response)
    history = store.get_chat_history()

    assert [message.role.value for message in history] == ["user", "coach"]
    assert history[0].content == request.message
    assert history[1].content == response.coach_message
    assert history[0].created_at <= history[1].created_at


def test_chat_history_returns_only_recent_messages(store: SQLiteStorage) -> None:
    for index in range(3):
        store.save_chat_exchange(
            ChatRequest(message=f"Question {index}"),
            ChatResponse(coach_message=f"Réponse {index}", plan_updated=False),
        )

    history = store.get_chat_history(limit=2)

    assert [message.content for message in history] == [
        "Question 2",
        "Réponse 2",
    ]


def test_invalid_chat_exchange_writes_no_messages(store: SQLiteStorage) -> None:
    with pytest.raises(ValueError, match="plan valide"):
        store.save_chat_exchange(
            ChatRequest(message="Réorganise le plan."),
            ChatResponse(
                coach_message="Je vais ajuster.",
                plan_updated=True,
                changes_summary="Séance déplacée.",
            ),
        )

    assert store.get_chat_history() == []


def test_chat_exchange_rejects_profile_replacement_without_writing_messages(
    store: SQLiteStorage,
) -> None:
    plan = _plan()
    store.save_plan(plan)
    other_profile = ProfilCoureur(
        objectif=DistanceObjectif.CINQ_KM,
        nombre_semaines=4,
        vma_kmh=14.5,
        seances_par_semaine=2,
        jours_preferes=[JourSemaine.MARDI, JourSemaine.SAMEDI],
    )
    replacement_plan = Plan(profil=other_profile, semaines=plan.semaines)

    with pytest.raises(ValueError, match="ne peut pas modifier le profil"):
        store.save_chat_exchange(
            ChatRequest(message="Change mon profil"),
            ChatResponse(
                coach_message="Profil remplacé.",
                plan_updated=True,
                changes_summary="Plan remplacé.",
            ),
            plan=replacement_plan,
            semaine_courante=plan.semaines[0],
        )

    assert store.get_profile() == plan.profil
    assert store.get_plan() == plan
    assert store.get_chat_history() == []
