"""FastAPI endpoint tests with a temporary SQLite database and fake agent."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from pydantic import BaseModel

from app.agent import ActionAgent, AgentState, ReponseAgent, executer_agent
from app.main import create_app
from app.models import (
    DistanceObjectif,
    JourSemaine,
    Plan,
    ProfilCoureur,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeSeance,
)
from app.storage import SQLiteStorage
from app.tools.running_calc import adapter_semaine


def _profile() -> ProfilCoureur:
    return ProfilCoureur(
        objectif=DistanceObjectif.DIX_KM,
        nombre_semaines=2,
        vma_kmh=14,
        seances_par_semaine=2,
        jours_preferes=[JourSemaine.LUNDI, JourSemaine.MERCREDI],
    )


def _plan(profile: ProfilCoureur) -> Plan:
    return Plan(
        profil=profile,
        semaines=[
            SemaineEntrainement(
                numero=1,
                seances=[
                    Seance(
                        date=date(2026, 1, 5),
                        type_seance=TypeSeance.FOOTING,
                        distance_km=5,
                        description="Footing facile",
                    ),
                    Seance(
                        date=date(2026, 1, 7),
                        type_seance=TypeSeance.FRACTIONNE,
                        distance_km=6,
                        description="Fractionne",
                    ),
                ],
            ),
            SemaineEntrainement(
                numero=2,
                seances=[
                    Seance(
                        date=date(2026, 1, 12),
                        type_seance=TypeSeance.FOOTING,
                        distance_km=5,
                        description="Footing facile",
                    ),
                    Seance(
                        date=date(2026, 1, 14),
                        type_seance=TypeSeance.SORTIE_LONGUE,
                        distance_km=7,
                        description="Sortie longue",
                    ),
                ],
            ),
        ],
    )


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    storage = SQLiteStorage(tmp_path / "api.db")

    def fake_agent(state: AgentState) -> AgentState:
        plan = state.plan or _plan(state.profil)
        if state.retour_seance is None:
            week = plan.semaines[0]
            response = ReponseAgent(
                action=ActionAgent.PLAN_GENERE,
                message="Plan cree.",
                plan=plan,
                semaine_courante=week,
            )
            return state.model_copy(
                update={
                    "plan": plan,
                    "semaine_courante": week,
                    "reponse": response,
                },
                deep=True,
            )

        target_week = next(
            week
            for week in plan.semaines
            if any(
                session.date.isoformat() == state.retour_seance.seance_id
                for session in week.seances
            )
        )
        adapted = adapter_semaine(
            target_week,
            state.retour_seance,
            state.message_utilisateur,
            [item.rpe for item in state.historique_retours],
        ).semaine
        updated_weeks = [
            adapted if week.numero == target_week.numero else week
            for week in plan.semaines
        ]
        updated_plan = plan.model_copy(update={"semaines": updated_weeks}, deep=True)
        history = [*state.historique_retours, state.retour_seance]
        response = ReponseAgent(
            action=ActionAgent.SEMAINE_ADAPTEE,
            message="Semaine adaptee.",
            plan=updated_plan,
            semaine_courante=adapted,
        )
        return state.model_copy(
            update={
                "plan": updated_plan,
                "semaine_courante": adapted,
                "historique_retours": history,
                "reponse": response,
            },
            deep=True,
        )

    with TestClient(create_app(storage=storage, agent_runner=fake_agent)) as test_client:
        yield test_client
    storage.close()


def test_health_reports_ready_storage(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "storage": "ok"}


@pytest.mark.parametrize("password", [None, ""])
def test_basic_auth_disabled_without_password(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, password: str | None
) -> None:
    if password is None:
        monkeypatch.delenv("APP_PASSWORD", raising=False)
    else:
        monkeypatch.setenv("APP_PASSWORD", password)
    storage = SQLiteStorage(tmp_path / "auth-disabled.db")
    with TestClient(create_app(storage=storage)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/chat/history").status_code == 200
    storage.close()


def test_basic_auth_protects_ui_docs_static_and_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("APP_USER", "coureur")
    monkeypatch.setenv("APP_PASSWORD", "test-password")
    storage = SQLiteStorage(tmp_path / "auth.db")
    with TestClient(create_app(storage=storage)) as client:
        for path in ("/", "/docs", "/openapi.json", "/static/app.js", "/chat/history"):
            response = client.get(path)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == 'Basic realm="Running Coach"'
            assert client.get(path, auth=("coureur", "test-password")).status_code == 200
        assert client.post("/chat", json={"message": "Bonjour"}).status_code == 401
        assert client.get("/health").status_code == 200
    storage.close()


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Basic not-base64!"},
        {"Authorization": "Basic /w=="},
        {"Authorization": "Bearer YWRtaW46dGVzdA=="},
        {"Authorization": "Basic YWRtaW4="},
    ],
)
def test_basic_auth_rejects_malformed_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, headers: dict[str, str]
) -> None:
    monkeypatch.setenv("APP_PASSWORD", "test-password")
    storage = SQLiteStorage(tmp_path / "auth-malformed.db")
    with TestClient(create_app(storage=storage)) as client:
        assert client.get("/", headers=headers).status_code == 401
    storage.close()


def test_basic_auth_default_user_and_invalid_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("APP_USER", raising=False)
    monkeypatch.setenv("APP_PASSWORD", "test-password")
    storage = SQLiteStorage(tmp_path / "auth-default.db")
    with TestClient(create_app(storage=storage)) as client:
        assert client.get("/", auth=("admin", "test-password")).status_code == 200
        assert client.get("/", auth=("admin", "wrong")).status_code == 401
        assert client.get("/", auth=("wrong", "test-password")).status_code == 401
    storage.close()


def test_basic_auth_accepts_utf8_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("APP_USER", "coureur-é")
    monkeypatch.setenv("APP_PASSWORD", "test-é")
    storage = SQLiteStorage(tmp_path / "auth-utf8.db")
    with TestClient(create_app(storage=storage)) as client:
        assert client.get("/", auth=("coureur-é", "test-é")).status_code == 200
    storage.close()


def test_root_serves_chat_interface_and_static_assets(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<title>Coach Running</title>" in response.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/health").status_code == 200


def test_create_plan_persists_profile_and_plan(client: TestClient) -> None:
    response = client.post(
        "/plans",
        json={
            "profil": _profile().model_dump(mode="json"),
            "date_debut": "2026-01-05",
            "volume_base_hebdomadaire_km": 18,
        },
    )

    assert response.status_code == 201
    assert response.json()["action"] == ActionAgent.PLAN_GENERE.value
    assert client.get("/profile").json()["objectif"] == "10km"
    current_plan = client.get("/plans/current").json()
    assert current_plan["plan"]["profil"]["vma_kmh"] == 14
    assert current_plan["semaine_courante"]["numero"] == 1


def test_feedback_adapts_plan_and_persists_history(client: TestClient) -> None:
    client.post(
        "/plans",
        json={"profil": _profile().model_dump(mode="json"), "date_debut": "2026-01-05"},
    )

    response = client.post(
        "/feedback",
        json={
            "seance_id": "2026-01-05",
            "statut": "sautee",
            "rpe": 5,
            "note_libre": "",
        },
    )

    assert response.status_code == 200
    assert response.json()["action"] == ActionAgent.SEMAINE_ADAPTEE.value
    assert [item["seance_id"] for item in client.get("/feedback").json()] == [
        "2026-01-05"
    ]
    assert client.get("/plans/current").json()["semaine_courante"]["seances"][0][
        "date"
    ] == "2026-01-07"
    assert len(client.get("/adaptations").json()) == 1


def test_feedback_without_plan_returns_not_found(client: TestClient) -> None:
    response = client.post(
        "/feedback",
        json={"seance_id": "2026-01-05", "statut": "faite", "rpe": 5},
    )

    assert response.status_code == 404
    assert "Aucun plan" in response.json()["detail"]


def test_missing_profile_and_plan_return_not_found(client: TestClient) -> None:
    assert client.get("/profile").status_code == 404
    assert client.get("/plans/current").status_code == 404


def test_invalid_profile_body_returns_validation_error(client: TestClient) -> None:
    response = client.post("/plans", json={"profil": {"objectif": "10km"}})

    assert response.status_code == 422


def test_plan_creation_requires_declared_current_volume(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "volume-required.db")
    with TestClient(create_app(storage=storage)) as client:
        response = client.post(
            "/plans",
            json={"profil": _profile().model_dump(mode="json")},
        )
    assert response.status_code == 422
    assert "volume hebdomadaire actuel" in response.json()["detail"]
    assert storage.get_plan() is None
    storage.close()


def test_agent_business_error_returns_unprocessable_entity(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "error.db")

    def failing_agent(state: AgentState) -> AgentState:
        raise ValueError("Planning impossible")

    with TestClient(create_app(storage, failing_agent)) as test_client:
        response = test_client.post(
            "/plans",
            json={"profil": _profile().model_dump(mode="json")},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Planning impossible"
    storage.close()


def test_agent_runtime_error_returns_bad_gateway(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "upstream.db")

    def failing_agent(state: AgentState) -> AgentState:
        raise RuntimeError("Model provider unavailable")

    with TestClient(create_app(storage, failing_agent)) as test_client:
        response = test_client.post(
            "/plans",
            json={"profil": _profile().model_dump(mode="json")},
        )

    assert response.status_code == 502
    assert "temporairement indisponible" in response.json()["detail"]
    storage.close()


@pytest.mark.parametrize("invalid_output", [False, True])
def test_plan_llm_failure_is_logged_and_returns_502(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, invalid_output: bool,
) -> None:
    storage = SQLiteStorage(tmp_path / "llm-error.db")

    def caller(schema: type[BaseModel], prompt: str) -> BaseModel:
        if not invalid_output:
            raise ClientError(400, {"error": {"message": "schema too complex"}})
        return schema.model_validate({
            "seances": [{
                "jour": "lundi", "type_seance": "footing", "description": "Footing",
                "blocs": [{"role": "corps", "distance_m": -1}],
            }],
        })

    def runner(state: AgentState) -> AgentState:
        return executer_agent(state, structured_caller=caller)

    with TestClient(create_app(storage=storage, agent_runner=runner)) as client:
        response = client.post(
            "/plans",
            json={
                "profil": _profile().model_dump(mode="json"),
                "date_debut": "2026-01-05",
                "volume_base_hebdomadaire_km": 18,
            },
        )
    assert response.status_code == 502
    assert storage.get_plan() is None
    assert any("Echec de l'appel LLM ou du parsing du plan" in r.message and r.exc_info
               for r in caplog.records)
    storage.close()
