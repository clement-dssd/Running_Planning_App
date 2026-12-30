"""FastAPI application for running-plan creation and session feedback."""

from dotenv import load_dotenv
load_dotenv()

import base64
import binascii
import os
import secrets
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security.utils import get_authorization_scheme_param
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from app.agent import (
    AgentState,
    ChatAgentResult,
    ReponseAgent,
    executer_agent,
    executer_chat,
)
from app.models import (
    ChatHistoryResponse,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Modele,
    Plan,
    ProfilCoureur,
    RetourSeance,
    SemaineEntrainement,
)
from app.storage import SQLiteStorage

AgentRunner = Callable[[AgentState], AgentState]
ChatRunner = Callable[
    [AgentState, ChatRequest, list[ChatMessage]],
    ChatAgentResult,
]
_STATIC_DIRECTORY = Path(__file__).parent / "static"


class CreationPlanRequest(Modele):
    """Validated options for starting an initial training plan."""

    profil: ProfilCoureur
    date_debut: date = Field(default_factory=date.today)
    volume_base_hebdomadaire_km: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    message_utilisateur: str = Field(default="", max_length=2000)


class PlanCourantResponse(Modele):
    """Persisted plan and its current active week."""

    plan: Plan
    semaine_courante: SemaineEntrainement | None


class HealthResponse(Modele):
    """API and persistence readiness."""

    status: str
    storage: str


def _get_storage(request: Request) -> SQLiteStorage:
    """Resolve the configured storage instance lazily."""
    storage = request.app.state.storage
    if storage is None:
        try:
            storage = SQLiteStorage.from_environment()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        request.app.state.storage = storage
    return storage


def _get_agent_runner(request: Request) -> AgentRunner:
    return request.app.state.agent_runner


def _get_chat_runner(request: Request) -> ChatRunner:
    return request.app.state.chat_runner


def _run_and_persist(
    state: AgentState,
    storage: SQLiteStorage,
    agent_runner: AgentRunner,
) -> AgentState:
    """Invoke the planning graph and persist its validated result."""
    try:
        updated_state = agent_runner(state)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except (TimeoutError, ConnectionError, RuntimeError) as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Le service de planification est temporairement indisponible.",
        ) from error

    try:
        storage.save_agent_state(updated_state)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Impossible de sauvegarder l'etat du plan.",
        ) from error
    return updated_state


def create_app(
    storage: SQLiteStorage | None = None,
    agent_runner: AgentRunner | None = None,
    chat_runner: ChatRunner | None = None,
) -> FastAPI:
    """Create the API with optional storage and agent overrides for tests."""
    application = FastAPI(
        title="Running Plan API",
        version="0.1.0",
        description="API de generation et d'adaptation de plans de course.",
    )
    application.state.storage = storage
    application.state.agent_runner = agent_runner or executer_agent
    application.state.chat_runner = chat_runner or executer_chat
    app_user = os.getenv("APP_USER", "admin").encode("utf-8")
    app_password = os.getenv("APP_PASSWORD", "").encode("utf-8")

    @application.middleware("http")
    async def basic_auth(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not app_password or request.url.path == "/health":
            return await call_next(request)

        scheme, credentials = get_authorization_scheme_param(
            request.headers.get("Authorization")
        )
        try:
            decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            decoded = ""
        username, separator, password = decoded.partition(":")
        valid_user = secrets.compare_digest(username.encode("utf-8"), app_user)
        valid_password = secrets.compare_digest(password.encode("utf-8"), app_password)
        if scheme.lower() != "basic" or not separator or not (valid_user and valid_password):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Authentification requise."},
                headers={"WWW-Authenticate": 'Basic realm="Running Coach"'},
            )
        return await call_next(request)

    application.mount(
        "/static",
        StaticFiles(directory=_STATIC_DIRECTORY),
        name="static",
    )

    @application.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(_STATIC_DIRECTORY / "index.html")

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
    ) -> HealthResponse:
        try:
            repository.get_profile()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        return HealthResponse(status="ok", storage="ok")

    @application.post(
        "/plans",
        response_model=ReponseAgent,
        status_code=status.HTTP_201_CREATED,
        tags=["plans"],
    )
    def create_plan(
        payload: CreationPlanRequest,
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
        runner: Annotated[AgentRunner, Depends(_get_agent_runner)],
    ) -> ReponseAgent:
        initial_state = AgentState(
            profil=payload.profil,
            date_debut=payload.date_debut,
            volume_base_hebdomadaire_km=payload.volume_base_hebdomadaire_km,
            message_utilisateur=payload.message_utilisateur,
        )
        result = _run_and_persist(initial_state, repository, runner)
        if result.plan is None or result.reponse is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="L'agent n'a pas retourne de plan exploitable.",
            )
        return result.reponse

    @application.get(
        "/profile",
        response_model=ProfilCoureur,
        tags=["profile"],
    )
    def get_profile(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
    ) -> ProfilCoureur:
        try:
            profile = repository.get_profile()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        if profile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Aucun profil coureur n'est enregistre.",
            )
        return profile

    @application.get(
        "/plans/current",
        response_model=PlanCourantResponse,
        tags=["plans"],
    )
    def get_current_plan(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
    ) -> PlanCourantResponse:
        try:
            plan = repository.get_plan()
            current_week = repository.get_current_week()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        if plan is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Aucun plan d'entrainement n'est enregistre.",
            )
        return PlanCourantResponse(plan=plan, semaine_courante=current_week)

    @application.post(
        "/feedback",
        response_model=ReponseAgent,
        tags=["feedback"],
    )
    def submit_feedback(
        payload: RetourSeance,
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
        runner: Annotated[AgentRunner, Depends(_get_agent_runner)],
    ) -> ReponseAgent:
        try:
            state = repository.load_agent_state()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        if state is None or state.plan is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Aucun plan n'est disponible pour ce retour de seance.",
            )

        updated_state = state.model_copy(
            update={
                "retour_seance": payload,
                "message_utilisateur": "",
                "reponse": None,
            },
            deep=True,
        )
        result = _run_and_persist(updated_state, repository, runner)
        if result.reponse is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="L'agent n'a pas retourne de reponse exploitable.",
            )
        return result.reponse

    @application.get(
        "/feedback",
        response_model=list[RetourSeance],
        tags=["feedback"],
    )
    def list_feedback(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
    ) -> list[RetourSeance]:
        try:
            return repository.list_feedback()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error

    @application.get(
        "/adaptations",
        response_model=list[ReponseAgent],
        tags=["plans"],
    )
    def list_adaptations(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
    ) -> list[ReponseAgent]:
        try:
            return repository.list_adaptations()
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error

    @application.post(
        "/chat",
        response_model=ChatResponse,
        tags=["chat"],
    )
    def chat(
        payload: ChatRequest,
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
        runner: Annotated[ChatRunner, Depends(_get_chat_runner)],
    ) -> ChatResponse:
        try:
            state = repository.load_chat_state()
            history = repository.get_chat_history(limit=12)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error
        try:
            result = runner(state, payload, history)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error
        except (TimeoutError, ConnectionError, RuntimeError) as error:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Le service de chat est temporairement indisponible.",
            ) from error

        updated_state = result.agent_state
        if state.plan is not None:
            if updated_state.profil != state.profil:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Le chat ne peut pas modifier le profil coureur.",
                )
            if (
                result.response.plan_updated
                and (
                    updated_state.plan is None
                    or updated_state.plan.profil != state.profil
                )
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Le chat ne peut pas remplacer le plan ou le profil coureur.",
                )
        elif result.response.plan_updated and (
            updated_state.plan is None
            or updated_state.profil != updated_state.plan.profil
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="La creation initiale doit fournir un profil et un plan valides.",
            )
        try:
            repository.save_chat_exchange(
                payload,
                result.response,
                plan=updated_state.plan if result.response.plan_updated else None,
                semaine_courante=(
                    updated_state.semaine_courante
                    if result.response.plan_updated
                    else None
                ),
                agent_state=updated_state if result.response.plan_updated else None,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Impossible de sauvegarder la conversation.",
            ) from error
        return result.response

    @application.get(
        "/chat/history",
        response_model=ChatHistoryResponse,
        tags=["chat"],
    )
    def chat_history(
        repository: Annotated[SQLiteStorage, Depends(_get_storage)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> ChatHistoryResponse:
        try:
            return ChatHistoryResponse(
                messages=repository.get_chat_history(limit=limit)
            )
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Le stockage SQLite est indisponible.",
            ) from error

    return application


app = create_app()
