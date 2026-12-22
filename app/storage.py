"""SQLite persistence for the runner profile, plan, feedback, and adaptations."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import Field

from app.agent import ActionAgent, AgentState, ReponseAgent
from app.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatRole,
    Modele,
    Plan,
    ProfilCoureur,
    RetourSeance,
    SemaineEntrainement,
)

_DEFAULT_DATABASE_PATH = "data/running_coach.db"


class _AgentMetadata(Modele):
    """Non-domain state needed to resume the planning workflow."""

    date_debut: date
    volume_base_hebdomadaire_km: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    validation_explicite_charge: bool = False


class SQLiteStorage:
    """Small SQLite repository with Pydantic JSON as its serialization boundary."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        configured_path = database_path or os.getenv(
            "DATABASE_PATH",
            _DEFAULT_DATABASE_PATH,
        )
        self.database_path = (
            str(Path(configured_path).expanduser())
            if str(configured_path) != ":memory:"
            else ":memory:"
        )
        self._memory_uri = (
            f"file:running_coach_{uuid4().hex}?mode=memory&cache=shared"
            if self.database_path == ":memory:"
            else None
        )
        self._memory_anchor = (
            sqlite3.connect(self._memory_uri, uri=True)
            if self._memory_uri is not None
            else None
        )
        if self.database_path != ":memory:":
            Path(self.database_path).expanduser().parent.mkdir(
                parents=True,
                exist_ok=True,
            )
        self._initialize()

    @classmethod
    def from_environment(cls) -> Self:
        """Create a repository using DATABASE_PATH or the local default."""
        return cls()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self._memory_uri or self.database_path,
            timeout=30,
            uri=self._memory_uri is not None,
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def close(self) -> None:
        """Release the in-memory database once the repository is no longer used."""
        if self._memory_anchor is not None:
            self._memory_anchor.close()
            self._memory_anchor = None

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runner_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS training_plan (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL,
                    current_week_payload TEXT,
                    response_payload TEXT
                );
                CREATE TABLE IF NOT EXISTS agent_metadata (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    ),
                    UNIQUE (session_id, payload)
                );
                CREATE TABLE IF NOT EXISTS plan_adaptation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    week_number INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    ),
                    UNIQUE (week_number, payload)
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK (role IN ('user', 'coach')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_session_feedback_session
                    ON session_feedback (session_id);
                CREATE INDEX IF NOT EXISTS idx_plan_adaptation_week
                    ON plan_adaptation (week_number);
                CREATE INDEX IF NOT EXISTS idx_messages_created_at
                    ON messages (id);
                """
            )

    def save_profile(self, profil: ProfilCoureur) -> None:
        """Insert or replace the single runner profile."""
        with self._connection() as connection:
            self._save_profile(connection, profil)

    def get_profile(self) -> ProfilCoureur | None:
        """Load the runner profile, returning None when it has not been saved."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM runner_profile WHERE id = 1"
            ).fetchone()
        return ProfilCoureur.model_validate_json(row["payload"]) if row else None

    def save_plan(
        self,
        plan: Plan,
        semaine_courante: SemaineEntrainement | None = None,
        reponse: ReponseAgent | None = None,
    ) -> None:
        """Persist a plan and optional current week as one transaction."""
        self._valider_semaine(plan, semaine_courante)
        with self._connection() as connection:
            self._save_profile(connection, plan.profil)
            self._save_plan(connection, plan, semaine_courante, reponse)

    def get_plan(self) -> Plan | None:
        """Load the persisted plan, if one exists."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload FROM training_plan WHERE id = 1"
            ).fetchone()
        return Plan.model_validate_json(row["payload"]) if row else None

    def get_current_week(self) -> SemaineEntrainement | None:
        """Load the separately persisted current week."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT current_week_payload FROM training_plan WHERE id = 1"
            ).fetchone()
        if row is None or row["current_week_payload"] is None:
            return None
        return SemaineEntrainement.model_validate_json(row["current_week_payload"])

    def save_feedback(self, retour: RetourSeance) -> None:
        """Append a feedback event; exact repeats are idempotent."""
        with self._connection() as connection:
            self._save_feedback(connection, retour)

    def list_feedback(self) -> list[RetourSeance]:
        """Return recorded feedback in insertion order."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload FROM session_feedback ORDER BY id"
            ).fetchall()
        return [
            RetourSeance.model_validate_json(row["payload"])
            for row in rows
        ]

    def save_adaptation(self, reponse: ReponseAgent) -> None:
        """Persist an adaptation response and its updated plan atomically."""
        if (
            reponse.action != ActionAgent.SEMAINE_ADAPTEE
            or reponse.plan is None
            or reponse.semaine_courante is None
        ):
            raise ValueError("Une reponse d'adaptation avec plan et semaine est requise.")
        self._valider_semaine(reponse.plan, reponse.semaine_courante)
        with self._connection() as connection:
            self._save_profile(connection, reponse.plan.profil)
            self._save_plan(
                connection,
                reponse.plan,
                reponse.semaine_courante,
                reponse,
            )
            self._save_adaptation(connection, reponse)

    def list_adaptations(self) -> list[ReponseAgent]:
        """Return saved adaptation responses in insertion order."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload FROM plan_adaptation ORDER BY id"
            ).fetchall()
        return [
            ReponseAgent.model_validate_json(row["payload"])
            for row in rows
        ]

    def save_chat_exchange(
        self,
        request: ChatRequest,
        response: ChatResponse,
        *,
        plan: Plan | None = None,
        semaine_courante: SemaineEntrainement | None = None,
        agent_state: AgentState | None = None,
    ) -> None:
        """Atomically persist both messages and any validated plan update."""
        if response.plan_updated:
            if plan is None:
                raise ValueError("Un plan valide est requis pour enregistrer son ajustement.")
            self._valider_semaine(plan, semaine_courante)
            if agent_state is not None and (
                agent_state.plan != plan or agent_state.profil != plan.profil
            ):
                raise ValueError("L'etat agent doit correspondre au plan enregistre.")
        elif plan is not None or semaine_courante is not None:
            raise ValueError("Un conseil sans ajustement ne doit pas sauvegarder de plan.")
        elif agent_state is not None:
            raise ValueError("Un conseil sans ajustement ne doit pas sauvegarder d'etat.")

        messages = (
            ChatMessage(role=ChatRole.USER, content=request.message),
            ChatMessage(role=ChatRole.COACH, content=response.coach_message),
        )
        with self._connection() as connection:
            if plan is not None:
                existing_plan = connection.execute(
                    "SELECT 1 FROM training_plan WHERE id = 1"
                ).fetchone()
                if existing_plan is None and agent_state is None:
                    raise ValueError(
                        "Un etat agent est requis pour creer le plan initial."
                    )
                profile_row = connection.execute(
                    "SELECT payload FROM runner_profile WHERE id = 1"
                ).fetchone()
                if (
                    profile_row is not None
                    and ProfilCoureur.model_validate_json(profile_row["payload"])
                    != plan.profil
                ):
                    raise ValueError("Le chat ne peut pas modifier le profil coureur.")
                self._save_profile(connection, plan.profil)
                self._save_plan(connection, plan, semaine_courante, None)
                if agent_state is not None:
                    metadata = _AgentMetadata(
                        date_debut=agent_state.date_debut,
                        volume_base_hebdomadaire_km=agent_state.volume_base_hebdomadaire_km,
                        validation_explicite_charge=agent_state.validation_explicite_charge,
                    )
                    connection.execute(
                        """
                        INSERT INTO agent_metadata (id, payload)
                        VALUES (1, ?)
                        ON CONFLICT(id) DO UPDATE SET payload = excluded.payload
                        """,
                        (metadata.model_dump_json(),),
                    )
            connection.executemany(
                """
                INSERT INTO messages (role, content, created_at)
                VALUES (?, ?, ?)
                """,
                [
                    (
                        message.role.value,
                        message.content,
                        message.created_at.isoformat(),
                    )
                    for message in messages
                ],
            )

    def get_chat_history(self, limit: int = 50) -> list[ChatMessage]:
        """Return the most recent messages in chronological order."""
        if not 1 <= limit <= 200:
            raise ValueError("La limite d'historique doit etre entre 1 et 200.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT role, content, created_at
                FROM messages
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            ChatMessage.model_validate(dict(row))
            for row in reversed(rows)
        ]

    def save_agent_state(self, state: AgentState) -> None:
        """Persist a complete agent state and its new history atomically."""
        if state.plan is not None and (
            state.profil is None or state.plan.profil != state.profil
        ):
            raise ValueError("Le profil de l'etat doit correspondre au profil du plan.")
        self._valider_semaine(state.plan, state.semaine_courante)
        metadata = _AgentMetadata(
            date_debut=state.date_debut,
            volume_base_hebdomadaire_km=state.volume_base_hebdomadaire_km,
            validation_explicite_charge=state.validation_explicite_charge,
        )
        with self._connection() as connection:
            if state.profil is not None:
                self._save_profile(connection, state.profil)
            connection.execute(
                """
                INSERT INTO agent_metadata (id, payload)
                VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET payload = excluded.payload
                """,
                (metadata.model_dump_json(),),
            )
            if state.plan is not None:
                self._save_plan(
                    connection,
                    state.plan,
                    state.semaine_courante,
                    state.reponse,
                )
            else:
                connection.execute("DELETE FROM training_plan WHERE id = 1")
            for retour in state.historique_retours:
                self._save_feedback(connection, retour)
            if (
                state.reponse is not None
                and state.reponse.action == ActionAgent.SEMAINE_ADAPTEE
            ):
                if (
                    state.reponse.plan is None
                    or state.reponse.semaine_courante is None
                ):
                    raise ValueError("La reponse d'adaptation est incomplete.")
                self._save_adaptation(connection, state.reponse)

    def load_agent_state(self) -> AgentState | None:
        """Rebuild the agent's validated state from persisted domain data."""
        with self._connection() as connection:
            profile_row = connection.execute(
                "SELECT payload FROM runner_profile WHERE id = 1"
            ).fetchone()
            plan_row = connection.execute(
                """
                SELECT payload, current_week_payload, response_payload
                FROM training_plan WHERE id = 1
                """
            ).fetchone()
            metadata_row = connection.execute(
                "SELECT payload FROM agent_metadata WHERE id = 1"
            ).fetchone()
            feedback_rows = connection.execute(
                "SELECT payload FROM session_feedback ORDER BY id"
            ).fetchall()

        if profile_row is None:
            return None
        profile = ProfilCoureur.model_validate_json(profile_row["payload"])
        plan = (
            Plan.model_validate_json(plan_row["payload"])
            if plan_row is not None
            else None
        )
        current_week = (
            SemaineEntrainement.model_validate_json(
                plan_row["current_week_payload"]
            )
            if plan_row is not None and plan_row["current_week_payload"] is not None
            else None
        )
        response = (
            ReponseAgent.model_validate_json(plan_row["response_payload"])
            if plan_row is not None and plan_row["response_payload"] is not None
            else None
        )
        metadata = (
            _AgentMetadata.model_validate_json(metadata_row["payload"])
            if metadata_row is not None
            else None
        )
        return AgentState(
            profil=profile,
            plan=plan,
            semaine_courante=current_week,
            historique_retours=[
                RetourSeance.model_validate_json(row["payload"])
                for row in feedback_rows
            ],
            reponse=response,
            date_debut=metadata.date_debut if metadata is not None else date.today(),
            volume_base_hebdomadaire_km=(
                metadata.volume_base_hebdomadaire_km
                if metadata is not None
                else None
            ),
            validation_explicite_charge=(
                metadata.validation_explicite_charge
                if metadata is not None
                else False
            ),
        )

    def load_chat_state(self) -> AgentState:
        """Return persisted agent state or an empty state for a new chat."""
        state = self.load_agent_state()
        return state if state is not None else AgentState()

    @staticmethod
    def _save_profile(
        connection: sqlite3.Connection,
        profil: ProfilCoureur,
    ) -> None:
        connection.execute(
            """
            INSERT INTO runner_profile (id, payload) VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET payload = excluded.payload
            """,
            (profil.model_dump_json(),),
        )

    @staticmethod
    def _save_plan(
        connection: sqlite3.Connection,
        plan: Plan,
        semaine_courante: SemaineEntrainement | None,
        reponse: ReponseAgent | None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO training_plan (
                id, payload, current_week_payload, response_payload
            ) VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                payload = excluded.payload,
                current_week_payload = excluded.current_week_payload,
                response_payload = excluded.response_payload
            """,
            (
                plan.model_dump_json(),
                semaine_courante.model_dump_json() if semaine_courante else None,
                reponse.model_dump_json() if reponse else None,
            ),
        )

    @staticmethod
    def _save_feedback(
        connection: sqlite3.Connection,
        retour: RetourSeance,
    ) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO session_feedback (session_id, payload)
            VALUES (?, ?)
            """,
            (retour.seance_id, retour.model_dump_json()),
        )

    @staticmethod
    def _save_adaptation(
        connection: sqlite3.Connection,
        reponse: ReponseAgent,
    ) -> None:
        if reponse.semaine_courante is None:
            raise ValueError("L'adaptation doit contenir sa semaine courante.")
        connection.execute(
            """
            INSERT OR IGNORE INTO plan_adaptation (week_number, payload)
            VALUES (?, ?)
            """,
            (reponse.semaine_courante.numero, reponse.model_dump_json()),
        )

    @staticmethod
    def _valider_semaine(
        plan: Plan | None,
        semaine: SemaineEntrainement | None,
    ) -> None:
        if semaine is not None and (
            plan is None
            or not any(
                candidate == semaine
                for candidate in plan.semaines
            )
        ):
            raise ValueError(
                "La semaine courante doit correspondre a une semaine du plan sauvegarde."
            )
