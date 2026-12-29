"""The only way anything gets changed.

The agent may propose an action. This module checks the proposal against the
ontology, holds it until a person with the right role decides, checks it again,
and records every step. None of that depends on the model behaving well.

"Executing" an action here means recording it. A real deployment would call
the business system at that point.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ontology import Action, Ontology
from .query import Engine
from .warehouse import DATA

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'executed', 'rejected', 'blocked')),
    once INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    decided_by TEXT
);
-- The database itself refuses a duplicate, even if two requests race.
CREATE UNIQUE INDEX IF NOT EXISTS one_open_action_per_target
    ON proposals (action, target) WHERE once = 1 AND status IN ('pending', 'executed');
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT NOT NULL,
    hash TEXT NOT NULL
);
"""


class Blocked(ValueError):
    """The action breaks a rule. The message says which one."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ActionGate:
    def __init__(self, ontology: Ontology, engine: Engine, path: Path | str = DATA / "operations.db"):
        self.o = ontology
        self.engine = engine
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---- what the agent can call -----------------------------------------

    def propose(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        """Check a proposed action. If it passes, it waits for a person to approve it."""
        try:
            action = self.o.actions.get(name)
            if action is None:
                raise Blocked(f"There is no action '{name}'. Allowed actions: {', '.join(self.o.actions)}")
            self._check_params(action, params)
            target = params[action.target.param]
            self._check_target(action, target)
            with self.db:
                row = self.db.execute(
                    "INSERT INTO proposals (action, target, params, status, once, created_at) "
                    "VALUES (?, ?, ?, 'pending', ?, ?)",
                    (name, target, json.dumps(params), action.once_per_target, _now()),
                )
                self._log("proposed", {"id": row.lastrowid, "action": name, "params": params})
            return {"status": "pending_approval", "proposal_id": row.lastrowid, "approver_roles": action.approver_roles}
        except sqlite3.IntegrityError:
            reason = f"{name} is already pending or done for this {action.target.object}"
        except Blocked as error:
            reason = str(error)
        with self.db:
            self._log("blocked", {"action": name, "params": params, "reason": reason})
        return {"status": "blocked", "reason": reason}

    # ---- what a person can call ------------------------------------------

    def decide(self, proposal_id: int, approve: bool, user: str, role: str) -> str:
        """Approve or reject a pending proposal and return its new status."""
        row = self.db.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is None or row["status"] != "pending":
            raise Blocked("This proposal is not waiting for a decision")
        action = self.o.actions[row["action"]]
        if role not in action.approver_roles:
            with self.db:
                self._log("approval_denied", {"id": proposal_id, "user": user, "role": role})
            raise Blocked(f"{role} cannot decide this. It needs: {', '.join(action.approver_roles)}")

        status, detail = "rejected", {"id": proposal_id, "user": user, "role": role}
        if approve:
            try:
                # Things may have changed since the proposal was made.
                self._check_params(action, json.loads(row["params"]))
                self._check_target(action, row["target"])
                status = "executed"
            except Blocked as error:
                status, detail["reason"] = "blocked", str(error)
        with self.db:
            changed = self.db.execute(
                "UPDATE proposals SET status = ?, decided_by = ? WHERE id = ? AND status = 'pending'",
                (status, user, proposal_id),
            )
            if changed.rowcount != 1:
                raise Blocked("Someone else has just decided this proposal")
            self._log(status, detail)
        return status

    def proposals(self, status: str | None = None) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM proposals WHERE ? IS NULL OR status = ? ORDER BY id DESC", (status, status))
        return [{**dict(row), "params": json.loads(row["params"])} for row in rows]

    def audit(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM audit ORDER BY seq DESC")
        return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]

    def audit_is_intact(self) -> bool:
        """Each entry's hash covers the one before it, so an edited entry breaks the chain."""
        previous = ""
        for row in self.db.execute("SELECT * FROM audit ORDER BY seq"):
            if row["hash"] != self._hash(previous, row["at"], row["event"], row["detail"]):
                return False
            previous = row["hash"]
        return True

    # ---- checks ------------------------------------------------------------

    def _check_params(self, action: Action, params: dict[str, Any]) -> None:
        if not isinstance(params, dict):
            raise Blocked("params must be an object")
        unknown, missing = set(params) - set(action.params), set(action.params) - set(params)
        if unknown:
            raise Blocked(f"Unknown parameter: {', '.join(sorted(unknown))}")
        if missing:
            raise Blocked(f"Missing parameter: {', '.join(sorted(missing))}")
        for name, spec in action.params.items():
            value = params[name]
            if spec.type == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise Blocked(f"{name} must be a number")
                if spec.min is not None and value < spec.min:
                    raise Blocked(f"{name} is {value:g}, below the minimum of {spec.min:g}")
                if spec.max is not None and value > spec.max:
                    raise Blocked(f"{name} is {value:g}, above the maximum of {spec.max:g}")
            else:
                if not isinstance(value, str):
                    raise Blocked(f"{name} must be text")
                if spec.min_length and len(value.strip()) < spec.min_length:
                    raise Blocked(f"{name} needs at least {spec.min_length} characters")
                if spec.max_length and len(value) > spec.max_length:
                    raise Blocked(f"{name} can have at most {spec.max_length} characters")

    def _check_target(self, action: Action, target: str) -> None:
        found = self.engine.get(action.target.object, target)
        if found is None:
            raise Blocked(f"No {action.target.object} has the ID '{target}'")
        for ref in action.requires:
            if not found["rules"][ref]:
                raise Blocked(f"{ref} is not true for this {action.target.object}. {self.o.rules[ref].description.strip()}")

    # ---- audit log -----------------------------------------------------------

    @staticmethod
    def _hash(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def _log(self, event: str, detail: dict[str, Any]) -> None:
        last = self.db.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        at, text = _now(), json.dumps(detail, default=str)
        self.db.execute(
            "INSERT INTO audit (at, event, detail, hash) VALUES (?, ?, ?, ?)",
            (at, event, text, self._hash(last["hash"] if last else "", at, event, text)),
        )
