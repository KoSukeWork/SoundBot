"""Start the fork's resumable CLAP indexer beside the native catalog."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
import json
import logging
import os
from pathlib import Path
import socket
import sqlite3
import threading

from fastapi import FastAPI, HTTPException, Request

import config
from core import database
from core.mcp_service import MCPService, MCPSettings
from core.storage_paths import directory_lock
from models.schemas import SearchRequest

log = logging.getLogger(__name__)
VECTOR_KINDS = ("audio_vector", "text_vector")

# Rust owns file and project mutations. Enqueue vector work in the transaction
# that changes an asset, so a process exit between the mutation and polling
# the queue cannot strand an unindexed file.
QUEUE_SQL = """
CREATE TRIGGER IF NOT EXISTS soundbot_vector_insert AFTER INSERT ON files
WHEN new.missing=0
BEGIN
    INSERT OR IGNORE INTO file_artifacts(project_id,file_uuid,kind,source_fingerprint)
    VALUES(new.project_id,new.file_uuid,'audio_vector',new.source_fingerprint),
          (new.project_id,new.file_uuid,'text_vector',new.source_fingerprint);
END;
CREATE TRIGGER IF NOT EXISTS soundbot_vector_update AFTER UPDATE OF
    path,filename,tags,source_fingerprint,missing,user_title,user_description,
    title,description,ucs,keywords ON files
WHEN new.missing IS NOT old.missing OR new.path IS NOT old.path
    OR new.source_fingerprint IS NOT old.source_fingerprint
    OR new.filename IS NOT old.filename OR new.tags IS NOT old.tags
    OR new.user_title IS NOT old.user_title OR new.user_description IS NOT old.user_description
    OR new.title IS NOT old.title OR new.description IS NOT old.description
    OR new.ucs IS NOT old.ucs OR new.keywords IS NOT old.keywords
BEGIN
    DELETE FROM file_artifacts WHERE new.missing!=0 AND file_uuid=new.file_uuid
        AND kind IN ('audio_vector','text_vector');
    INSERT INTO file_artifacts(project_id,file_uuid,kind,state,source_fingerprint)
        SELECT new.project_id,new.file_uuid,k.kind,'stale',new.source_fingerprint
        FROM (SELECT 'audio_vector' AS kind UNION ALL SELECT 'text_vector') k
        WHERE new.missing=0 AND (k.kind='text_vector' OR new.missing IS NOT old.missing
            OR new.path IS NOT old.path OR new.source_fingerprint IS NOT old.source_fingerprint)
        ON CONFLICT(project_id,file_uuid,kind) DO UPDATE SET
            state='stale', source_fingerprint=excluded.source_fingerprint,
            error_code=NULL, error_message=NULL, updated_at=CURRENT_TIMESTAMP;
END;
"""


class NativeCatalog(database.DatabaseManager):
    """Reuse the fork's job and artifact operations without owning the schema."""

    def _get_connection(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = Path(self.db_path).resolve().as_uri() + "?mode=rw"
            conn = sqlite3.connect(uri, uri=True, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def _init_db(self):
        with self.get_cursor() as cursor:
            version = cursor.execute(
                "SELECT value FROM schema_meta WHERE key='schema_version'"
            ).fetchone()
            if version is None or version[0] != "9":
                raise RuntimeError("需要已启动的 SoundBot 2.1 原生音效库")
            cursor.executescript(QUEUE_SQL)
        with self.transaction(), self.get_cursor() as cursor:
            for kind in VECTOR_KINDS:
                cursor.execute("""
                    INSERT OR IGNORE INTO file_artifacts(project_id,file_uuid,kind,source_fingerprint)
                    SELECT project_id,file_uuid,?,source_fingerprint FROM files WHERE missing=0
                """, (kind,))
            cursor.execute("""
                UPDATE file_artifacts SET state='pending'
                WHERE kind IN ('audio_vector','text_vector') AND state='processing'
            """)
            cursor.execute("""
                UPDATE jobs SET state='failed',stage='interrupted',
                    error_code='job_interrupted',updated_at=CURRENT_TIMESTAMP
                WHERE kind LIKE 'index_auto_%' AND state IN ('pending','running')
            """)

    def update_audio_metadata(self, project_id, file_uuid, metadata):
        # The indexer can use a fresh probe for inference on old rows. Rust
        # is the sole writer of source media properties and waveform caches.
        return None

    def set_artifact_state(self, project_id, file_uuid, kind, state, *,
                           source_fingerprint=None, engine_fingerprint=None,
                           error_code=None, error_message=None):
        if kind not in VECTOR_KINDS:
            raise ValueError(f"Unexpected GPU artifact: {kind}")
        with self.get_cursor() as cursor:
            cursor.execute("""
                UPDATE file_artifacts SET state=?, source_fingerprint=coalesce(?,source_fingerprint),
                    engine_fingerprint=coalesce(?,engine_fingerprint),
                    error_code=?, error_message=?, updated_at=CURRENT_TIMESTAMP
                WHERE project_id=? AND file_uuid=? AND kind=? AND state='processing'
                  AND (? IS NULL OR EXISTS (SELECT 1 FROM files f WHERE f.file_uuid=file_artifacts.file_uuid
                        AND f.source_fingerprint IS ?))
            """, (state, source_fingerprint, engine_fingerprint, error_code, error_message, project_id, file_uuid, kind,
                  source_fingerprint, source_fingerprint))
            return cursor.rowcount == 1

    def pending_projects(self, include_failed):
        with self.get_cursor() as cursor:
            return [row[0] for row in cursor.execute("""
                SELECT p.id FROM projects p WHERE EXISTS (
                    SELECT 1 FROM file_artifacts a
                    WHERE a.project_id=p.id AND a.kind IN ('audio_vector','text_vector')
                    AND (a.state IN ('pending','stale') OR (? AND a.state='failed'))
                )
            """, (include_failed,))]

    def search_rows(self, project_id, ids):
        if not ids:
            return []
        with self.get_cursor() as cursor:
            rows = cursor.execute("""
                SELECT file_uuid AS id,filename,path,duration,sample_rate,channels,format,
                    file_size AS size,coalesce(user_title,title) AS title,
                    coalesce(user_description,description) AS description,tags,ucs,favorite,canonical_path
                FROM files WHERE project_id=? AND missing=0
                    AND file_uuid IN (SELECT value FROM json_each(?))
            """, (project_id, json.dumps(ids))).fetchall()
        by_id = {}
        for record in rows:
            row = dict(record)
            row["tags"] = json.loads(row["tags"] or "[]")
            row["folder_key"] = row.pop("canonical_path").rsplit("/", 1)[0]
            by_id[row["id"]] = row
        return [by_id[file_id] for file_id in ids if file_id in by_id]


def create_app(backend, port):
    profile = config.get_user_data_dir()
    token = os.environ["SOUNDBOT_IPC_TOKEN"]
    path = profile / "db" / "soundbot.db"
    state = {"loading": True, "paused": False, "error": None, "embedder": None}
    stopping = asyncio.Event()
    model = None

    async def search(query):
        if not state["embedder"]:
            raise HTTPException(503, state["error"] or "CLAP 正在加载")
        return await backend.search_audio(query)

    async def index():
        from core.embedder import get_embedder

        first_pass = True
        try:
            state["embedder"] = await backend._run_model_work(get_embedder)
            if not state["embedder"]:
                raise RuntimeError("CLAP 模型不可用，请检查 SOUNDBOT_MODELS_PATH")
        except Exception as exc:
            state["error"] = str(exc)
            log.exception("CLAP startup failed")
            return
        finally:
            state["loading"] = False

        for project in model.get_all_projects():
            if stopping.is_set():
                return
            project_id = project["id"]
            counts = model.get_artifact_counts(project_id)
            for kind, get_indexer in (
                ("audio_vector", backend._get_active_audio_indexer),
                ("text_vector", backend._get_active_text_indexer),
            ):
                if not counts[kind]["ready"]:
                    continue
                try:
                    indexer = await backend._run_model_work(get_indexer, project_id)
                    manifest = await backend._run_model_work(indexer.get_manifest)
                    if manifest["count"] == 0 and not manifest["needs_rebuild"]:
                        model.mark_project_artifacts(project_id, [kind])
                except Exception:
                    log.exception("Could not verify existing %s collection for %s", kind, project_id)

        while not stopping.is_set():
            if not state["paused"]:
                for project in model.pending_projects(first_pass):
                    job = model.get_index_job(project)
                    if not first_pass and job and job["error_code"] == "index_job_failed":
                        continue  # An incompatible engine or failed storage needs attention.
                    backend._schedule_project_reconcile(project, VECTOR_KINDS, reason="native_catalog")
                first_pass = False
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stopping.wait(), timeout=1)

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal model
        import soundbot_mcp

        with directory_lock(config.get_data_dir()):
            model = NativeCatalog(str(path))
            database._db_manager = model
            soundbot_mcp.native_search = search
            soundbot_mcp.native_export = backend.export_clip_with_fade
            mcp = MCPService(port)
            _app.state.mcp = mcp
            await mcp.start()
            indexing = asyncio.create_task(index())
            try:
                yield
            finally:
                backend._shutting_down = True
                stopping.set()
                await mcp.stop()
                await indexing
                await asyncio.gather(
                    *(work["task"] for work in list(backend._automatic_index_tasks.values())),
                    return_exceptions=True,
                )
                model._get_connection().close()

    app = FastAPI(lifespan=lifespan)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        from fastapi.responses import JSONResponse

        if not hmac.compare_digest(request.headers.get("x-soundbot-ipc", ""), token):
            return JSONResponse({"detail": "Desktop authorization required"}, status_code=403)
        return await call_next(request)

    @app.get("/status")
    async def status(request: Request, project_id: str | None = None):
        embedder = state["embedder"]
        return {
            "available": True, "model_loaded": embedder is not None, "loading": state["loading"],
            "device": str(embedder.device) if embedder else None, "error": state["error"],
            "paused": state["paused"], "mcp": request.app.state.mcp.status(),
            "artifacts": model.get_artifact_counts(project_id) if project_id else None,
            "job": model.get_index_job(project_id) if project_id else None,
        }

    @app.post("/search")
    async def search_catalog(query: SearchRequest):
        result = await search(query)
        rows = model.search_rows(query.project_id, [item.audio_file.id for item in result.results])
        return {"files": rows, "total": result.total,
                "next_cursor": query.page + 1 if query.page < result.total_pages else None}

    @app.post("/pause")
    async def pause(request: Request):
        options = await request.json()
        state["paused"] = options.get("paused") is True
        if state["paused"]:
            with model.get_cursor() as cursor:
                cursor.execute("""
                    UPDATE jobs SET cancel_requested=1
                    WHERE kind LIKE 'index_auto_%' AND state IN ('pending','running')
                """)
        return {"paused": state["paused"]}

    @app.post("/mcp")
    async def configure_mcp(settings: MCPSettings, request: Request):
        try:
            return await request.app.state.mcp.configure(settings)
        except OSError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app


def run(backend):
    import uvicorn

    # Only the parent Electron process holds the writer. EOF also stops the
    # worker if Electron exits without running its normal shutdown handler.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        app = create_app(backend, port)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=15))
        def watch_parent():
            import sys
            sys.stdin.buffer.read()
            server.should_exit = True
        threading.Thread(target=watch_parent, daemon=True).start()
        print(f"BOUND_PORT={port}", flush=True)
        server.run(sockets=[sock])
