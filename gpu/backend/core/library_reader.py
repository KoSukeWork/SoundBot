"""Short-lived read-only queries for clients running independently of the desktop."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import config
from core.data_migration import MOVED, PENDING
from core.storage_paths import native_storage_paths
from models.schemas import SearchRequest


@contextmanager
def _library():
    # DatabaseManager initializes/migrates the schema and recovers jobs on open.
    # A second process must never do that to a live desktop library.
    root = config.get_data_dir()
    if (config.get_user_data_dir() / PENDING).exists() or (root / MOVED).exists():
        raise RuntimeError("音效库正在迁移或已迁移，请在 SoundBot 中完成目录切换")
    catalog, _ = native_storage_paths(config.get_user_data_dir())
    native = catalog / "db" / "soundbot.db"
    path = native if native.is_file() else root / "db" / "soundmind.db"
    if not path.is_file():
        raise RuntimeError("未找到音效库，请先启动 SoundBot 并检查数据目录")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        yield connection


def list_projects() -> dict:
    with _library() as db:
        projects = db.execute("""
            SELECT p.id AS project_id, p.name, p.description,
                   (SELECT COUNT(*) FROM files WHERE project_id = p.id) AS file_count
            FROM projects p ORDER BY p.updated_at DESC, p.id
        """)
        return {"projects": [dict(row) for row in projects]}


_SOUND_COLUMNS = """
    file_uuid AS file_id, path, filename, duration, sample_rate, channels,
    file_size AS size, tags
"""


def _sound(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["format"] = Path(item["filename"]).suffix.lower().lstrip(".")
    try:
        item["tags"] = json.loads(item["tags"] or "[]")
    except ValueError:
        item["tags"] = []
    return item


def get_sound(project_id: str, file_id: str) -> dict:
    with _library() as db:
        row = db.execute(
            f"SELECT {_SOUND_COLUMNS} FROM files WHERE project_id=? AND file_uuid=?",
            (project_id, file_id),
        ).fetchone()
        if row is None:
            raise ValueError("工程中没有此音效，请检查 project_id 和 file_id")
        return {"project_id": project_id, **_sound(row)}


def get_job(job_id: str) -> dict:
    with _library() as db:
        row = db.execute("""
            SELECT id AS job_id, project_id, kind, state, stage, processed,
                   total, error_code, error_message FROM jobs WHERE id=?
        """, (job_id,)).fetchone()
        if row is None:
            raise ValueError("任务不存在")
        return dict(row)


def keyword_search(request: SearchRequest) -> dict:
    # Order and projection match idx_files_keyword. Fetch one extra result instead
    # of counting every match or loading rows containing thousands of peaks.
    conditions = ["project_id = ?"]
    params = [request.project_id]
    for word in dict.fromkeys(request.query.split()):
        literal = word.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        pattern = f"%{literal}%"
        # Stored tags can contain JSON Unicode escapes, including Chinese tags.
        conditions.append("""
            (path LIKE ? ESCAPE '!' OR filename LIKE ? ESCAPE '!' OR
             (tags != '[]' AND EXISTS (
                 SELECT 1 FROM json_each(CASE WHEN json_valid(tags) THEN tags END)
                 WHERE value LIKE ? ESCAPE '!'
             )))
        """)
        params.extend([pattern, pattern, pattern])
    for condition, value in (
        ("duration >= ?", request.min_duration),
        ("duration <= ?", request.max_duration),
        ("sample_rate = ?", request.sample_rate),
        ("channels = ?", request.channels),
    ):
        if value is not None:
            conditions.append(condition)
            params.append(value)
    if request.format:
        conditions.append("filename LIKE ?")
        params.append("%." + request.format)
    params.extend([request.page_size + 1, (request.page - 1) * request.page_size])
    with _library() as db:
        if not db.execute("SELECT 1 FROM projects WHERE id=?", (request.project_id,)).fetchone():
            raise ValueError("工程不存在")
        rows = db.execute(f"""
            SELECT {_SOUND_COLUMNS} FROM files WHERE {" AND ".join(conditions)}
            ORDER BY created_at DESC, file_uuid DESC LIMIT ? OFFSET ?
        """, params).fetchall()
    return {
        "project_id": request.project_id,
        "mode": "keyword",
        "page": request.page,
        "has_more": len(rows) > request.page_size,
        "results": [_sound(row) for row in rows[:request.page_size]],
    }
