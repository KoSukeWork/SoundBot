"""Switch the native catalog and Chroma storage using verified offline copies."""

import argparse
from contextlib import closing, ExitStack
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import config
from core.data_migration import inventory, sqlite_summary, validate_roots, write_json
from core.storage_paths import NATIVE_STORAGE, directory_lock, native_storage_paths


def storage_status(profile):
    catalog, vectors = native_storage_paths(profile)
    pointer = profile / NATIVE_STORAGE
    saved = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    return {"catalog": str(catalog), "vectors": str(vectors), "previous": saved.get("previous")}


def verify_catalog(path):
    if not path.is_file():
        raise ValueError("找不到 SoundBot 目录数据库")
    summary = sqlite_summary(path)
    if not {"files", "projects", "file_artifacts", "index_manifests"}.issubset(summary):
        raise ValueError("目录数据库不兼容")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone() != ("9",):
            raise ValueError("需要 v9 目录数据库")
    return summary


def lock_stores(stack, *stores):
    for catalog in sorted({catalog for catalog, _ in stores}):
        stack.enter_context(directory_lock(catalog / "db", "soundbot-native.lock"))
    for vectors in sorted({vectors for _, vectors in stores}):
        stack.enter_context(directory_lock(vectors))


def move(profile, selected):
    selected = Path(selected).absolute()
    if any(path.is_symlink() or path.is_junction() for path in [selected, *selected.parents]):
        raise ValueError("请选择本机的普通目录")
    folder = selected / "SoundBot Library"
    with ExitStack() as locks:
        locks.enter_context(directory_lock(profile, ".native-storage-change.lock"))
        catalog, vectors = native_storage_paths(profile)
        for source in {catalog, vectors}:
            validate_roots(source, folder)
        if not folder.parent.is_dir():
            raise ValueError("目标目录不可用")
        locks.enter_context(directory_lock(selected, ".soundbot-storage-destination.lock"))
        if folder.exists():
            raise FileExistsError(f"目标库已存在，未覆盖任何文件: {folder}")
        lock_stores(locks, (catalog, vectors))
        db = catalog / "db/soundbot.db"
        expected = verify_catalog(db)
        manifest = inventory(vectors, ["chroma_projects"])
        bytes_needed = db.stat().st_size + sum(item.get("size", 0) for item in manifest.values())
        if shutil.disk_usage(selected).free < bytes_needed:
            raise OSError("目标磁盘空间不足")
        with TemporaryDirectory(prefix=".soundbot-copy-", dir=selected) as directory:
            stage = Path(directory)
            (stage / "db").mkdir()
            target_db = stage / "db/soundbot.db"
            with (closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as source,
                  closing(sqlite3.connect(target_db)) as target):
                source.backup(target)
            if verify_catalog(target_db) != expected:
                raise RuntimeError("目录数据库副本校验未通过")
            if (vectors / "chroma_projects").exists():
                shutil.copytree(vectors / "chroma_projects", stage / "chroma_projects")
                if inventory(stage, ["chroma_projects"]) != manifest:
                    raise RuntimeError("CLAP 索引副本校验未通过")
                for index in (stage / "chroma_projects").rglob("chroma.sqlite3"):
                    if sqlite_summary(index) != sqlite_summary(vectors / index.relative_to(stage)):
                        raise RuntimeError("CLAP 索引数据库校验未通过")
            stage.rename(folder)
        snapshot = {"catalog": str(folder), "vectors": str(folder),
                    "previous": {"catalog": str(catalog), "vectors": str(vectors)}}
        write_json(profile / NATIVE_STORAGE, snapshot)
        return snapshot


def rollback(profile):
    with ExitStack() as locks:
        locks.enter_context(directory_lock(profile, ".native-storage-change.lock"))
        current = storage_status(profile)
        previous = current["previous"]
        if not previous:
            raise ValueError("无可回滚的数据目录")
        catalog, vectors = (Path(previous[key]) for key in ("catalog", "vectors"))
        if not all(path.is_absolute() and path.is_dir() for path in (catalog, vectors)):
            raise ValueError("上一份数据目录不可用")
        lock_stores(locks, (Path(current["catalog"]), Path(current["vectors"])), (catalog, vectors))
        verify_catalog(catalog / "db/soundbot.db")
        for index in (vectors / "chroma_projects").rglob("chroma.sqlite3"):
            sqlite_summary(index)
        snapshot = {**previous, "previous": {key: current[key] for key in ("catalog", "vectors")}}
        write_json(profile / NATIVE_STORAGE, snapshot)
        return snapshot


def cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--to", type=Path)
    action.add_argument("--rollback", action="store_true")
    action.add_argument("--status", action="store_true")
    options = parser.parse_args(argv)
    profile = config.get_user_data_dir()
    try:
        if options.status:
            result = storage_status(profile)
        else:
            result = rollback(profile) if options.rollback else move(profile, options.to)
    except Exception as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), flush=True)
        return 1
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0
