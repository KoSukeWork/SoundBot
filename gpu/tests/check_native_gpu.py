"""Exercise the native catalog, CUDA worker and HTTP MCP in a disposable profile."""
from array import array
import argparse
import asyncio
from contextlib import closing, contextmanager
import json
import math
import os
from subprocess import Popen, TimeoutExpired, run
if os.name == "nt":
    from subprocess import CREATE_NO_WINDOW
from pathlib import Path
import re
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import wave

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

GPU_SOURCE = Path(__file__).resolve().parents[1] / "backend" / "worker_entry.py"
TOKEN = "isolated-native-gpu-check"
HEADERS = {"x-soundbot-ipc": TOKEN}


@contextmanager
def service(command, env, log_path):
    flags = CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("wb") as log:
        child = Popen(command, env=env, stdin=-1, stdout=log, stderr=log, creationflags=flags)
        try:
            deadline = monotonic() + 45
            while monotonic() < deadline and child.poll() is None:
                text = log_path.read_text(encoding="utf-8", errors="replace")
                if found := re.search(r"^BOUND_PORT=(\d+)$", text, re.MULTILINE):
                    with httpx.Client(base_url=f"http://127.0.0.1:{found[1]}", headers=HEADERS,
                                      timeout=15, trust_env=False) as client:
                        yield client, int(found[1])
                    return
                sleep(.1)
            raise RuntimeError(f"Service did not bind:\n{log_path.read_text(errors='replace')}")
        finally:
            child.stdin.close()
            try:
                child.wait(35)
            except TimeoutExpired:
                child.kill()
                child.wait()


def request(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    assert response.is_success, (path, response.status_code, response.text)
    return response.json()


def until(check, seconds=90):
    deadline = monotonic() + seconds
    result = None
    while monotonic() < deadline:
        try:
            result = check()
        except httpx.TransportError:
            pass
        if result:
            return result
        sleep(.25)
    raise AssertionError(f"Timed out waiting for {check}, last result {result}")


def fixture(root):
    paths = []
    for i, hz in enumerate((220, 300, 440, 660, 880, 1320)):
        folder = root / ("selected folder" if i in (2, 3) else "other folder")
        folder.mkdir(exist_ok=True)
        dest = folder / f"spectral_{i:02}.wav"
        pcm = array("h", (int(12000 * math.sin(2 * math.pi * hz * t / 16000)) for t in range(20000)))
        if sys.byteorder != "little":
            pcm.byteswap()
        with wave.open(str(dest), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(pcm.tobytes())
        paths.append(str(dest))
    return paths


@contextmanager
def mcp_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    yield port


async def tools(port, commands):
    results = []
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (reader, writer, _):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            for name, options in commands:
                reply = await session.call_tool(name, options)
                assert not reply.isError, reply
                results.append(reply.structuredContent or json.loads(reply.content[0].text))
    return results


def artifacts(profile):
    with closing(sqlite3.connect(profile / "db/soundbot.db")) as db:
        return {(asset, kind): (state, updated) for asset, kind, state, updated in db.execute("""
            SELECT file_uuid,kind,state,updated_at FROM file_artifacts
            WHERE kind IN ('audio_vector','text_vector')
        """)}


def manifests(folder):
    with closing(sqlite3.connect(folder / "db/soundbot.db")) as db:
        return dict(db.execute("""
            SELECT kind,collection_name FROM index_manifests WHERE project_id='default'
        """))


def check(native, gpu, temp):
    profile = temp / "profile"
    source = temp / "external-indices"
    source.mkdir()
    logs = temp / "logs"
    logs.mkdir()
    env = {**os.environ, "SOUNDBOT_USER_DATA_DIR": str(profile), "SOUNDBOT_DATA_DIR": str(source),
           "SOUNDBOT_IPC_TOKEN": TOKEN, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONIOENCODING": "utf-8"}
    destination = temp / "迁移 target"
    destination.mkdir()

    def switch(*args, success=True):
        reply = run([*gpu, "--native-storage", *args], env=env, capture_output=True,
                    encoding="utf-8", timeout=45)
        assert (reply.returncode == 0) == success, (reply.stdout, reply.stderr)
        return json.loads(reply.stdout)

    gpu_command = [*gpu, "--native-gpu"]
    paths = fixture(temp)
    with service([native, "--native-service"], env, logs / "native.log") as (rust, native_port):
        env["SOUNDBOT_NATIVE_BACKEND_PORT"] = str(native_port)
        with mcp_port() as http_port, service(gpu_command, env, logs / "gpu.log") as (worker, _):
            def status():
                return request(worker, "GET", "/status", params={"project_id": "default"})
            try:
                until(lambda: status()["model_loaded"])
                result = status()
                assert result["device"].startswith("cuda"), result
                request(worker, "POST", "/pause", json={"paused": True})
                request(worker, "POST", "/mcp", json={"http_enabled": True, "port": http_port,
                                                      "stdio_enabled": True})
                [imported] = asyncio.run(tools(http_port, [("import_sounds", {
                    "project_id": "default", "file_paths": paths})]))
                job_id = imported["job_id"]
                until(lambda: request(rust, "GET", f"/api/v1/jobs/{job_id}")["state"] == "completed")
                assert len(artifacts(profile)) == 2 * len(paths)
                assert {v[0] for v in artifacts(profile).values()} == {"pending"}
                request(worker, "POST", "/pause", json={"paused": False})
                until(lambda: {v[0] for v in artifacts(profile).values()} == {"ready"})
                native_result = request(rust, "GET", "/api/v1/projects/default/catalog",
                                        params={"q": "spectral_02"})
                asset = native_result["files"][0]["id"]
                gpu_result = request(worker, "POST", "/search", json={
                    "query": "sine tone", "project_id": "default", "threshold": 0, "page_size": 6
                })
                assert asset in {row["id"] for row in gpu_result["files"]}, gpu_result
                [tagged, exported, found] = asyncio.run(tools(http_port, [
                    ("update_sound_tags", {"project_id": "default", "file_id": asset,
                                           "tags": ["共享目录"], "mode": "replace"}),
                    ("export_clip", {"project_id": "default", "file_id": asset, "start": 0, "end": .25}),
                    ("search_sounds", {"project_id": "default", "query": "共享目录", "mode": "keyword"}),
                ]))
                assert tagged["updated"] == 1, tagged
                assert Path(exported["output_path"]).is_file()
                assert found["results"][0]["file_id"] == asset, found
                until(lambda: {v[0] for v in artifacts(profile).values()} == {"ready"})
                query = {"query": "sine tone", "project_id": "default", "threshold": 0, "page_size": 1}
                folder = str(Path(paths[2]).parent)
                folder_scope = {"folder": folder}
                first = request(worker, "POST", "/search", json={**query, "scope": folder_scope})
                second = request(worker, "POST", "/search", json={
                    **query, "scope": folder_scope, "page": first["next_cursor"]
                })
                assert first["total"] == second["total"] == 2 and not second["next_cursor"]
                assert {row["filename"] for page in (first, second) for row in page["files"]} == {
                    "spectral_02.wav", "spectral_03.wav"
                }
                filtered = request(worker, "POST", "/search", json={
                    **query, "scope": {**folder_scope, "tag": "共享目录"}
                })
                assert [row["id"] for row in filtered["files"]] == [asset], filtered
                assert filtered["total"] == 1
                empty = request(worker, "POST", "/search", json={
                    **query, "scope": {**folder_scope, "tag": "共享目录", "favorite": True}
                })
                assert empty == {"files": [], "total": 0, "next_cursor": None}
                group = request(rust, "POST", "/api/v1/projects/default/folders",
                                json={"name": "CUDA scope"})["folder_id"]
                for action, value in [("group", group), ("favorite", True)]:
                    request(rust, "POST", "/api/v1/projects/default/catalog/update",
                            json={"ids": [asset], "action": action, "value": value})
                scoped = request(worker, "POST", "/search", json={
                    **query, "scope": {**folder_scope, "tag": "共享目录", "group": group, "favorite": True}
                })
                assert [row["id"] for row in scoped["files"]] == [asset], scoped
                until(lambda: {v[0] for v in artifacts(profile).values()} == {"ready"})

                previous = manifests(profile)
                rebuild = request(worker, "POST", "/rebuild", json={"project_id": "default"})["job_id"]
                job_path = f"/api/v1/jobs/{rebuild}"
                terminal = {"completed", "failed", "cancelled"}
                during = request(worker, "POST", "/search", json={**query, "scope": folder_scope})
                assert during["total"] == 2
                until(lambda: request(rust, "GET", job_path)["state"] in terminal)
                job = request(rust, "GET", job_path)
                assert job["state"] == "completed", job
                published = manifests(profile)
                assert len(previous) == len(published) == 2
                assert all(previous[kind] != published[kind] for kind in previous), published
                assert request(worker, "POST", "/search", json={**query, "scope": folder_scope})["total"] == 2
                unavailable = Path(paths[2])
                held = unavailable.with_suffix(".held")
                unavailable.rename(held)
                try:
                    interrupted_rebuild = request(worker, "POST", "/rebuild", json={
                        "project_id": "default"
                    })["job_id"]
                    failed_path = f"/api/v1/jobs/{interrupted_rebuild}"
                    until(lambda: request(rust, "GET", failed_path)["state"] in terminal)
                    failed = request(rust, "GET", failed_path)
                    assert failed["state"] == "failed", failed
                    assert manifests(profile) == published
                finally:
                    held.rename(unavailable)
                # A manual rebuild failure must not block later automatic work.
                [retagged] = asyncio.run(tools(http_port, [("update_sound_tags", {
                    "project_id": "default", "file_id": asset, "tags": ["共享目录", "重建后续跑"], "mode": "replace"
                })]))
                assert retagged["updated"] == 1
                until(lambda: (job := status()["job"]) and job["kind"] == "index_auto_native_catalog"
                      and job["state"] == "completed")
                assert {v[0] for v in artifacts(profile).values()} == {"ready"}
                assert "in use" in switch("--to", str(destination), success=False)["error"]
            except BaseException:
                print(status(), file=sys.stderr)
                print((logs / "gpu.log").read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
                raise

        before = artifacts(profile)
        interrupted = {(asset, "audio_vector"), (asset, "text_vector")}
        with closing(sqlite3.connect(profile / "db/soundbot.db")) as db, db:
            db.executemany("UPDATE file_artifacts SET state='processing' WHERE file_uuid=? AND kind=?",
                           interrupted)
        with service(gpu_command, env, logs / "gpu-restart.log") as (worker, _):
            until(lambda: {v[0] for v in artifacts(profile).values()} == {"ready"})
            after = artifacts(profile)
            assert {key for key in before if before[key] != after[key]} == interrupted
            assert request(worker, "GET", "/status")["mcp"]["running"]
            assert manifests(profile) == published
    moved = switch("--to", str(destination))
    target = Path(moved["catalog"])
    assert moved["previous"] == {"catalog": str(profile), "vectors": str(source)}
    assert target == Path(moved["vectors"]) == destination / "SoundBot Library"
    assert artifacts(target) == artifacts(profile)
    assert manifests(target) == published
    assert (source / "chroma_projects").is_dir() and (target / "chroma_projects").is_dir()
    conflict = temp / "existing"
    (conflict / "SoundBot Library").mkdir(parents=True)
    assert "已存在" in switch("--to", str(conflict), success=False)["error"]
    assert switch("--status")["catalog"] == str(target)
    with service([native, "--native-service"], env, logs / "native-moved.log") as (rust, native_port):
        env["SOUNDBOT_NATIVE_BACKEND_PORT"] = str(native_port)
        with service(gpu_command, env, logs / "gpu-moved.log") as (worker, _):
            until(lambda: request(worker, "GET", "/status")["model_loaded"])
            assert request(worker, "POST", "/search", json={**query, "scope": folder_scope})["total"] == 2
            assert request(rust, "GET", "/api/v1/projects/default/catalog", params={
                "q": "spectral_02"
            })["files"][0]["id"] == asset
    restored = switch("--rollback")
    assert restored["catalog"] == str(profile) and restored["vectors"] == str(source)
    assert Path(restored["previous"]["catalog"]) == target
    assert manifests(target) == manifests(profile) == published
    with service([native, "--native-service"], env, logs / "native-rollback.log") as (rust, native_port):
        env["SOUNDBOT_NATIVE_BACKEND_PORT"] = str(native_port)
        with service(gpu_command, env, logs / "gpu-rollback.log") as (worker, _):
            until(lambda: request(worker, "GET", "/status")["model_loaded"])
            assert request(worker, "POST", "/search", json={**query, "scope": folder_scope})["total"] == 2
    print(json.dumps({"wavs": len(paths), "device": result["device"], "keyword_and_clap": True,
                      "mcp_import_tag_search_export": True, "restored": len(interrupted),
                      "unchanged_artifacts": len(before) - len(interrupted),
                      "scoped_pagination": True, "rebuild": True, "storage_round_trip": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--gpu-executable", type=Path, help="Use the packaged CUDA worker")
    args = parser.parse_args()
    gpu = [str(args.gpu_executable.resolve())] if args.gpu_executable else [sys.executable, str(GPU_SOURCE)]
    with TemporaryDirectory(prefix="soundbot-native-gpu-") as directory:
        check(str(args.native.resolve()), gpu, Path(directory))
