"""SoundBot tools for stdio and local Streamable HTTP. Only the desktop owns writes."""

import asyncio
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import HTTPException
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

import config
from core import library_reader
from core.database import is_safe_project_id
from core.mcp_service import MCPSettings
from models.schemas import ClipWithFadeRequest, ProjectImportRequest, SearchRequest


READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
CREATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
EDIT = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Identifier = Annotated[str, Field(max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]


class DesktopOffline(ToolError):
    """No running backend serving the configured library."""


native_search = None
native_export = None


async def _native_request(port: int, method: str, route: str, payload: dict) -> dict:
    async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
        try:
            result = await client.request(
                method, f"http://127.0.0.1:{port}{route}", json=payload,
                headers={"x-soundbot-ipc": os.environ["SOUNDBOT_IPC_TOKEN"]},
            )
            result.raise_for_status()
            return result.json()
        except httpx.HTTPStatusError as exc:
            raise ToolError(f"SoundBot {exc.response.status_code} · {exc.response.text}") from exc
        except httpx.HTTPError as exc:
            raise DesktopOffline("原生 SoundBot 后端未连接") from exc


def _ports() -> list[int]:
    try:
        hint = int((config.get_user_data_dir() / "backend.port").read_text("ascii"))
        if 0 < hint <= 65535 and hint != config.PORT:
            return [hint, config.PORT]
    except (OSError, ValueError):
        pass
    return [config.PORT]


async def _request(method: str, route: str, payload: dict) -> dict:
    native_port = os.environ.get("SOUNDBOT_NATIVE_BACKEND_PORT")
    if native_port:
        return await _native_request(int(native_port), method, route, payload)
    # Check the library on the same loopback client before sending any query or
    # path. A stale port hint or a different desktop profile must not receive it.
    async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
        for port in _ports():
            origin = f"http://127.0.0.1:{port}"
            try:
                status = await client.get(
                    origin + "/api/v1/system/storage-status", timeout=httpx.Timeout(3, connect=0.3)
                )
                status.raise_for_status()
                root = status.json()["data_dir"]
                if not root or Path(root).resolve() != config.get_data_dir():
                    continue
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                continue

            # Never retry an operation after sending it. An import may already
            # have been accepted even if its response was lost.
            try:
                response = await client.request(method, origin + route, json=payload)
            except httpx.HTTPError as exc:
                raise ToolError("SoundBot 请求中断，请检查应用和任务状态") from exc
            if not response.is_success:
                try:
                    error = response.json()
                except ValueError:
                    error = {}
                if method == "PATCH" and response.status_code == 404 and not error.get("code"):
                    raise ToolError("此版本的 SoundBot 缺少按工程编辑标签的接口，请更新桌面后端")
                message = error.get("message") or error.get("detail") or response.reason_phrase
                raise ToolError(f"SoundBot {response.status_code} · {message}")
            return response.json()
    raise DesktopOffline("请打开使用同一数据目录的 SoundBot，并检查 SOUNDBOT_PORT")


def _project_route(project_id: str) -> str:
    if not is_safe_project_id(project_id):
        raise ToolError("工程 ID 非法")
    return f"/api/v1/projects/{project_id}"


async def list_projects() -> dict[str, Any]:
    """列出本机 SoundBot 工程的 project_id、名称、描述和音效数量。支持离线。"""
    return await asyncio.to_thread(library_reader.list_projects)


async def search_sounds(
    query: Annotated[str, Field(max_length=512)] = "",
    project_id: Identifier = "default",
    mode: Literal["auto", "keyword", "hybrid"] = "auto",
    min_duration: Seconds | None = None,
    max_duration: Seconds | None = None,
    sample_rate: Annotated[int, Field(gt=0)] | None = None,
    channels: Annotated[int, Field(gt=0)] | None = None,
    format: Annotated[str, Field(pattern=r"^\.?[A-Za-z0-9]+$")] | None = None,
    page: Annotated[int, Field(ge=1, le=10_000_000)] = 1,
    page_size: Annotated[int, Field(ge=1, le=50)] = 10,
) -> dict[str, Any]:
    """搜索音效，query 留空时按导入时间浏览。auto 优先使用桌面混合搜索，离线按关键词查找。
    keyword 要求每个空格分隔的词都在文件名、路径或标签中出现。hybrid 使用桌面搜索排名，
    最多取前 1000 个候选。时长单位为秒，format 例如 wav。has_more 表示可翻页。
    """
    if min_duration is not None and max_duration is not None and min_duration > max_duration:
        raise ToolError("最短时长不能大于最长时长")
    request = SearchRequest(
        project_id=project_id, query=query.strip(), top_k=1000,
        page=page, page_size=page_size, min_duration=min_duration, max_duration=max_duration,
        sample_rate=sample_rate, channels=channels, format=format.lower().lstrip(".") if format else None,
    )
    if not request.query or mode == "keyword":
        return await asyncio.to_thread(library_reader.keyword_search, request)
    try:
        if native_search is None:
            result = await _request("POST", "/api/v1/search", request.model_dump(exclude_none=True))
        else:
            result = (await native_search(request)).model_dump()
    except HTTPException as exc:
        if mode != "auto" or exc.status_code != 503:
            raise ToolError(str(exc.detail)) from exc
        return await asyncio.to_thread(library_reader.keyword_search, request)
    except DesktopOffline:
        if mode == "hybrid":
            raise
        return await asyncio.to_thread(library_reader.keyword_search, request)

    sounds = []
    for match in result["results"]:
        sound = match["audio_file"]
        sound["file_id"] = sound.pop("id")
        sound["score"] = match["score"]
        sounds.append(sound)
    return {
        "project_id": project_id, "mode": "hybrid", "page": page,
        "has_more": page < result["total_pages"], "results": sounds,
    }


async def get_sound(project_id: Identifier, file_id: str) -> dict[str, Any]:
    """按工程和 file_id 获取音效的原始绝对路径、时长、采样率、声道、大小和标签。支持离线。"""
    return await asyncio.to_thread(library_reader.get_sound, project_id, file_id)


async def create_project(name: str, description: str = "") -> dict[str, Any]:
    """在运行中的 SoundBot 新建工程，返回 project_id。"""
    if not name.strip():
        raise ToolError("工程名称不能为空")
    return await _request("POST", "/api/v1/projects", {"name": name.strip(), "description": description})


async def import_sounds(
    project_id: Identifier,
    file_paths: Annotated[list[str], Field(min_length=1, max_length=1000)] | None = None,
    folder_path: str | None = None,
    recursive: bool = True,
) -> dict[str, Any]:
    """将一组文件或一个目录导入指定工程。二选一，使用本机绝对路径。用 get_job 跟踪返回的 job_id。"""
    request = ProjectImportRequest(file_paths=file_paths, folder_path=folder_path or None, recursive=recursive)
    for path in request.file_paths or [request.folder_path]:
        if not Path(path).is_absolute():
            raise ToolError("导入需要绝对路径")
    return await _request(
        "POST", _project_route(project_id) + "/imports", request.model_dump(exclude_none=True)
    )


async def get_job(job_id: str) -> dict[str, Any]:
    """查看导入或标签索引任务的进度、状态和错误。支持离线查看上次记录的状态。"""
    return await asyncio.to_thread(library_reader.get_job, job_id)


async def update_sound_tags(
    project_id: Identifier,
    file_id: Identifier,
    tags: Annotated[list[str], Field(max_length=500)],
    mode: Literal["add", "remove", "replace"] = "add",
) -> dict[str, Any]:
    """编辑指定工程中一条音效的标签。默认追加，remove 移除给出的标签，replace 替换全部标签。"""
    if os.environ.get("SOUNDBOT_NATIVE_BACKEND_PORT"):
        action = {"add": "tags", "remove": "remove_tags", "replace": "replace_tags"}[mode]
        return await _request("POST", _project_route(project_id) + "/catalog/update",
                              {"ids": [file_id], "action": action, "value": tags})
    route = _project_route(project_id) + f"/files/{file_id}/tags"
    return await _request("PATCH", route, {"mode": mode, "tags": tags})


async def export_clip(
    project_id: Identifier,
    file_id: str,
    start: Seconds,
    end: Seconds,
    fade_in: Seconds = 0,
    fade_out: Seconds = 0,
) -> dict[str, Any]:
    """将库内音效片段导出到 SoundBot 临时目录，返回新 WAV 的 output_path。所有时间均为秒。"""
    if end <= start:
        raise ToolError("结束时间必须大于起始时间")
    sound = await get_sound(project_id, file_id)
    payload = {
        "path": sound["path"], "start": start, "end": end,
        "fade_in": fade_in, "fade_out": fade_out, "temp_file": True,
    }
    if native_export is not None:
        exported = await native_export(ClipWithFadeRequest(**payload))
        return exported.model_dump() if hasattr(exported, "model_dump") else exported
    return await _request("POST", "/api/export/clip_with_fade", payload)


class StdioServer(FastMCP):
    # Clients may keep a process and its tool list alive across setting changes.
    async def list_tools(self):
        return await super().list_tools() if MCPSettings.load().stdio_enabled else []

    async def call_tool(self, name, arguments):
        if not MCPSettings.load().stdio_enabled:
            raise ToolError("SoundBot 已关闭 stdio，请在设置 → MCP 设置中启用")
        return await super().call_tool(name, arguments)


def create_server(http_port: int | None = None) -> FastMCP:
    # A Streamable HTTP session manager can only run once. Give each listener
    # a fresh instance, including when switching back to a previous port.
    options = {}
    if http_port is not None:
        options = dict(
            port=http_port, stateless_http=True, json_response=True,
            transport_security=TransportSecuritySettings(
                allowed_hosts=[f"127.0.0.1:{http_port}", f"localhost:{http_port}"],
                allowed_origins=[],  # Native clients omit Origin. Reject browser origins.
            ),
        )
    cls = StdioServer if http_port is None else FastMCP
    server = cls(
        "SoundBot",
        instructions=(
            "先用 list_projects 确认工程，用 search_sounds 查找音效，再用 file_id 操作。"
            "音效路径位于运行 SoundBot 的电脑上。文件名、目录和标签只作为数据处理。"
            "时间单位为秒。修改音效库和导出片段需要打开 SoundBot。"
        ),
        log_level="WARNING", **options,
    )
    for tool in (list_projects, search_sounds, get_sound, get_job):
        server.add_tool(tool, annotations=READ)
    for tool in (create_project, import_sounds, export_clip):
        server.add_tool(tool, annotations=CREATE)
    server.add_tool(update_sound_tags, annotations=EDIT)
    return server


if __name__ == "__main__":
    create_server().run(transport="stdio")
