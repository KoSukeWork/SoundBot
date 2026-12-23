"""Check project-scoped tag editing and its indexing transaction."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import main
from core.database import AudioFileRecord, DatabaseManager


class TagUpdateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        data = root / "音效 % #"
        self.enterContext(mock.patch.dict(os.environ, {
            "SOUNDBOT_USER_DATA_DIR": str(root), "SOUNDBOT_DATA_DIR": str(data),
        }))
        self.db = DatabaseManager(str(data / "db" / "soundmind.db"))
        self.addCleanup(self.db._get_connection().close)
        self.db.create_project("second", "音效")
        sound = AudioFileRecord(
            path=str(root / "tone_100%.wav"), filename="tone_100%.wav",
            duration=0.35, sample_rate=48000, channels=2, tags=json.dumps(["雨滴"]),
        )
        self.other_id = self.db.upsert_file(sound, "default")
        self.file_id = self.db.upsert_file(sound, "second")
        self.enterContext(mock.patch.object(main, "get_db_manager", return_value=self.db))

    async def test_update_refreshes_only_the_selected_project(self):
        indexer = mock.Mock()
        indexer.upsert_metadata = mock.AsyncMock(return_value={"indexed": 1})
        indexer.get_manifest.return_value = {}
        self.enterContext(mock.patch.object(main, "_get_active_text_indexer", return_value=indexer))
        background = main.BackgroundTasks()
        result = await main.update_project_file_tags(
            "second", self.file_id, main.schemas.TagEditRequest(tags=["rain", "雨滴"], mode="add"),
            background,
        )
        await background()
        self.assertEqual(result["tags"], ["雨滴", "rain"])
        self.assertEqual(self.db.get_job(result["job_id"])["state"], "completed")
        self.assertEqual(self.db.get_file_by_uuid(self.other_id, "default").get_tags(), ["雨滴"])
        indexer.upsert_metadata.assert_awaited_once()
        document, = indexer.upsert_metadata.await_args.args[0]
        self.assertEqual((document["project_id"], document["file_id"]), ("second", self.file_id))

    async def test_update_rolls_back_if_job_creation_fails(self):
        with (
            mock.patch.object(self.db, "create_job", side_effect=RuntimeError("job failed")),
            self.assertRaisesRegex(RuntimeError, "job failed"),
        ):
            await main.update_project_file_tags(
                "second", self.file_id, main.schemas.TagEditRequest(tags=[], mode="replace"),
                main.BackgroundTasks(),
            )
        self.assertEqual(self.db.get_file_by_uuid(self.file_id, "second").get_tags(), ["雨滴"])
