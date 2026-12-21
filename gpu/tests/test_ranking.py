from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.ranking import (
    KeywordIndex,
    combined_scores,
    effective_weights,
    has_content_words,
    keyword_candidates,
    query_words,
    semantic_scores,
    stem,
    tokenize,
    z_scores,
)


def row(path, *, tags="[]", duration=1.0, sample_rate=48000, channels=2):
    return {
        "file_uuid": path,
        "path": path,
        "filename": path.replace("\\", "/").rsplit("/", 1)[-1],
        "duration": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "tags": tags,
    }


def index_of(*paths):
    return KeywordIndex([row(path) for path in paths])


def scores_of(query, *paths):
    """Keyword score per path, with unrelated files padding the word statistics."""
    filler = [f"S:/lib/other/unrelated_{i}.wav" for i in range(20)]
    index = index_of(*paths, *filler)
    return dict(zip(paths, index.score(query).tolist()))


class TokenizeTests(unittest.TestCase):
    def test_splits_the_ways_sound_libraries_name_files(self):
        self.assertEqual(tokenize("DoorSlam_Wood-01.final"), ["door", "slam", "wood", "01", "final"])
        self.assertEqual(tokenize("SFXDoor"), ["sfx", "door"])
        self.assertEqual(tokenize("WEAPSwrd_Sword In"), ["weap", "swrd", "sword", "in"])

    def test_non_latin_runs_stay_whole_and_split_from_latin(self):
        self.assertEqual(tokenize("手雷爆炸 grenade"), ["手雷爆炸", "grenade"])
        self.assertEqual(tokenize("手雷grenade"), ["手雷", "grenade"])

    def test_empty_values(self):
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize("__-"), [])

    def test_stem_joins_inflections(self):
        for left, right in (
            ("door", "doors"),
            ("rain", "raining"),
            ("cheer", "cheered"),
            ("glass", "glasses"),
            ("crackle", "crackling"),
            ("howl", "howling"),
        ):
            with self.subTest(left=left, right=right):
                self.assertEqual(stem(left), stem(right))

    def test_stem_keeps_short_words_apart(self):
        self.assertNotEqual(stem("bus"), stem("bu"))
        self.assertEqual(stem("ring"), "ring")

    def test_stop_words_do_not_count_unless_nothing_else_is_left(self):
        self.assertEqual(query_words("the sound of a door"), ["door"])
        self.assertEqual(query_words("sound"), ["sound"])
        self.assertFalse(has_content_words("音效"))
        self.assertTrue(has_content_words("手雷"))


class KeywordMatchingTests(unittest.TestCase):
    def test_a_word_inside_another_word_does_not_match(self):
        scores = scores_of("rain", "S:/lib/a/Heavy_Rain.wav", "S:/lib/b/train_pass.wav", "S:/lib/c/brain.wav")
        self.assertEqual(scores["S:/lib/a/Heavy_Rain.wav"], 1.0)
        self.assertEqual(scores["S:/lib/b/train_pass.wav"], 0.0)
        self.assertEqual(scores["S:/lib/c/brain.wav"], 0.0)

    def test_inflections_match_in_full(self):
        scores = scores_of("door", "S:/lib/a/Doors_01.wav", "S:/lib/b/Door.wav")
        self.assertEqual(scores["S:/lib/a/Doors_01.wav"], 1.0)
        self.assertEqual(scores["S:/lib/b/Door.wav"], 1.0)

    def test_prefix_matches_earn_less_than_whole_words(self):
        scores = scores_of("wind", "S:/lib/a/Wind_01.wav", "S:/lib/b/window_open.wav")
        self.assertEqual(scores["S:/lib/a/Wind_01.wav"], 1.0)
        self.assertGreater(scores["S:/lib/b/window_open.wav"], 0.0)
        self.assertLess(scores["S:/lib/b/window_open.wav"], 1.0)

    def test_abbreviations_in_names_match_longer_queries(self):
        scores = scores_of("explosion", "S:/lib/a/Explo_Big.wav")
        self.assertGreater(scores["S:/lib/a/Explo_Big.wav"], 0.0)

    def test_short_words_need_an_exact_match(self):
        scores = scores_of("car", "S:/lib/a/carpet.wav", "S:/lib/b/Car_Start.wav", "S:/lib/c/cars.wav")
        self.assertEqual(scores["S:/lib/a/carpet.wav"], 0.0)
        self.assertEqual(scores["S:/lib/b/Car_Start.wav"], 1.0)
        self.assertEqual(scores["S:/lib/c/cars.wav"], 1.0)

    def test_name_beats_folder(self):
        scores = scores_of("thunder", "S:/lib/a/Thunder_01.wav", "S:/lib/Thunder/take_01.wav")
        self.assertEqual(scores["S:/lib/a/Thunder_01.wav"], 1.0)
        self.assertAlmostEqual(scores["S:/lib/Thunder/take_01.wav"], 0.6)

    def test_tags_rank_between_name_and_folder(self):
        index = KeywordIndex([
            row("S:/lib/a/rain.wav"),
            row("S:/lib/b/neutral.wav", tags=json.dumps(["rain", "weather"])),
            row("S:/lib/rain/neutral.wav"),
            row("S:/lib/c/other.wav"),
        ])
        self.assertEqual(
            [round(value, 2) for value in index.score("rain").tolist()],
            [1.0, 0.8, 0.6, 0.0],
        )

    def test_every_tag_shape_is_searchable_and_bad_json_is_harmless(self):
        index = KeywordIndex([
            row("S:/lib/a/one.wav", tags='{"category": "Explosion"}'),
            row("S:/lib/a/two.wav", tags=["explosion"]),
            row("S:/lib/a/three.wav", tags={"category": "explosion"}),
            row("S:/lib/a/four.wav", tags="["),
            row("S:/lib/a/five.wav", tags=None),
        ])
        self.assertEqual(
            (index.score("explosion") > 0).tolist(), [True, True, True, False, False]
        )

    def test_library_root_is_not_searchable(self):
        index = index_of("S:/Library/Door/a.wav", "S:/Library/Rain/b.wav")
        self.assertEqual(index.score("library").tolist(), [0.0, 0.0])
        self.assertEqual(index.score("s").tolist(), [0.0, 0.0])
        self.assertAlmostEqual(index.score("door").tolist()[0], 0.6)

    def test_windows_and_posix_paths_read_the_same(self):
        index = index_of(r"S:\lib\Door\a.wav", "S:/lib/Rain/b.wav", r"S:\lib\Door\Deep\c.wav")
        self.assertEqual((index.score("door") > 0).tolist(), [True, False, True])
        self.assertEqual((index.score("rain") > 0).tolist(), [False, True, False])

    def test_extension_is_not_a_word(self):
        self.assertEqual(index_of("S:/lib/a/song.wav").score("wav").tolist(), [0.0])
        self.assertEqual(index_of("S:/lib/a/noextension").score("noextension").tolist(), [1.0])

    def test_rare_words_decide_partial_matches(self):
        paths = [f"S:/lib/x/explosion_{i}.wav" for i in range(30)] + ["S:/lib/x/grenade_pin.wav"]
        index = index_of(*paths)
        scores = index.score("grenade explosion")
        self.assertGreater(scores[-1], scores[0])
        self.assertLess(scores[-1], 1.0)

    def test_all_words_found_is_a_full_score(self):
        scores = scores_of("grenade explosion", "S:/lib/a/Explosion_Grenade.wav", "S:/lib/b/grenade.wav")
        self.assertEqual(scores["S:/lib/a/Explosion_Grenade.wav"], 1.0)
        self.assertLess(scores["S:/lib/b/grenade.wav"], 1.0)

    def test_cjk_matches_inside_a_longer_run(self):
        scores = scores_of("爆炸", "S:/lib/a/手雷爆炸声.wav", "S:/lib/b/门.wav")
        self.assertEqual(scores["S:/lib/a/手雷爆炸声.wav"], 1.0)
        self.assertEqual(scores["S:/lib/b/门.wav"], 0.0)

    def test_cjk_query_finds_files_holding_part_of_it(self):
        scores = scores_of("手雷爆炸", "S:/lib/a/爆炸.wav", "S:/lib/b/手雷爆炸.wav")
        self.assertEqual(scores["S:/lib/b/手雷爆炸.wav"], 1.0)
        self.assertGreater(scores["S:/lib/a/爆炸.wav"], 0.0)
        self.assertLess(scores["S:/lib/a/爆炸.wav"], 1.0)

    def test_empty_index_and_empty_query(self):
        self.assertEqual(KeywordIndex([]).score("rain").tolist(), [])
        self.assertEqual(index_of("S:/lib/a/rain.wav").score("").tolist(), [0.0])


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.index = KeywordIndex([
            row("S:/lib/a/one.wav", duration=1.0, sample_rate=44100, channels=1),
            row("S:/lib/a/two.WAV", duration=5.0, sample_rate=48000, channels=2),
            row("S:/lib/a/three.mp3", duration=9.0, sample_rate=48000, channels=2),
        ])

    def test_no_filter_means_no_mask(self):
        self.assertIsNone(self.index.allowed(None))
        self.assertIsNone(self.index.allowed({}))

    def test_duration_range(self):
        mask = self.index.allowed({"duration": {"$gte": 2, "$lte": 6}})
        self.assertEqual(mask.tolist(), [False, True, False])

    def test_exact_values_combine(self):
        mask = self.index.allowed({"sample_rate": 48000, "channels": 2})
        self.assertEqual(mask.tolist(), [False, True, True])

    def test_format_ignores_case(self):
        self.assertEqual(self.index.allowed({"format": "WAV"}).tolist(), [True, True, False])
        self.assertEqual(self.index.allowed({"format": "ogg"}).tolist(), [False, False, False])


class CandidateTests(unittest.TestCase):
    def test_all_matches_fit_under_the_limit(self):
        scores = np.array([0.0, 0.5, 0.0, 1.0], dtype=np.float32)
        self.assertEqual(sorted(keyword_candidates(scores, 10).tolist()), [1, 3])

    def test_better_matches_are_kept_first(self):
        scores = np.array([0.2, 1.0, 0.2, 0.6], dtype=np.float32)
        self.assertEqual(sorted(keyword_candidates(scores, 2).tolist()), [1, 3])

    def test_ties_over_the_limit_are_spread_across_the_library(self):
        scores = np.ones(1000, dtype=np.float32)
        kept = sorted(keyword_candidates(scores, 10).tolist())
        self.assertEqual(len(set(kept)), 10)
        self.assertEqual(kept[0], 0)
        self.assertEqual(kept[-1], 999)

    def test_limit_of_a_tie_below_better_matches(self):
        scores = np.array([1.0] + [0.5] * 9, dtype=np.float32)
        kept = keyword_candidates(scores, 4).tolist()
        self.assertEqual(len(kept), 4)
        self.assertIn(0, kept)


class ScoreTests(unittest.TestCase):
    def test_z_scores_measure_against_the_sample(self):
        sample = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        values = z_scores(np.array([2.0, 2.0 + sample.std()], dtype=np.float32), sample)
        self.assertAlmostEqual(float(values[0]), 0.0)
        self.assertAlmostEqual(float(values[1]), 1.0, places=5)

    def test_z_scores_stay_silent_without_a_usable_sample(self):
        values = np.array([0.5], dtype=np.float32)
        self.assertEqual(z_scores(values, np.array([0.1], dtype=np.float32)).tolist(), [0.0])
        self.assertEqual(z_scores(values, np.full(5, 0.3, dtype=np.float32)).tolist(), [0.0])

    def test_typical_files_earn_no_semantic_score(self):
        typical = np.array([-3.0, 0.0, 1.0], dtype=np.float32)
        self.assertEqual(semantic_scores(typical, typical).tolist(), [0.0, 0.0, 0.0])

    def test_semantic_score_keeps_rising_and_never_reaches_one(self):
        z = np.array([2.0, 5.0, 8.0, 12.0, 50.0], dtype=np.float32)
        values = semantic_scores(z, z).tolist()
        self.assertEqual(values, sorted(values))
        self.assertEqual(len(set(values[:4])), 4)
        self.assertLessEqual(max(values), 1.0)

    def test_audio_outweighs_text(self):
        high = np.array([5.0], dtype=np.float32)
        low = np.array([0.0], dtype=np.float32)
        self.assertGreater(semantic_scores(high, low)[0], semantic_scores(low, high)[0])

    def test_a_single_branch_counts_in_full(self):
        z = np.array([4.0], dtype=np.float32)
        self.assertEqual(semantic_scores(z, None).tolist(), semantic_scores(None, z).tolist())
        self.assertIsNone(semantic_scores(None, None))

    def test_a_named_file_always_beats_a_file_that_only_sounds_right(self):
        named = combined_scores(np.array([1.0]), np.array([0.0]))[0]
        sounds_right = combined_scores(np.array([0.0]), np.array([1.0]))[0]
        self.assertGreater(named, sounds_right)
        self.assertAlmostEqual(float(named), 0.6)
        self.assertAlmostEqual(float(sounds_right), 0.4)

    def test_semantics_order_files_that_match_equally(self):
        scores = combined_scores(np.array([1.0, 1.0]), np.array([0.2, 0.7]))
        self.assertGreater(scores[1], scores[0])

    def test_keyword_score_stands_alone_without_semantics(self):
        self.assertAlmostEqual(float(combined_scores(np.array([0.5]), None)[0]), 0.5)

    def test_effective_weights_add_up_for_every_availability(self):
        for audio in (True, False):
            for text in (True, False):
                with self.subTest(audio=audio, text=text):
                    weights = effective_weights(audio, text)
                    self.assertAlmostEqual(sum(weights.values()), 1.0)
                    self.assertEqual(weights["audio"] > 0, audio)
                    self.assertEqual(weights["text"] > 0, text)
        self.assertAlmostEqual(effective_weights(True, True)["audio"], 0.26)
        self.assertAlmostEqual(effective_weights(True, True)["text"], 0.14)


if __name__ == "__main__":
    unittest.main()
