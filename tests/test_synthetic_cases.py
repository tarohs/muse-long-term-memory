#!/usr/bin/env python3
"""Synthetic test cases for the long-term memory experiments.

These cases are the exchangeable part of the project: another
implementation (human- or agent-written) should be able to run the
same scenarios and compare behaviour, without any personal data.
Every memory below is invented.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import copy
import sqlite3
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import memory_prototype as mp
import muse_go_codec as codec
import sound_image_index as sii

TODAY = date(2026, 12, 12)


def fresh_db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(mp.SCHEMA)
    return db


class DecayLayers(unittest.TestCase):
    def test_temperament_does_not_decay_promise_does(self):
        db = fresh_db()
        old = TODAY - timedelta(days=365)
        mp.add(db, "temperament", "検証してから結論を出す", 0.9, old)
        mp.add(db, "promise", "来週、港の写真を一緒に選ぶ", 0.9, old)
        rows = {r["layer"]: r for r in db.execute("SELECT * FROM memories")}
        self.assertAlmostEqual(mp.strength(rows["temperament"], TODAY), 0.9)
        # A year-old unrecalled promise (45-day half-life) has sunk far
        # below a temperament principle of equal initial salience.
        self.assertLess(mp.strength(rows["promise"], TODAY), 0.01)

    def test_recall_strengthens_and_reanchors(self):
        db = fresh_db()
        mid = mp.add(db, "promise", "来週、港の写真を一緒に選ぶ", 0.8,
                     TODAY - timedelta(days=90))
        row = db.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        before = mp.strength(row, TODAY)
        mp.mark_recalled(db, mid, TODAY)
        row = db.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        self.assertGreater(mp.strength(row, TODAY), before)


class CueRecall(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        mp.add(self.db, "episode", "港で夕景の写真を撮った", 0.8,
               TODAY - timedelta(days=30))
        mp.add(self.db, "episode", "山小屋で星空を眺めた", 0.8,
               TODAY - timedelta(days=30))

    def texts(self, results):
        return [r["text"] for r, _score in results]

    def test_two_char_japanese_cue(self):
        # FTS5 trigram cannot index 2-char cues; the bigram index must.
        self.assertEqual(self.texts(mp.recall(self.db, "写真", TODAY)),
                         ["港で夕景の写真を撮った"])

    def test_one_char_cue(self):
        self.assertEqual(self.texts(mp.recall(self.db, "港", TODAY)),
                         ["港で夕景の写真を撮った"])

    def test_superseded_correction_stays_hidden(self):
        old_id = mp.add(self.db, "promise", "金曜に駅前で待ち合わせる", 0.9,
                        TODAY - timedelta(days=7))
        new_id = mp.add(self.db, "promise", "土曜に駅前で待ち合わせる", 0.9,
                        TODAY - timedelta(days=1))
        self.db.execute("UPDATE memories SET superseded_by=? WHERE id=?",
                        (new_id, old_id))
        found = self.texts(mp.recall(self.db, "待ち合わせ", TODAY))
        self.assertIn("土曜に駅前で待ち合わせる", found)
        self.assertNotIn("金曜に駅前で待ち合わせる", found)

    def test_date_window_cue(self):
        mp.add(self.db, "episode", "港で朝霧の写真を撮った", 0.8,
               TODAY - timedelta(days=365))
        found = self.texts(mp.recall(self.db, "写真", TODAY,
                                     around=TODAY - timedelta(days=365),
                                     window_days=45))
        self.assertEqual(found, ["港で朝霧の写真を撮った"])


class Codec(unittest.TestCase):
    TEXT = "来週、港の写真を一緒に選ぶ約束をした"

    def test_roundtrip_and_determinism(self):
        rec = codec.encode(self.TEXT, ("PHOTO", "HARBOR"))
        self.assertEqual(codec.decode(rec), self.TEXT)
        self.assertTrue(codec.verify(rec))
        self.assertEqual(codec.encode(self.TEXT, ("HARBOR", "PHOTO")), rec)

    def test_tampered_canonical_is_detected(self):
        rec = codec.encode(self.TEXT, ("PHOTO",))
        rec["canonical"] = rec["canonical"].replace("来週", "再来週")
        with self.assertRaises(ValueError):
            codec.decode(rec)

    def test_v1_migration_does_not_mutate_original(self):
        v1 = {"version": 1, "canonical": self.TEXT}
        snapshot = copy.deepcopy(v1)
        v2 = codec.convert(v1)
        self.assertEqual(v1, snapshot)
        self.assertEqual(v2["version"], codec.CURRENT_VERSION)
        self.assertTrue(codec.verify(v2))

    def test_unknown_version_is_rejected(self):
        with self.assertRaises(ValueError):
            codec.convert({"version": 99, "canonical": self.TEXT})


class SoundImageCues(unittest.TestCase):
    def test_homophone_surfaces_both_candidates(self):
        found = [text for _score, text in sii.recall(cue_kana="かんじ")]
        self.assertTrue(any("漢字" in t for t in found))
        self.assertTrue(any("幹事" in t for t in found))

    def test_visual_only_cue(self):
        found = sii.recall(cue_visual=("orange-sky", "sea"))
        self.assertIn("港", found[0][1])
        self.assertGreater(found[0][0], 0)

    def test_sound_ablation_scores_zero(self):
        found = sii.recall(cue_kana="かんじ", use_sound=False)
        self.assertTrue(all(score == 0 for score, _text in found))

    def test_weak_sound_plus_visual_disambiguates(self):
        found = sii.recall(cue_kana="はし", cue_visual=("river",))
        self.assertIn("橋", found[0][1])


if __name__ == "__main__":
    unittest.main()
