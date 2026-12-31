"""Family-corpus safety gates, metadata preservation and diversity selection."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools" / part) for part in ("dev", "artpipe")]
import family_corpus as family


class FamilyCorpusTests(unittest.TestCase):
    def test_top500_keeps_unknown_family_with_inclusive_raw_reaction_cutoff(self):
        snapshot = {
            "id": 456, "nsfwLevel": "None", "browsingLevel": 1,
            "url": "https://image.civitai.com/images/example.png",
            "createdAt": "2026-12-09T01:00:00Z",
            "stats": {"likeCount": 400, "laughCount": 100, "commentCount": 23},
            "meta": {"prompt": "Generic illustration of a tulip."},
        }
        cutoff = datetime(2026, 12, 13, tzinfo=timezone.utc)
        row = family.from_api(snapshot, "top500", cutoff, "top500:AllTime")
        self.assertEqual(row["family"], "Unknown")
        self.assertEqual(family.reaction_count(row["stats"]), 500)
        for change in ({"stats": {"likeCount": 499, "commentCount": 200}},
                       {"nsfwLevel": "Soft"}, {"meta": {"prompt": "Portrait of a child."}}):
            self.assertIsNone(family.from_api({**snapshot, **change}, "top500", cutoff, "top500:AllTime"))
        self.assertEqual([period for _, _, period, _ in family.stream_plan("top500")],
                         ["AllTime", "Year", "Month", "Week", "Day"])

    def test_exact_family_and_original_metadata_are_preserved(self):
        snapshot = {
            "id": 123, "baseModel": "SDXL Lightning", "nsfwLevel": "None", "browsingLevel": 1,
            "url": "https://image.civitai.com/images/example.png", "createdAt": "2026-12-09T01:00:00Z",
            "stats": dict.fromkeys(("likeCount", "heartCount", "laughCount", "cryCount", "commentCount"), 0),
            "meta": {"prompt": "Generic illustration of a tulip.", "seed": 12, "steps": 8, "cfgScale": 1.2,
                     "clipSkip": 2, "Denoising strength": .5, "Hires upscale": 2,
                     "resources": [{"type": "LoRA", "modelVersionId": 789, "weight": .7}]},
            "modelVersionIds": [789], "width": 768, "height": 1024,
            "tags": [{"id": 42, "name": "plant"}],
        }
        cutoff = datetime(2026, 12, 13, tzinfo=timezone.utc)
        record = family.from_api(snapshot, "unliked", cutoff, "SDXL Lightning:7")
        self.assertEqual(record["family"], "SDXL Lightning")
        self.assertIs(record["meta"], snapshot["meta"])
        self.assertEqual(family.tag_names(record), {"plant"})
        generation = family.normalized(record)["generation"]
        self.assertEqual(generation["all_resources"][0]["weight"], .7)
        self.assertEqual(generation["denoise"], .5)
        self.assertEqual(generation["hires_settings"]["Hires upscale"], 2)
        self.assertEqual(generation["steps"], 8)
        self.assertIsNone(family.from_api({**snapshot, "browsingLevel": 2}, "unliked", cutoff, "test"))
        self.assertIsNone(family.from_api({**snapshot, "nsfwLevel": None}, "unliked", cutoff, "test"))
        self.assertIsNone(family.from_api({**snapshot, "createdAt": "2026-12-18T01:00:00Z"}, "unliked", cutoff, "test"))
        self.assertIsNotNone(family.from_api({**snapshot, "meta": {"prompt": "Adult figure drawing, nude study."}},
                                            "unliked", cutoff, "test"))
        self.assertIsNone(family.from_api({**snapshot, "meta": {"prompt": "Portrait of a child."}},
                                         "unliked", cutoff, "test"))

    def test_diversity_visits_rare_buckets_before_repeating_common_buckets(self):
        common = {"created": "2026", "style": "anime", "subject": "animal", "media": "image"}
        rows = [{**common, "id": i, "tags": [{"name": "common"}]} for i in range(6)]
        rows.append({**common, "id": 9, "tags": [{"name": "rare"}], "created": "2023"})
        selected = list(family.diversify(rows, 2))
        self.assertEqual({row["id"] for row in selected}, {0, 9})

    def test_registry_uses_exact_image_variants(self):
        source = """
  {
    // The real registry may put a comment before the identifier.
    id: BM.Flux,
    name: 'Example Image',
    type: 'image',
  },
  {
    id: BM.Video,
    name: 'Example Video',
    type: 'video',
  },
"""
        names = family.image_families(source)
        self.assertIn("Example Image", names)
        self.assertNotIn("Example Video", names)
        self.assertIn("SDXL Turbo", names)
        self.assertIn("SDXL Lightning", names)

    def test_tier_plans_include_chronological_or_reaction_streams_and_tag_probes(self):
        unliked = family.stream_plan("unliked")
        liked = family.stream_plan("liked")
        self.assertEqual({order for _, order, _, tag in unliked if tag is None}, {"Oldest", "Newest"})
        self.assertEqual([period for _, _, period, tag in liked if tag is None], ["AllTime", "Year", "Month"])
        self.assertEqual(sum(tag is not None for _, _, _, tag in liked), len(family.study.IMAGE_TAGS))

    def test_verified_unliked_image_is_not_reused_as_liked(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE candidates(tier TEXT, id INTEGER, file TEXT)")
            db.execute("INSERT INTO candidates VALUES('unliked', 1, 'images/1.png')")
            family.insert(db, {"tier": "liked", "id": 1})
            self.assertEqual(db.execute("SELECT count(*) FROM candidates").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
