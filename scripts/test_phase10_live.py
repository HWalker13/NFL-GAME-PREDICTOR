"""Phase 10 tests: guards, bet rule, grading conventions, check-4 exception.

Every guard is tested by calling its function directly on temporary files.
Nothing here runs a script's ``main()``, passes ``--live``, or touches
data/live/, data/live_scratch/, models/ or data/raw/ (the one data-reading
test, the masked-week equivalence, only READS the raw cache).

Usage::

    python -m scripts.test_phase10_live
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.live import common as C, grade_week as G, predict_week as P, scorecard as S
from src import leakage_checks as LC


def _tmpdir(tc: unittest.TestCase) -> Path:
    d = tempfile.TemporaryDirectory()
    tc.addCleanup(d.cleanup)
    return Path(d.name)


# --------------------------------------------------------------------------- #
# A1 -- documented check-4 exception
# --------------------------------------------------------------------------- #
def _res4(feature="away_def_epa_early_ewm", full=168, ablated=170, n=269, collapsed=False,
          model="LogisticRegression"):
    return {"model": model, "dropped_feature": feature, "full_accuracy": full / n,
            "ablated_accuracy": ablated / n, "increased_after_removal": ablated > full,
            "collapsed_to_baseline": collapsed, "suspicious": collapsed or ablated > full}


class TestCheck4Exception(unittest.TestCase):
    def test_exact_match_passes(self):
        ok, msg = LC.check4_known_exception(_res4(), 269)
        self.assertTrue(ok, msg)
        self.assertIn("known exception", msg)

    def test_changed_ablated_value_fails(self):
        ok, msg = LC.check4_known_exception(_res4(ablated=171), 269)
        self.assertFalse(ok)
        self.assertIn("LOUD", msg)

    def test_changed_full_value_fails(self):
        self.assertFalse(LC.check4_known_exception(_res4(full=167), 269)[0])

    def test_values_drifting_to_a_plain_pass_still_fail(self):
        # no longer an increase -> would pass SPEC 5.5 #4 alone, but the numbers moved
        self.assertFalse(LC.check4_known_exception(_res4(ablated=160), 269)[0])

    def test_changed_validation_size_fails(self):
        self.assertFalse(LC.check4_known_exception(_res4(n=270), 270)[0])

    def test_collapse_fails(self):
        self.assertFalse(LC.check4_known_exception(_res4(collapsed=True), 269)[0])

    def test_other_feature_tripping_fails(self):
        ok, msg = LC.check4_known_exception(_res4(feature="elo_diff"), 269)
        self.assertFalse(ok)
        self.assertIn("NO documented exception", msg)

    def test_other_feature_clean_passes(self):
        self.assertTrue(LC.check4_known_exception(_res4(feature="elo_diff", ablated=160), 269)[0])


# --------------------------------------------------------------------------- #
# Write-once / overwrite refusal
# --------------------------------------------------------------------------- #
class TestWriteOnce(unittest.TestCase):
    def test_second_write_refused_and_file_unchanged(self):
        p = _tmpdir(self) / "2026" / "predictions" / "week_04_predictions.csv"
        C.write_once_readonly(lambda t: t.write_text("first\n"), p)
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o444)
        with self.assertRaises(C.GuardError):
            C.write_once_readonly(lambda t: t.write_text("second\n"), p)
        self.assertEqual(p.read_text(), "first\n")
        self.assertEqual([x.name for x in p.parent.iterdir()], [p.name], "temp file left behind")

    def test_existing_file_refused_before_writer_runs(self):
        p = _tmpdir(self) / "x.csv"
        p.write_text("keep")
        called = []
        with self.assertRaises(C.GuardError):
            C.write_once_readonly(lambda t: called.append(1), p)
        self.assertEqual(called, [])

    # publish_once: predict_week's CSV + features + run.json, all or nothing.
    def _three(self):
        d = _tmpdir(self) / "2026" / "predictions"
        return [d / "week_04_predictions.csv", d / "week_04_features.parquet", d / "week_04_run.json"]

    def test_publish_all_three(self):
        paths = self._three()
        shas = C.publish_once([(lambda t, i=i: t.write_text(f"file {i}\n"), p) for i, p in enumerate(paths)])
        self.assertEqual(sorted(x.name for x in paths[0].parent.iterdir()), sorted(p.name for p in paths))
        for p, sha in zip(paths, shas):
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o444)
            self.assertEqual(sha, C.sha256_file(p))

    def test_writer_failure_between_files_leaves_nothing(self):
        paths = self._three()

        def boom(t):
            t.write_text("partial")
            raise OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            C.publish_once([(lambda t: t.write_text("csv"), paths[0]), (boom, paths[1]),
                            (lambda t: t.write_text("{}"), paths[2])])
        self.assertEqual(list(paths[0].parent.iterdir()), [], "partial output or temp file left behind")
        # ...so a re-run is not blocked.
        C.publish_once([(lambda t: t.write_text("ok"), p) for p in paths])

    def test_publish_failure_after_first_file_rolls_back(self):
        paths = self._three()
        real_link, calls = os.link, []

        def flaky_link(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("link failed")
            real_link(src, dst)
        with unittest.mock.patch.object(C.os, "link", flaky_link):
            with self.assertRaisesRegex(OSError, "link failed"):
                C.publish_once([(lambda t: t.write_text("x"), p) for p in paths])
        self.assertEqual(list(paths[0].parent.iterdir()), [], "published file not rolled back")

    def test_race_keeps_the_other_file_and_rolls_back_ours(self):
        paths = self._three()
        real_link, calls = os.link, []

        def racing_link(src, dst):   # another run creates the run.json just before we link it
            calls.append(dst)
            if len(calls) == 3:
                Path(dst).write_text("theirs")
            real_link(src, dst)
        with unittest.mock.patch.object(C.os, "link", racing_link):
            with self.assertRaisesRegex(C.GuardError, "already exists"):
                C.publish_once([(lambda t: t.write_text("ours"), p) for p in paths])
        self.assertEqual([x.name for x in paths[0].parent.iterdir()], [paths[2].name])
        self.assertEqual(paths[2].read_text(), "theirs")

    def test_any_existing_target_refused_before_any_write(self):
        paths = self._three()
        paths[2].parent.mkdir(parents=True)
        paths[2].write_text("keep")
        called = []
        with self.assertRaisesRegex(C.GuardError, "already exists"):
            C.publish_once([(lambda t: called.append(t), p) for p in paths])
        self.assertEqual(called, [])
        self.assertEqual([x.name for x in paths[0].parent.iterdir()], [paths[2].name])

    def test_graded_file_is_regenerable(self):
        p = _tmpdir(self) / "week_04_graded.csv"
        G.write_graded(pd.DataFrame({"a": [1]}), p)
        G.write_graded(pd.DataFrame({"a": [2]}), p)
        self.assertEqual(pd.read_csv(p)["a"].tolist(), [2])


# --------------------------------------------------------------------------- #
# --live is never the default
# --------------------------------------------------------------------------- #
class TestLiveNeverDefault(unittest.TestCase):
    def test_predict(self):
        a = P.parse_args(["--season", "2026", "--week", "4"])
        self.assertFalse(a.live)
        self.assertEqual(C.root_dir(a.live), C.SCRATCH_ROOT)
        self.assertTrue(P.parse_args(["--season", "2026", "--week", "4", "--live"]).live)

    def test_grade(self):
        self.assertFalse(G.parse_args(["--season", "2026", "--week", "4"]).live)

    def test_scorecard(self):
        a = S.parse_args(["--season", "2026"])
        self.assertFalse(a.live)
        self.assertTrue(str(S.output_path(a.live, 2026)).startswith(str(C.SCRATCH_ROOT)))
        self.assertEqual(S.output_path(True, 2026), C.PROJECT_ROOT / "docs" / "live" / "SCORECARD_2026.md")

    def test_scratch_is_gitignored_and_distinct(self):
        self.assertNotEqual(C.SCRATCH_ROOT, C.OFFICIAL_ROOT)
        self.assertIn("data/live_scratch/", (C.PROJECT_ROOT / ".gitignore").read_text().splitlines())


# --------------------------------------------------------------------------- #
# Kicked-off exclusion
# --------------------------------------------------------------------------- #
class TestKickedOff(unittest.TestCase):
    def test_split(self):
        now = pd.Timestamp("2026-10-04 17:00:00")
        rows = pd.DataFrame({
            "game_id": ["thu", "at_now", "sun_late", "mon", "scored_future"],
            "kickoff": pd.to_datetime(["2026-10-02 00:15", "2026-10-04 17:00", "2026-10-04 20:25",
                                       "2026-10-06 00:15", "2026-10-06 00:20"]),
            "is_played": [True, False, False, False, True],
        })
        keep, gone = P.split_kicked_off(rows, now)
        self.assertEqual(keep["game_id"].tolist(), ["sun_late", "mon"])
        self.assertEqual(sorted(gone["game_id"]), ["at_now", "scored_future", "thu"])


# --------------------------------------------------------------------------- #
# Freshness + pbp completeness + frozen files
# --------------------------------------------------------------------------- #
class TestFreshness(unittest.TestCase):
    def setUp(self):
        self.raw = _tmpdir(self)
        self.snaps = self.raw / "snapshots"
        self.snaps.mkdir()
        self.meta = self.raw / "pull_metadata.json"
        pd.DataFrame({"game_id": ["g1"], "x": [1]}).to_parquet(self.raw / "schedules_2026.parquet", index=False)
        pd.DataFrame({"game_id": ["g1"]}).to_parquet(self.raw / "pbp_2026.parquet", index=False)

    def _meta(self, pbp_at, sched_at):
        self.meta.write_text(json.dumps({
            "pbp_2026.parquet": {"pulled_at_utc": pbp_at},
            "schedules_2026.parquet": {"pulled_at_utc": sched_at}}))

    def _snap(self, ts, same=True):
        p = self.snaps / f"schedules_2026_{ts}.parquet"
        if same:
            p.write_bytes((self.raw / "schedules_2026.parquet").read_bytes())
        else:
            pd.DataFrame({"game_id": ["g1"], "x": [2]}).to_parquet(p, index=False)
        return p

    def check(self):
        return C.check_freshness(2026, self.raw, self.snaps, self.meta)

    def test_fresh_identical_snapshot_passes(self):
        self._meta("2026-09-30T15:00:00Z", "2026-09-30T15:00:01Z")
        self._snap("20260929T120000Z", same=False)
        s = self._snap("20260930T150001Z")
        self.assertEqual(self.check(), s)

    def test_snapshot_older_than_raw_pull_refused(self):
        self._meta("2026-09-30T15:00:00Z", "2026-09-30T15:00:01Z")
        self._snap("20260930T150000Z")          # one second older than the schedule pull
        with self.assertRaisesRegex(C.GuardError, "older than the latest raw pull"):
            self.check()

    def test_snapshot_not_identical_refused(self):
        self._meta("2026-09-30T15:00:00Z", "2026-09-30T15:00:01Z")
        self._snap("20260930T150001Z", same=False)
        with self.assertRaisesRegex(C.GuardError, "not byte-identical"):
            self.check()

    def test_no_snapshot_refused(self):
        self._meta("2026-09-30T15:00:00Z", "2026-09-30T15:00:01Z")
        with self.assertRaisesRegex(C.GuardError, "no schedule snapshot"):
            self.check()

    def test_missing_metadata_refused(self):
        self._snap("20260930T150001Z")
        with self.assertRaisesRegex(C.GuardError, "no pull metadata"):
            self.check()


class TestSnapshotAge(unittest.TestCase):
    def test_six_hour_limit(self):
        snap = Path("schedules_2026_20260930T120000Z.parquet")
        self.assertAlmostEqual(C.check_snapshot_age(snap, pd.Timestamp("2026-09-30 18:00:00")), 6.0)
        with self.assertRaisesRegex(C.GuardError, "h old"):
            C.check_snapshot_age(snap, pd.Timestamp("2026-09-30 18:00:01"))
        with self.assertRaisesRegex(C.GuardError, "h old"):   # Monday refresh, Wednesday predict
            C.check_snapshot_age(snap, pd.Timestamp("2026-10-02 12:00:00"))

    def test_future_snapshot_refused_beyond_clock_skew(self):
        snap = Path("schedules_2026_20260930T120000Z.parquet")
        self.assertEqual(C.MAX_SNAPSHOT_CLOCK_SKEW_MINUTES, 5.0)
        self.assertAlmostEqual(C.check_snapshot_age(snap, pd.Timestamp("2026-09-30 11:55:00")), -5 / 60)
        self.assertAlmostEqual(C.check_snapshot_age(snap, pd.Timestamp("2026-09-30 11:59:00")), -1 / 60)
        for now in ("2026-09-30 11:54:59", "2026-09-30 09:00:00", "2026-09-23 12:00:00"):
            with self.assertRaisesRegex(C.GuardError, "in the future"):
                C.check_snapshot_age(snap, pd.Timestamp(now))


class TestPbpComplete(unittest.TestCase):
    now = pd.Timestamp("2026-09-30 18:00")

    def sched(self, rows):
        return pd.DataFrame(rows, columns=["game_id", "season", "game_type", "week",
                                           "home_score", "away_score", "kickoff"])

    def test_complete_passes(self):
        s = self.sched([["a", 2026, "REG", 3, 20, 17, pd.Timestamp("2026-09-27 17:00")],
                        ["t", 2026, "REG", 3, 20, 20, pd.Timestamp("2026-09-27 17:00")],
                        ["n", 2026, "REG", 4, np.nan, np.nan, pd.Timestamp("2026-10-04 17:00")]])
        self.assertEqual(C.check_pbp_complete(s, {"a", "t"}, 2026, 4, self.now), [])

    def test_missing_pbp_refused(self):
        s = self.sched([["a", 2026, "REG", 3, 20, 17, pd.Timestamp("2026-09-27 17:00")],
                        ["t", 2026, "REG", 3, 20, 20, pd.Timestamp("2026-09-27 17:00")]])
        with self.assertRaisesRegex(C.GuardError, "pbp missing"):
            C.check_pbp_complete(s, {"a"}, 2026, 4, self.now)   # the tie has no pbp

    def test_past_kickoff_without_score_refused(self):
        s = self.sched([["mnf", 2026, "REG", 3, np.nan, np.nan, pd.Timestamp("2026-09-29 00:15")]])
        with self.assertRaisesRegex(C.GuardError, "no final score"):
            C.check_pbp_complete(s, set(), 2026, 4, self.now)

    def test_postponed_future_game_logged_not_fatal(self):
        s = self.sched([["pp", 2026, "REG", 3, np.nan, np.nan, pd.Timestamp("2026-12-01 18:00")]])
        self.assertEqual(C.check_pbp_complete(s, set(), 2026, 4, self.now), ["pp"])


class TestPreregGate(unittest.TestCase):
    def test_exact_line_only(self):
        d = _tmpdir(self)
        cases = [
            (None, False),
            ("**Status:** DRAFT -- `--live` refuses until this line reads `**Status:** APPROVED`.\n", False),
            ("# x\n**Status:** APPROVED\n", True),
            ("  **Status:** APPROVED  \n", True),
            ("**Status:** APPROVED (conditional)\n", False),
        ]
        for i, (text, want) in enumerate(cases):
            p = d / f"p{i}.md"
            if text is not None:
                p.write_text(text)
            self.assertEqual(C.prereg_approved(p), want, text)


class TestCalibratedChallenger(unittest.TestCase):
    def test_challenger_is_champion_plus_calibrator(self):
        import joblib
        from src import live_models as LM
        champ = joblib.load(C.PROJECT_ROOT / C.FROZEN_MODELS["champion"][0])
        chall = joblib.load(C.PROJECT_ROOT / C.FROZEN_MODELS["challenger"][0])
        self.assertEqual(chall["base_model"]["sha256"], C.FROZEN_MODELS["champion"][1])
        self.assertEqual(chall["calibration"]["oof_seasons"], [2021, 2022, 2023, 2024, 2025])
        self.assertEqual(chall["elo_home_adv"], champ["elo_home_adv"])
        X = pd.DataFrame(np.zeros((3, len(champ["feature_cols"]))), columns=champ["feature_cols"])
        np.testing.assert_array_equal(chall["pipeline"].predict_proba(X), champ["pipeline"].predict_proba(X))
        raw = champ["pipeline"].predict_proba(X)[:, 1]
        c = chall["calibrator"]
        z = c["slope"] * np.log(raw / (1 - raw)) + c["intercept"]
        np.testing.assert_allclose(LM.calibrated_proba(chall, X), 1 / (1 + np.exp(-z)))
        np.testing.assert_array_equal(LM.calibrated_proba(champ, X), raw)


class TestFrozenFiles(unittest.TestCase):
    def test_model_sha_mismatch_refused(self):
        root = _tmpdir(self)
        (root / "m.joblib").write_bytes(b"model")
        good = C.sha256_file(root / "m.joblib")
        self.assertEqual(C.check_frozen_models(root, {"champion": ("m.joblib", good)})["champion"][1], good)
        (root / "m.joblib").write_bytes(b"model, retrained")
        with self.assertRaisesRegex(C.GuardError, "frozen model changed"):
            C.check_frozen_models(root, {"champion": ("m.joblib", good)})

    def test_features_py_change_refused(self):
        p = _tmpdir(self) / "features.py"
        p.write_text("x = 1\n")
        C.check_features_py(C.sha256_file(p), p)
        with self.assertRaisesRegex(C.GuardError, "feature code changed"):
            C.check_features_py("0" * 64, p)

    def test_pinned_models_match_disk(self):
        C.check_frozen_models()   # read-only: hashes the two saved files


# --------------------------------------------------------------------------- #
# Bet rule
# --------------------------------------------------------------------------- #
class TestBetRule(unittest.TestCase):
    def test_exactly_threshold_bets(self):
        self.assertTrue(C.edge_qualifies(0.57 - 0.53))        # 0.03999999999999992 in floats
        b = C.paper_bet(0.54, -100, -100)                       # implied 0.5, edge 0.04
        self.assertEqual((b["paper_bet"], b["bet_price"], b["stake"]), ("home", -100.0, 1.0))

    def test_just_below_threshold_no_bet(self):
        self.assertFalse(C.edge_qualifies(0.0399))
        b = C.paper_bet(0.5399, -100, -100)
        self.assertEqual((b["paper_bet"], b["no_bet_reason"], b["stake"]), ("none", "edge_below_threshold", 0.0))

    def test_away_side(self):
        b = C.paper_bet(0.45, -100, -100)
        self.assertEqual((b["paper_bet"], b["bet_price"]), ("away", -100.0))
        self.assertAlmostEqual(b["edge_away"], 0.05)
        self.assertAlmostEqual(b["edge_home"], -0.05)

    def test_vig_is_removed_for_the_edge_but_kept_in_the_price(self):
        b = C.paper_bet(0.70, -150, 130)
        imp = (150 / 250) / (150 / 250 + 100 / 230)
        self.assertAlmostEqual(b["implied_p_home"], imp)
        self.assertEqual(b["paper_bet"], "home")
        self.assertEqual(b["bet_price"], -150.0)

    def test_missing_lines_no_bet(self):
        for h, a in ((np.nan, 120), (-140, np.nan), (np.nan, np.nan)):
            b = C.paper_bet(0.9, h, a)
            self.assertEqual((b["paper_bet"], b["no_bet_reason"], b["stake"]), ("none", "missing_line", 0.0))
            self.assertTrue(np.isnan(b["implied_p_home"]))

    def test_invalid_moneylines_rejected(self):
        for bad in (0, 50, -99, 99.9, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "invalid moneyline"):
                C.paper_bet(0.6, bad, -110)
            with self.assertRaisesRegex(ValueError, "invalid moneyline"):
                C.paper_bet(0.6, -110, bad)
            with self.assertRaisesRegex(ValueError, "invalid moneyline"):
                C.profit_per_unit(bad)
        with self.assertRaisesRegex(ValueError, "invalid moneyline"):   # even with the other line missing
            C.paper_bet(0.6, np.nan, 0)
        with self.assertRaisesRegex(ValueError, "invalid moneyline"):   # a placed bet needs a price
            C.profit_per_unit(np.nan)
        with self.assertRaisesRegex(ValueError, "invalid moneyline"):   # vectorised: one bad value is enough
            C.profit_per_unit([150, -110, 0])

    def test_valid_moneylines_accepted(self):
        self.assertEqual(C.paper_bet(0.7, -110, 150)["paper_bet"], "home")   # implied 0.567
        for ml in (-110, 150, 100, -100):
            C.paper_bet(0.5, ml, ml)
        np.testing.assert_allclose(C.profit_per_unit([-110, 150, 100]), [100 / 110, 1.5, 1.0])
        # NaN is still a missing line -> no bet (pre-registered rule), not an error.
        self.assertEqual(C.paper_bet(0.6, np.nan, 150)["no_bet_reason"], "missing_line")

    def test_settlement(self):
        self.assertEqual(C.bet_units("home", 150, 24, 17), ("win", 1.5))
        self.assertEqual(C.bet_units("away", -200, 17, 24), ("win", 0.5))
        self.assertEqual(C.bet_units("home", -200, 17, 24), ("loss", -1.0))
        self.assertEqual(C.bet_units("away", 110, 20, 20), ("void", 0.0))     # tie: stake returned
        self.assertEqual(C.bet_units("none", np.nan, 20, 10), ("none", 0.0))
        o, u = C.bet_units("home", 110, np.nan, np.nan)
        self.assertEqual(o, "pending")
        self.assertTrue(np.isnan(u))


# --------------------------------------------------------------------------- #
# CLV sign convention + grading
# --------------------------------------------------------------------------- #
class TestCLV(unittest.TestCase):
    def test_bet_clv_sign(self):
        self.assertAlmostEqual(C.bet_clv("home", 0.50, 0.55), 0.05)    # moved toward home bet
        self.assertAlmostEqual(C.bet_clv("away", 0.50, 0.55), -0.05)   # moved away from away bet
        self.assertAlmostEqual(C.bet_clv("away", 0.50, 0.45), 0.05)
        self.assertTrue(np.isnan(C.bet_clv("none", 0.5, 0.6)))

    def test_line_move_toward_model(self):
        self.assertAlmostEqual(C.line_move_toward_model(0.60, 0.50, 0.55), 0.05)
        self.assertAlmostEqual(C.line_move_toward_model(0.40, 0.50, 0.55), -0.05)
        self.assertAlmostEqual(C.line_move_toward_model(0.40, 0.50, 0.45), 0.05)
        self.assertEqual(C.line_move_toward_model(0.50, 0.50, 0.55), 0.0)


def _snap(d: Path, ts: str, rows: list[dict], kickoff: str = "2026-10-04T17:00:00Z") -> Path:
    """Synthetic schedule snapshot; a row may carry its own UTC ``kickoff`` (else the default)."""
    p = d / f"schedules_2026_{ts}.parquet"
    out = []
    for r in rows:
        et = pd.Timestamp(r.get("kickoff", kickoff)).tz_convert("America/New_York")
        out.append({"home_score": np.nan, "away_score": np.nan, "season": 2026, "week": 4, "game_type": "REG",
                    "gameday": et.strftime("%Y-%m-%d"), "gametime": et.strftime("%H:%M"),
                    "home_team": "HHH", "away_team": "AAA", "home_rest": 7, "away_rest": 7, "div_game": 0,
                    "roof": "outdoors", "location": "Home", "stadium_id": "X", **r})
    cols = ["game_id", "home_moneyline", "away_moneyline", "home_score", "away_score", "season", "week",
            "game_type", "gameday", "gametime", "home_team", "away_team", "home_rest", "away_rest",
            "div_game", "roof", "location", "stadium_id"]
    pd.DataFrame(out, columns=cols).to_parquet(p, index=False)
    return p


class TestGrade(unittest.TestCase):
    def test_grading_conventions(self):
        d = _tmpdir(self)
        pred_snap = _snap(d, "20260930T150000Z", [])
        mid = _snap(d, "20261003T160000Z", [
            {"game_id": "sun", "home_moneyline": -150, "away_moneyline": 130},
            {"game_id": "thu", "home_moneyline": -300, "away_moneyline": 250}])
        after = _snap(d, "20261006T120000Z", [   # after every kickoff: scores only, never a "late line"
            {"game_id": "sun", "home_moneyline": -1000, "away_moneyline": 700, "home_score": 20, "away_score": 20},
            {"game_id": "thu", "home_moneyline": -1000, "away_moneyline": 700, "home_score": 27, "away_score": 10,
             "kickoff": "2026-10-02T00:15:00Z"},
            {"game_id": "mon", "home_moneyline": -1000, "away_moneyline": 700,
             "home_score": np.nan, "away_score": np.nan, "kickoff": "2026-10-06T00:15:00Z"}])
        base = dict(predicted_at_utc="2026-09-30T15:01:00Z", season=2026, week=4, model="champion", snapshot_file=pred_snap.name,
                    spread_line=3.0, bet_status="official", stake=1.0)
        pred = pd.DataFrame([
            dict(base, game_id="thu", kickoff_utc="2026-10-02T00:15:00Z", p_home=0.60, pick="home",
                 home_moneyline=-120, away_moneyline=100, implied_p_home=0.52, paper_bet="home", bet_price=-120.0),
            dict(base, game_id="sun", kickoff_utc="2026-10-04T17:00:00Z", p_home=0.40, pick="away",
                 home_moneyline=-120, away_moneyline=100, implied_p_home=0.52, paper_bet="away", bet_price=100.0),
            dict(base, game_id="mon", kickoff_utc="2026-10-06T00:15:00Z", p_home=0.55, pick="home",
                 home_moneyline=np.nan, away_moneyline=np.nan, implied_p_home=np.nan, paper_bet="none",
                 bet_price=np.nan, stake=0.0),
        ])
        g = G.grade(pred, [pred_snap, mid, after], after, pd.Timestamp("2026-10-06 12:00")).set_index("game_id")

        # Thursday: no snapshot between prediction and kickoff -> CLV excluded; win settled at -120
        self.assertEqual(g.at["thu", "clv_status"], G.CLV_NO_LATER)
        self.assertEqual((g.at["thu", "bet_outcome"], g.at["thu", "correct"]), ("win", 1.0))
        self.assertAlmostEqual(g.at["thu", "units"], 100 / 120)

        # Sunday: last pre-kickoff snapshot is `mid`, never `after`; tie -> void, 0 units, no accuracy
        self.assertEqual(g.at["sun", "last_prekickoff_snapshot_file"], mid.name)
        p_late = (150 / 250) / (150 / 250 + 100 / 230)
        self.assertAlmostEqual(g.at["sun", "p_late_home"], p_late)
        self.assertAlmostEqual(g.at["sun", "bet_clv"], (1 - p_late) - (1 - 0.52))       # away bet, line moved home
        self.assertLess(g.at["sun", "bet_clv"], 0)
        self.assertAlmostEqual(g.at["sun", "line_move_toward_model"], -(p_late - 0.52))
        self.assertEqual((g.at["sun", "result"], g.at["sun", "bet_outcome"], g.at["sun", "units"]),
                         ("tie", "void", 0.0))
        self.assertTrue(np.isnan(g.at["sun", "correct"]) and np.isnan(g.at["sun", "log_loss"]))

        # Monday: no score yet -> pending; no line at prediction -> CLV excluded, no bet
        self.assertEqual((g.at["mon", "result"], g.at["mon", "bet_outcome"]), ("pending", "none"))
        self.assertEqual(g.at["mon", "clv_status"], G.CLV_NO_LINE_PRED)

    def test_clv_min_gap_amendment_3(self):
        # A later snapshot counts only if >= 6 h after the prediction snapshot
        # (and before kickoff); otherwise excluded, never scored as 0.
        line = [{"game_id": "a", "home_moneyline": -150, "away_moneyline": 130}]
        base = dict(predicted_at_utc="2026-09-30T15:01:00Z",
                    season=2026, week=4, model="champion", game_id="a", kickoff_utc="2026-10-04T17:00:00Z",
                    p_home=0.6, pick="home", spread_line=3.0, home_moneyline=-120, away_moneyline=100,
                    implied_p_home=0.52, paper_bet="home", bet_price=-120.0, stake=1.0)
        for late_ts, want in [("20260930T150200Z", G.CLV_TOO_SOON),       # 2 minutes later (week 4's case)
                              ("20260930T205959Z", G.CLV_TOO_SOON),       # 5h59m59s
                              ("20260930T210000Z", G.CLV_MEASURED)]:      # exactly 6 h counts
            d = _tmpdir(self)
            pred_snap = _snap(d, "20260930T150000Z", line)
            late = _snap(d, late_ts, line)
            pred = pd.DataFrame([dict(base, snapshot_file=pred_snap.name)])
            g = G.grade(pred, [pred_snap, late], late, pd.Timestamp("2026-10-05")).iloc[0]
            self.assertEqual(g["clv_status"], want, late_ts)
            if want == G.CLV_TOO_SOON:
                self.assertTrue(np.isnan(g["bet_clv"]) and np.isnan(g["line_move_toward_model"]))
                self.assertTrue(np.isnan(g["p_late_home"]))
            else:
                self.assertAlmostEqual(g["bet_clv"], (150 / 250) / (150 / 250 + 100 / 230) - 0.52)

    # ---- kickoff moved after prediction (clarification 2026-11-24) ----------
    EARLY, LATE = "2026-10-04T17:00:00Z", "2026-10-04T20:25:00Z"

    def _moved(self, logged, actual, predicted_at="2026-09-30T15:01:00Z"):
        """Grade one game; snapshots on Sunday morning and BETWEEN the two kickoffs."""
        d = _tmpdir(self)
        line = lambda h, a, **k: [dict(game_id="a", home_moneyline=h, away_moneyline=a, **k)]
        pred_snap = _snap(d, "20260930T150000Z", line(-120, 100), logged)
        morning = _snap(d, "20261004T140000Z", line(-150, 130), logged)
        between = _snap(d, "20261004T190000Z", line(-900, 600), actual)
        final = _snap(d, "20261006T120000Z", line(-1000, 700, home_score=20, away_score=10), actual)
        pred = pd.DataFrame([dict(predicted_at_utc=predicted_at, season=2026, week=4, model="champion", game_id="a",
                                  kickoff_utc=logged, snapshot_file=pred_snap.name, p_home=0.6, pick="home",
                                  spread_line=3.0, home_moneyline=-120, away_moneyline=100, implied_p_home=0.52,
                                  paper_bet="home", bet_price=-120.0, stake=1.0)])
        g = G.grade(pred, [pred_snap, morning, between, final], final, pd.Timestamp("2026-10-06 13:00")).iloc[0]
        return g, morning, between

    def test_moved_earlier_ignores_snapshot_between_kickoffs(self):
        g, morning, between = self._moved(self.LATE, self.EARLY)
        # the trap is real: the logged kickoff alone would have picked `between` (mid-game)
        self.assertLess(C.parse_utc(self.EARLY), C.snapshot_time(between))
        self.assertEqual(G.last_prekickoff_snapshot([morning, between], C.parse_utc(self.LATE)), between)
        self.assertEqual(g["last_prekickoff_snapshot_file"], morning.name)
        self.assertEqual(g["clv_status"], G.CLV_MEASURED)
        self.assertAlmostEqual(g["bet_clv"], (150 / 250) / (150 / 250 + 100 / 230) - 0.52)
        self.assertEqual((g["actual_kickoff_utc"], bool(g["kickoff_moved"])), (self.EARLY, True))
        self.assertEqual(g["kickoff_utc"], self.LATE)      # the logged value is kept

    def test_moved_later_uses_logged_kickoff(self):
        g, morning, _ = self._moved(self.EARLY, self.LATE)
        self.assertEqual(g["last_prekickoff_snapshot_file"], morning.name)
        self.assertEqual((g["actual_kickoff_utc"], bool(g["kickoff_moved"])), (self.LATE, True))

    def test_unmoved_kickoff(self):
        g, _, between = self._moved(self.LATE, self.LATE)
        self.assertEqual(g["last_prekickoff_snapshot_file"], between.name)
        self.assertEqual((g["actual_kickoff_utc"], bool(g["kickoff_moved"])), (self.LATE, False))

    def test_refuses_prediction_not_before_actual_kickoff(self):
        for at in (self.EARLY, "2026-10-04T18:00:00Z"):    # exactly at, and after (but before the logged one)
            with self.assertRaisesRegex(C.GuardError, "not predicted before the actual kickoff"):
                self._moved(self.LATE, self.EARLY, predicted_at=at)
        self._moved(self.LATE, self.EARLY, predicted_at="2026-10-04T16:59:59Z")

    def test_game_absent_from_schedule_is_pending(self):
        d = _tmpdir(self)
        s = _snap(d, "20260930T150000Z", [{"game_id": "other"}])
        pred = pd.DataFrame([dict(predicted_at_utc="2026-09-30T15:01:00Z", season=2026, week=4, model="champion",
                                  game_id="a", kickoff_utc=self.EARLY, snapshot_file=s.name, p_home=0.6, pick="home",
                                  spread_line=3.0, home_moneyline=-120, away_moneyline=100, implied_p_home=0.52,
                                  paper_bet="none", bet_price=np.nan, stake=0.0)])
        g = G.grade(pred, [s], s, pd.Timestamp("2026-10-06")).iloc[0]
        self.assertEqual((g["result"], g["actual_kickoff_utc"], bool(g["kickoff_moved"])), ("pending", "", False))

    def test_log_loss_and_brier(self):
        d = _tmpdir(self)
        s = _snap(d, "20260930T150000Z", [{"game_id": "a", "home_moneyline": -110, "away_moneyline": -110,
                                           "home_score": 10, "away_score": 3}])
        pred = pd.DataFrame([dict(predicted_at_utc="2026-09-30T15:01:00Z",
                                  season=2026, week=4, model="champion", game_id="a", snapshot_file=s.name,
                                  kickoff_utc="2026-10-04T17:00:00Z", p_home=0.8, pick="home", spread_line=1.0,
                                  home_moneyline=-110, away_moneyline=-110, implied_p_home=0.5,
                                  paper_bet="home", bet_price=-110.0, stake=1.0)])
        g = G.grade(pred, [s], s, pd.Timestamp("2026-10-05")).iloc[0]
        self.assertAlmostEqual(g["log_loss"], -np.log(0.8))
        self.assertAlmostEqual(g["brier"], 0.04)
        self.assertAlmostEqual(g["vegas_log_loss"], -np.log(0.5))
        self.assertEqual((g["vegas_fav"], g["vegas_correct"], g["home_correct"]), ("home", 1.0, 1.0))


# --------------------------------------------------------------------------- #
# Scorecard decision rules (synthetic graded rows)
# --------------------------------------------------------------------------- #
def _graded(weeks, ll_champ, ll_chall, clv=0.0, pending_week=None):
    rows = []
    rng = np.random.default_rng(0)
    for w in weeks:
        for i in range(15):
            gid = f"{w}_{i}"
            for model, ll in (("champion", ll_champ), ("challenger", ll_chall)):
                rows.append(dict(week=w, game_id=gid, model=model, result="home", correct=1.0,
                                 log_loss=ll + rng.normal(0, 0.01), brier=0.2, home_correct=1.0,
                                 vegas_correct=1.0, vegas_log_loss=0.6, vegas_brier=0.2,
                                 p_home=0.60, implied_p_home=0.55,
                                 paper_bet="home", edge_home=0.05, edge_away=-0.05,
                                 bet_outcome="win", units=0.9,
                                 bet_status="official" if model == "champion" else "hypothetical",
                                 clv_status="measured", bet_clv=clv + rng.normal(0, 0.01),
                                 line_move_toward_model=0.0))
    df = pd.DataFrame(rows)
    if pending_week is not None:
        df.loc[df["week"] == pending_week, "result"] = "pending"
    return df


NOW = pd.Timestamp("2026-11-12 22:00:00")      # fixed fake "now" (naive UTC)
PAST = pd.Timestamp("2026-10-01 00:00:00")
FUTURE = pd.Timestamp("2026-12-01 00:00:00")


def _sched(weeks=range(3, 19), n=15, future_weeks=()):
    """Synthetic schedule: game_ids match _graded's; kickoffs past unless listed."""
    return pd.DataFrame([dict(week=w, game_id=f"{w}_{i}", kickoff=FUTURE if w in future_weeks else PAST)
                         for w in weeks for i in range(n)])


def _cp(df, predicted=None, schedule=None, now=NOW):
    """checkpoint_section with prediction files inferred from the graded rows
    (every graded week was predicted, all its games) unless given."""
    if predicted is None:
        predicted = {int(w): set(g["game_id"]) for w, g in df.groupby("week")} if len(df) else {}
    return S.checkpoint_section(df, predicted, _sched() if schedule is None else schedule, now)


class TestScorecard(unittest.TestCase):
    def test_checkpoint_not_evaluable_before_week9_complete(self):
        # week 9 not predicted yet and its games still to come -> wait
        self.assertIn("Not yet evaluable", _cp(_graded(range(4, 9), 0.65, 0.60),
                                               schedule=_sched(future_weeks=(9,))))
        self.assertIn("Not yet evaluable", _cp(_graded(range(4, 10), 0.65, 0.60, pending_week=9)))

    def test_checkpoint_swap_only_when_lower_and_significant(self):
        self.assertIn("Decision: SWAP", _cp(_graded(range(4, 10), 0.65, 0.60)))
        self.assertIn("NO SWAP", _cp(_graded(range(4, 10), 0.60, 0.65)))
        self.assertIn("NO SWAP", _cp(_graded(range(4, 10), 0.65, 0.65)))

    def test_checkpoint_margin_required(self):
        # challenger better by 0.005 per game, highly significant -> still NO SWAP (margin 0.010)
        self.assertIn("NO SWAP", _cp(_graded(range(4, 10), 0.650, 0.645)))
        self.assertIn("Decision: SWAP", _cp(_graded(range(4, 10), 0.650, 0.635)))

    def test_checkpoint_ignores_weeks_after_9(self):
        df = pd.concat([_graded(range(4, 10), 0.60, 0.65), _graded(range(10, 14), 0.70, 0.40)])
        self.assertIn("NO SWAP", _cp(df))

    def test_checkpoint_excludes_week3(self):
        # Amendment 1: week 3 is official but outside the checkpoint window (weeks 4-9).
        # A week 3 strongly favouring either model must not change the decision ...
        df = pd.concat([_graded([3], 0.70, 0.40), _graded(range(4, 10), 0.60, 0.65)])
        self.assertIn("NO SWAP", _cp(df))
        df = pd.concat([_graded([3], 0.40, 0.70), _graded(range(4, 10), 0.65, 0.60)])
        self.assertIn("Decision: SWAP", _cp(df))
        # ... is not counted in n (6 weeks x 15 games) ...
        self.assertIn("n = 90.", _cp(df))
        # ... does not stand in for a missing checkpoint week, and a pending week 3 does not block it.
        self.assertIn("Not yet evaluable", _cp(
            pd.concat([_graded([3], 0.65, 0.60), _graded(range(4, 9), 0.65, 0.60)]),
            schedule=_sched(future_weeks=(9,))))
        self.assertIn("Decision: SWAP", _cp(
            pd.concat([_graded([3], 0.65, 0.60, pending_week=3), _graded(range(4, 10), 0.65, 0.60)])))
        self.assertEqual((S.CHECKPOINT_FIRST_WEEK, S.CHECKPOINT_WEEK), (4, 9))

    # ---- Amendment 4: missed / partially missed weeks ---------------------- #
    def test_missed_week_counts_as_zero_games(self):
        # weeks 4-8 graded, week 9 never predicted and every week-9 kickoff past
        out = _cp(_graded(range(4, 9), 0.65, 0.60))
        self.assertIn("Decision: SWAP", out)
        self.assertIn("n = 75.", out)                    # 5 weeks x 15, week 9 adds 0
        self.assertIn("| 9 | 15 | 0 | 0 | missed", out)
        self.assertIn("Planned window: 90 games", out)    # 6 x 15 in the synthetic schedule

    def test_partial_week_counts_only_predicted_games(self):
        # week 8: only 1 of 15 games predicted (and graded); week 9 missed
        df = pd.concat([_graded(range(4, 8), 0.65, 0.60), _graded([8], 0.65, 0.60)])
        df = df[(df["week"] != 8) | (df["game_id"] == "8_14")]
        out = _cp(df)
        self.assertIn("n = 61.", out)                    # 4 x 15 + 1 + 0
        self.assertIn("| 8 | 15 | 1 | 1 | graded |", out)
        self.assertIn("Decision:", out)

    def test_waits_while_a_predicted_week_has_pending_games(self):
        # week 8 predicted with a pending game -> wait, even though week 9 is a missed week
        df = _graded(range(4, 9), 0.65, 0.60)
        df.loc[(df["week"] == 8) & (df["game_id"] == "8_3"), "result"] = "pending"
        out = _cp(df)
        self.assertIn("Not yet evaluable", out)
        self.assertIn("| 8 | 15 | 15 | – | 1 pending game(s) |", out)
        # ... and a predicted week with no graded file yet also waits
        df = _graded(range(4, 8), 0.65, 0.60)
        pred = {w: {f"{w}_{i}" for i in range(15)} for w in range(4, 9)}
        out = _cp(df, predicted=pred)
        self.assertIn("Not yet evaluable", out)
        self.assertIn("awaiting grading", out)

    def test_does_not_wait_on_a_missed_week(self):
        # two missed weeks (8, 9): evaluable with 4 weeks, no "wait forever"
        out = _cp(_graded(range(4, 8), 0.65, 0.65))
        self.assertNotIn("Not yet evaluable", out)
        self.assertIn("n = 60.", out)
        self.assertIn("NO SWAP", out)
        # but an unpredicted week with a game still to come is not yet "missed"
        sched = _sched()
        sched.loc[(sched["week"] == 9) & (sched["game_id"] == "9_14"), "kickoff"] = FUTURE
        self.assertIn("Not yet evaluable", _cp(_graded(range(4, 8), 0.65, 0.65), schedule=sched))

    def test_week3_counts_toward_season_verdict(self):
        # Amendment 1: week-3 official bets are part of the season-end CLV verdict.
        wk3 = _graded([3], 0.6, 0.6, clv=0.02)
        self.assertIn("**Evidence of an edge**", S.verdict_section(wk3, True))
        self.assertIn(f"n = {len(S.official_bets(wk3))};", S.verdict_section(wk3, True))

    def test_verdict_needs_significant_positive_clv(self):
        self.assertIn("**Evidence of an edge**", S.verdict_section(_graded(range(4, 6), 0.6, 0.6, clv=0.02), True))
        self.assertIn("**No evidence of an edge**", S.verdict_section(_graded(range(4, 6), 0.6, 0.6, clv=-0.02), True))

    def test_verdict_uses_logged_bet_status(self):
        # champion bets have negative CLV, challenger positive; only rows logged
        # as official count -- here the challenger's, as after a checkpoint swap
        df = _graded(range(4, 6), 0.6, 0.6, clv=0.02)
        df.loc[df["model"] == "champion", "bet_clv"] = -0.02
        df["bet_status"] = np.where(df["model"] == "challenger", "official", "hypothetical")
        self.assertIn("**Evidence of an edge**", S.verdict_section(df, True))

    def test_tier_breakdown_uses_bet_side_edge(self):
        row = lambda side, e, o, u, clv, model="champion": dict(
            model=model, paper_bet=side, edge_home=e, edge_away=-e, bet_outcome=o, units=u,
            clv_status="measured", bet_clv=clv)
        df = pd.DataFrame([
            row("home", 0.07, "win", 1.0, 0.01), row("home", 0.10999999, "loss", -1.0, 0.01),
            row("away", -(0.61 - 0.50), "loss", -1.0, -0.02),          # 0.10999999999999999 in floats: one-star
            row("away", -0.16, "win", 2.0, 0.03), row("none", 0.01, "none", 0.0, np.nan),
            row("home", 0.20, "void", 0.0, 0.0, "challenger")])
        rows = {tuple(c.strip() for c in ln.split("|")[1:3]): ln for ln in S.tier_breakdown_table(df).splitlines()[2:]}
        self.assertEqual(len(rows), 6)    # three tiers each for champion and challenger
        lab = S.TIER_LABEL
        self.assertIn("| 2 | 1-1 (0, 0) | +0.00 |", rows["champion", lab["lean"]])
        self.assertIn("| 1 | 0-1 (0, 0) | -1.00 |", rows["champion", lab["one_star"]])
        self.assertIn("| 1 | 1-0 (0, 0) | +2.00 |", rows["champion", lab["two_star"]])
        self.assertIn("small sample (n<30)", rows["champion", lab["two_star"]])
        self.assertIn("| 1 | 0-0 (1, 0) | +0.00 |", rows["challenger", lab["two_star"]])

    def test_markdown_renders(self):
        df = _graded(range(4, 6), 0.6, 0.62)
        md = S.build_markdown(df, 2026, 2, "2026-10-13T00:00:00Z", False,
                              {w: set(g["game_id"]) for w, g in df.groupby("week")}, _sched())
        self.assertIn("## Cumulative -- prediction quality", md)
        self.assertIn("PROVISIONAL", md)
        self.assertIn("## Paper bets (4-point rule, pre-registered)", md)
        self.assertIn(S.tier_breakdown_table(df), md)
        self.assertNotIn("[0.06, 0.08)", md)              # Section 3's buckets are gone (Amendment 8)
        self.assertNotRegex(md, r"(?i)\blean\b")
        self.assertIn("No graded weeks yet", S.build_markdown(pd.DataFrame(), 2026, 0, "t", False, {}, _sched()))


# --------------------------------------------------------------------------- #
# Amendments 6-8: value calls, toss-ups, wins over expected (display only)
# --------------------------------------------------------------------------- #
class TestAmendment6(unittest.TestCase):
    def test_value_tier_boundaries(self):
        # Amendment 7: Lean = [0.04, 0.11), one-star = [0.11, 0.16), two-star = 0.16 and above.
        self.assertIsNone(C.value_tier(0.0399))
        self.assertIsNone(C.value_tier(np.nan))
        self.assertEqual(C.value_tier(0.04), "lean")
        self.assertEqual(C.value_tier(0.57 - 0.53), "lean")       # 0.03999999999999992 in floats
        self.assertEqual(C.value_tier(0.08), "lean")              # Amendment 6's old cutoff: now a Lean
        self.assertEqual(C.value_tier(0.1099), "lean")            # just below 0.11
        self.assertEqual(C.value_tier(0.10999999), "lean")
        self.assertEqual(C.value_tier(0.11), "one_star")          # exactly 0.11 is one-star
        self.assertEqual(C.value_tier(0.61 - 0.50), "one_star")   # 0.10999999999999999 in floats
        self.assertEqual(C.value_tier(0.1599), "one_star")        # just below 0.16
        self.assertEqual(C.value_tier(0.15999999), "one_star")
        self.assertEqual(C.value_tier(0.16), "two_star")          # exactly 0.16 is two-star
        self.assertEqual(C.value_tier(0.66 - 0.50), "two_star")   # 0.16000000000000003 in floats
        self.assertEqual(C.value_tier(0.86 - 0.70), "two_star")   # 0.15999999999999992 in floats
        self.assertEqual(C.value_tier(0.25), "two_star")
        self.assertEqual((C.VALUE_TIER_1_EDGE, C.VALUE_TIER_2_EDGE), (0.11, 0.16))

    def test_value_tier_partitions_qualifying_edges(self):
        # Every edge the bet rule accepts gets exactly one tier, and no other edge gets one;
        # the tiers are contiguous and ordered (an independent interval lookup).
        cuts = ((C.EDGE_THRESHOLD, "lean"), (C.VALUE_TIER_1_EDGE, "one_star"), (C.VALUE_TIER_2_EDGE, "two_star"))
        for e in np.round(np.arange(-0.1, 0.3, 0.00005), 6).tolist():
            want = None
            for lo, name in cuts:
                if round(e, C.EDGE_DECIMALS) >= lo:
                    want = name
            self.assertEqual(C.value_tier(e), want, e)
            self.assertEqual(C.value_tier(e) is not None, C.edge_qualifies(e), e)

    def test_is_value_call(self):
        for e, want in ((np.nan, False), (0.0399, False), (0.04, False), (0.10999999, False), (0.11, True),
                        (0.61 - 0.50, True), (0.16, True), (0.3, True)):
            self.assertIs(C.is_value_call(e), want, e)

    def test_toss_up_boundaries(self):
        self.assertTrue(C.is_toss_up(0.55))                       # exactly 0.55: toss-up (inclusive)
        self.assertTrue(C.is_toss_up(0.45))                       # same game from the other side
        self.assertTrue(C.is_toss_up(0.30 + 0.25))                # 0.55 with float noise
        self.assertTrue(C.is_toss_up(0.5))
        self.assertTrue(C.is_toss_up(0.5499))                     # just below
        self.assertFalse(C.is_toss_up(0.5501))                    # just above
        self.assertFalse(C.is_toss_up(0.4499))
        self.assertFalse(C.is_toss_up(0.9))

    def test_woe_summary(self):
        s = C.woe_summary([1, 0, 1], [0.6, 0.26, 0.45], [0.10, 0.10, 0.04])
        self.assertEqual((s["n"], s["won"]), (3, 2))
        self.assertAlmostEqual(s["vegas_expected"], 1.31)
        self.assertAlmostEqual(s["woe"], 0.69)
        self.assertAlmostEqual(s["woe_per_call"], 0.23)
        self.assertAlmostEqual(s["model_expected"], 0.24)
        self.assertAlmostEqual(s["model_expected_per_call"], 0.08)
        e = C.woe_summary([], [], [])
        self.assertEqual((e["n"], e["won"], e["woe"]), (0, 0, 0.0))
        self.assertTrue(np.isnan(e["woe_per_call"]))

    def test_side_helpers(self):
        self.assertAlmostEqual(C.side_implied("home", 0.7), 0.7)
        self.assertAlmostEqual(C.side_implied("away", 0.7), 0.3)
        self.assertEqual(C.side_edge("away", -0.09, 0.09), 0.09)

    def _calls(self):
        # five official champion calls: home 0.05 win (Lean), away 0.17 loss (two-star), home 0.16 void
        # (two-star), home 0.11 win (one-star), away 0.1099 loss (Lean); plus a challenger (hypothetical)
        # call and a no-bet row that must be ignored.
        rows = [("home", 0.05, 0.50, "win"), ("away", -0.17, 0.40, "loss"), ("home", 0.16, 0.60, "void"),
                ("home", 0.11, 0.30, "win"), ("away", -0.1099, 0.80, "loss")]
        df = pd.DataFrame([dict(model="champion", game_id=f"g{i}", paper_bet=s, edge_home=e, edge_away=-e,
                                implied_p_home=imp, bet_outcome=o, bet_status="official")
                           for i, (s, e, imp, o) in enumerate(rows)])
        extra = pd.DataFrame([dict(model="challenger", game_id="g0", paper_bet="home", edge_home=0.2,
                                   edge_away=-0.2, implied_p_home=0.5, bet_outcome="win", bet_status="hypothetical"),
                              dict(model="champion", game_id="g9", paper_bet="none", edge_home=0.01,
                                   edge_away=-0.01, implied_p_home=0.5, bet_outcome="none", bet_status="official")])
        return pd.concat([df, extra], ignore_index=True)

    def test_value_woe_rows_per_tier_sum_to_all(self):
        r = S.value_woe_rows(self._calls())
        self.assertEqual(set(r), {"all", "lean", "value_calls", "one_star", "two_star"})
        order = ("all",) + C.VALUE_TIERS
        self.assertEqual([r[k]["calls"] for k in order], [5, 2, 1, 2])
        self.assertEqual((r["lean"]["wins"], r["lean"]["losses"]), (1, 1))
        self.assertEqual((r["one_star"]["wins"], r["one_star"]["losses"]), (1, 0))
        self.assertEqual((r["two_star"]["losses"], r["two_star"]["pushes"]), (1, 1))
        self.assertEqual([r[k]["n"] for k in order], [4, 2, 1, 1])                   # the push is excluded
        # vegas expected: Lean home 0.50 + away side of 0.80 = 0.20; one-star home 0.30;
        # two-star away side of 0.40 = 0.60
        self.assertAlmostEqual(r["lean"]["vegas_expected"], 0.70)
        self.assertAlmostEqual(r["one_star"]["vegas_expected"], 0.30)
        self.assertAlmostEqual(r["two_star"]["vegas_expected"], 0.60)
        self.assertAlmostEqual(r["all"]["woe"], 2 - 1.60)
        for f in ("calls", "wins", "losses", "pushes", "pending", "n", "won"):
            self.assertEqual(sum(r[k][f] for k in C.VALUE_TIERS), r["all"][f], f)
        for f in ("vegas_expected", "model_expected", "woe"):
            self.assertAlmostEqual(sum(r[k][f] for k in C.VALUE_TIERS), r["all"][f], msg=f)
        # Amendment 8: value calls = one-star + two-star; + non-starred = every paper bet
        for f in ("calls", "wins", "losses", "pushes", "n", "won", "vegas_expected", "model_expected", "woe"):
            self.assertAlmostEqual(sum(r[k][f] for k in C.STARRED_TIERS), r["value_calls"][f], msg=f)
            self.assertAlmostEqual(r["value_calls"][f] + r["lean"][f], r["all"][f], msg=f)
        self.assertAlmostEqual(r["all"]["model_expected"], 0.05 + 0.17 + 0.11 + 0.1099)
        t = S.value_woe_table(self._calls())
        self.assertIn("| Non-starred [0.04, 0.11) | 2 | 1-1 (0, 0) | 2 | 1 | 0.700 | 0.160 | +0.300 | +0.1500 | +0.0799 |", t)   # (0.05 + 0.1099) / 2
        self.assertIn("| ★ [0.11, 0.16) | 1 | 1-0 (0, 0) | 1 | 1 | 0.300 | 0.110 | +0.700 | +0.7000 | +0.1100 |", t)
        self.assertIn("| ★★ [0.16+) | 2 | 0-1 (1, 0) | 1 | 0 | 0.600 | 0.170 | -0.600 | -0.6000 | +0.1700 |", t)

    def test_official_call_without_tier_refuses(self):
        df = self._calls()
        df.loc[0, "edge_home"] = 0.03   # an "official" call below the bet threshold has no tier
        with self.assertRaises(ValueError):
            S.official_paper_bets(df)

    def test_confidence_rows(self):
        df = pd.DataFrame([dict(model="champion", p_home=p, result=r, correct=c) for p, r, c in (
            (0.55, "home", 1.0), (0.45, "away", 0.0), (0.70, "home", 1.0), (0.20, "away", 1.0),
            (0.52, "tie", np.nan), (0.80, "pending", np.nan))]
            + [dict(model="challenger", p_home=0.5, result="home", correct=0.0)])
        r = S.confidence_rows(df)
        self.assertEqual(r["toss_up"], {"logged": 3, "acc": (1, 2)})      # tie logged, not in accuracy
        self.assertEqual(r["confident"], {"logged": 3, "acc": (2, 2)})    # pending logged, not in accuracy
        self.assertEqual(r["all"], {"logged": 6, "acc": (3, 4)})
        self.assertIn("| Toss-up (favorite <= 0.55) | 3 | 1/2 = 0.500 [", S.confidence_table(df))

    def test_section_in_markdown(self):
        df = _graded(range(4, 6), 0.6, 0.62)
        md = S.build_markdown(df, 2026, 2, "2026-10-13T00:00:00Z", False,
                              {w: set(g["game_id"]) for w, g in df.groupby("week")}, _sched())
        self.assertIn("## Value calls (★ and ★★), wins over expected, and toss-ups (DESCRIPTIVE ONLY)", md)
        self.assertIn(S.amendment6_section(df), md)


# --------------------------------------------------------------------------- #
# Live features: unplayed path == played path (reads the raw cache only)
# --------------------------------------------------------------------------- #
class TestLiveFeatures(unittest.TestCase):
    def test_masked_week_equivalence_2026_week2(self):
        from src import live_features as LF
        schedules, pbp = LF.load_raw(2026)
        frame, _ = LF.build_live_frame(schedules, pbp, 2026)
        self.assertEqual(LF.masked_week_equivalence(schedules, pbp, frame, 2026, 2), 16)


if __name__ == "__main__":
    prog = unittest.main(exit=False, verbosity=2)
    sys.exit(0 if prog.result.wasSuccessful() else 1)
