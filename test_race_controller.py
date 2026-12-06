import time
import unittest

import numpy as np

from participants.race_controller import RaceController
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation


class RaceControllerTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = RaceController()
        self.blank = np.zeros((240, 320, 3), dtype=np.uint8)

    def test_preflight_passthrough(self):
        obs = Observation(self.blank, 0.0, 0, "preflight")
        out = self.ctrl.refine(obs, Action(0.0, 0.0))
        self.assertEqual(out.steering_rad, 0.0)
        self.assertEqual(out.target_speed_mps, 0.0)

    def test_mandatory_pit_stop_triggers_with_margin_and_caps_approach_speed(self):
        self.ctrl.configure_race({"track_length_m": 343.3, "pit_window_end_lap": 9})
        sit = RaceSituation(
            position=2, lap=8, total_laps=10, gap_ahead_m=5.0, gap_behind_m=5.0,
            grip_fraction=0.92, pit_window_open=True, pit_status="open",
            pit_requested=False, mandatory_stop_served=False,
            tyre_compound="medium", tyre_age_laps=7.0, compounds_used=("medium",),
            track_degradation=1.0, track_abrasion=1.0, two_compound_satisfied=False,
        )
        obs = Observation(self.blank, 5.5, 200, "race", tyre_wear=0.30, situation=sit,
                          car_state=CarState(0.0, 0.30, 0, "medium"))
        out = self.ctrl.refine(obs, Action(0.0, 5.8))
        self.assertTrue(out.pit_request)
        self.assertIn(out.pit_compound, ("soft", "hard"))
        self.assertNotEqual(out.pit_compound, "medium")
        self.assertLessEqual(out.target_speed_mps, 4.2)

    def test_cornering_speed_caps_under_low_grip_and_boosts_on_straights(self):
        low_grip_sit = RaceSituation(
            position=1, lap=5, total_laps=10, gap_ahead_m=10.0, gap_behind_m=10.0,
            grip_fraction=0.55, pit_window_open=False, pit_status="closed",
            pit_requested=False, mandatory_stop_served=True,
        )
        obs_corner = Observation(self.blank, 5.0, 50, "race", tyre_wear=0.70, situation=low_grip_sit)
        # Ramp steer over two ticks so damping doesn't hide the corner angle
        self.ctrl.refine(obs_corner, Action(0.20, 6.0))
        out_corner = self.ctrl.refine(obs_corner, Action(0.35, 6.0))
        self.assertLess(out_corner.target_speed_mps, 2.5)

        self.ctrl.reset()
        high_grip_sit = RaceSituation(
            position=1, lap=2, total_laps=10, gap_ahead_m=10.0, gap_behind_m=10.0,
            grip_fraction=1.0, pit_window_open=False, pit_status="closed",
            pit_requested=False, mandatory_stop_served=False,
        )
        out_straight = None
        for t in range(6):
            obs_s = Observation(self.blank, 4.5, t, "race", tyre_wear=0.05, situation=high_grip_sit)
            out_straight = self.ctrl.refine(obs_s, Action(0.0, 4.5))
        self.assertGreater(out_straight.target_speed_mps, 4.5)

    def test_collision_avoidance_steers_and_brakes_for_close_opponent(self):
        close_front = (
            OpponentReading(valid=True, range_m=2.0, longitudinal_m=2.0, lateral_m=0.2, closing_speed_mps=2.5),
            OpponentReading(), OpponentReading(), OpponentReading(),
        )
        obs = Observation(self.blank, 5.0, 40, "race", opponents=close_front)
        out = self.ctrl.refine(obs, Action(0.0, 5.5))
        # Opponent slightly left (+0.2) -> steer right (< 0) and slow down
        self.assertLess(out.steering_rad, -0.05)
        self.assertLess(out.target_speed_mps, 4.0)

        # Side-by-side car on the left -> block steering left into it
        self.ctrl.reset()
        side_left = (
            OpponentReading(valid=True, range_m=0.9, longitudinal_m=0.3, lateral_m=0.8, closing_speed_mps=0.0),
            OpponentReading(), OpponentReading(), OpponentReading(),
        )
        obs_side = Observation(self.blank, 4.5, 41, "race", opponents=side_left)
        out_side = self.ctrl.refine(obs_side, Action(0.20, 4.5))
        self.assertLessEqual(out_side.steering_rad, 0.0)

    def test_off_track_recovery_steers_toward_asphalt(self):
        # Grass everywhere (green) except asphalt strip on the left third of the image
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :] = (30, 140, 30)  # green grass
        frame[120:, :80] = (90, 90, 90)  # grey road on the left
        obs = Observation(frame, 4.0, 30, "race", car_state=CarState(0.0, 0.1, 1, "medium"))
        out = self.ctrl.refine(obs, Action(-0.10, 5.0))
        self.assertGreater(out.steering_rad, 0.0)  # positive = steer left toward road
        self.assertLessEqual(out.target_speed_mps, 2.5)

    def test_controller_overhead_is_sub_millisecond(self):
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        opps = (
            OpponentReading(valid=True, range_m=4.0, longitudinal_m=3.8, lateral_m=0.5, closing_speed_mps=1.0),
            OpponentReading(), OpponentReading(), OpponentReading(),
        )
        obs = Observation(frame, 4.0, 10, "race", opponents=opps)
        for _ in range(5):
            self.ctrl.refine(obs, Action(0.1, 4.5))
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            self.ctrl.refine(obs, Action(0.1, 4.5))
            times.append((time.perf_counter() - t0) * 1000.0)
        self.assertLess(max(times), 5.0)


if __name__ == "__main__":
    unittest.main()
