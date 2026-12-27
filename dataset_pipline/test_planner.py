"""Run with python -m unittest dataset_pipline.test_planner from the repo root."""
import unittest
from pathlib import Path

import numpy as np
import yaml

from dataset_pipline.planner import preview_route
from dataset_pipline.trajectory import make_forward_poses, motion_metrics


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((Path(__file__).parent / 'config/config.yaml').read_text())
        self.plan = self.cfg['trajectory']

    def test_bend_requires_more_time(self):
        def preview(n):
            return preview_route([[0, 0], [50, 0], [100, 0], [100, 100]], [0, 0, 100, 100],
                                 n, 15, self.plan)
        short = preview(40)
        self.assertFalse(short['feasible'])
        route = preview(short['recommended_frames'])
        self.assertTrue(route['feasible'])
        self.assertLessEqual(route['max_turn_rate_deg_s'], self.plan['max_turn_rate_deg_s'])

    def test_camera_follows_bend_in_preview_and_render(self):
        self.plan.update(heading_lookahead_m=80., look_at_center_xy=[50., 50.],
                         look_at_z=0., camera_tilt_lock_deg=30.)
        route = preview_route([[0, 0], [50, 0], [100, 0], [100, 100]],
                              [0, 0, 100, 100], 1500, 15, self.plan)
        self.assertTrue(route['feasible'])
        xy = route['xy']
        tangent = np.gradient(xy, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        yaw = route['yaw']
        np.testing.assert_allclose(np.c_[np.cos(yaw), np.sin(yaw)], tangent, atol=1e-8)
        rot = make_forward_poses(np.c_[xy, np.full(len(xy), 80.)], self.cfg)
        np.testing.assert_allclose(rot[:, :2, 2], .5 * tangent, atol=1e-8)

    def test_camera_is_upright(self):
        self.plan.update(camera_center_weight=0., look_at_center_xy=[0., 0.], look_at_z=0.)
        for heading in ([1., 0.], [0., 1.], [-1., 0.], [0., -1.]):
            xy = np.arange(10)[:, None] * heading
            xyz = np.column_stack((xy, np.full(10, 80.)))
            for tilt in (0., 30., 70.):
                self.plan['camera_tilt_lock_deg'] = tilt
                rot = make_forward_poses(xyz, self.cfg)
                right = [heading[1], -heading[0], 0.]
                np.testing.assert_allclose(rot[:, :, 0], np.tile(right, (10, 1)), atol=1e-10)
                np.testing.assert_allclose(-rot[:, 2, 1], np.sin(np.deg2rad(tilt)), atol=1e-10)
                np.testing.assert_allclose(-rot[:, :2, 1] @ heading, np.cos(np.deg2rad(tilt)))

    def test_camera_crosses_aim_target(self):
        self.plan.update(camera_center_weight=1., look_at_center_xy=[0., 0.],
                         look_at_z=0., camera_tilt_lock_deg=55., max_turn_rate_deg_s=4.)
        xyz = np.column_stack((np.linspace(-50, 50, 1001), np.zeros(1001), np.full(1001, 80.)))
        rotations = make_forward_poses(xyz, self.cfg)
        np.testing.assert_allclose(np.linalg.det(rotations), 1., atol=1e-8)
        peaks = motion_metrics(xyz, rotations, self.cfg)
        self.assertAlmostEqual(peaks['max_camera_rate_deg_s'], 4.)
        rotations[10] = rotations[-1]
        with self.assertRaisesRegex(ValueError, 'max_camera_rate_deg_s'):
            motion_metrics(xyz, rotations, self.cfg)


if __name__ == '__main__':
    unittest.main()
