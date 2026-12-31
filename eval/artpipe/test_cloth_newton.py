"""Unit tests for the Newton CPU cloth solver behind `clothbake` (`solver="newton"`)."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import registry  # noqa: E402
from capabilities.clothbake import plan, run  # noqa: E402


def _job(**kwargs):
    return registry.normalize(dict(kind="clothbake", seed=17, **kwargs))


class ClothNewtonContractTests(unittest.TestCase):
    def test_default_solver_stays_pbd_and_newton_validates(self):
        step = _job(pins=[0, 4, 8])
        self.assertEqual(step["solver"], "pbd")
        n_step = _job(pins=[0, 4, 8], solver="newton")
        self.assertEqual(n_step["solver"], "newton")
        registry.validate(n_step)
        with self.assertRaises(ValueError):
            registry.validate(_job(pins=[0, 4, 8], solver="unknown_solver"))

    def test_a_missing_newton_environment_is_named_before_a_run(self):
        self.assertEqual(plan.needs(_job(pins=[0])), {})
        step = _job(pins=[0, 4, 8], solver="newton")
        with mock.patch.object(plan.paths, "code_root", Path("/none")), \
                mock.patch.object(plan.paths, "runtime_home", Path("/none")):
            missing = "/none/packages/newton-cpu/.venv/bin/python"
            self.assertEqual(plan.needs(step), {"commands": [missing]})
            with self.assertRaisesRegex(RuntimeError, missing):
                run.simulate_newton(step, *run.mesh(step, None))

    def test_doctor_and_plan_name_cli_stage_and_exact_newton_command_when_uninstalled(self):
        import installation
        import model_registry
        import tempfile
        import ways

        models = model_registry.Registry()
        step = _job(pins=[0, 4, 8], solver="newton")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.object(plan.paths, "code_root", home), \
                    mock.patch.object(plan.paths, "runtime_home", home):
                inv = installation.Plan(home, models, [step], lambda names: list(names))
                rep = inv.report()
                self.assertEqual(rep.get("setup_fix_cmd"), "./art setup --tools --stage cli")
                self.assertIn("packages/newton-cpu/.venv/bin/pip install newton==1.9.0 warp-lang==1.20.1",
                              rep.get("fix_cmd", ""))
                newton_tool = next(t for t in rep["tools"] if t["id"].endswith("packages/newton-cpu/.venv/bin/python"))
                self.assertEqual(newton_tool["provider"], "manual")
                self.assertEqual(newton_tool["license"], "Apache-2.0")

                # Once cli packages are present, fix_cmd still names the exact Newton install command.
                inv_only_newton = installation.Plan(home, models, [step], lambda names: [])
                rep2 = inv_only_newton.report()
                self.assertNotIn("setup_fix_cmd", rep2)
                self.assertIn("python3 -m venv packages/newton-cpu/.venv", rep2.get("fix_cmd", ""))
                self.assertIn("newton==1.9.0 warp-lang==1.20.1", rep2.get("fix_cmd", ""))

        # Route ways list both default pbd and optional newton.
        solvers = [row.get("set", {}).get("solver") for row in ways.options(step)]
        self.assertEqual(solvers, ["pbd", "newton"])


@unittest.skipUnless(plan.newton_python().is_file(), "needs packages/newton-cpu/.venv, which ./art describe clothbake says how to install")
class ClothNewtonRuntimeTests(unittest.TestCase):
    def test_newton_solver_holds_pins_clears_sphere_and_limits_stretch(self):
        step = _job(
            grid=[11, 11], pins=[0, 5, 10], frames=8, fps=24, substeps=4, iterations=20,
            solver="newton",
            proxies=[dict(radius=0.22, centers=[[-0.1, 0.5, -0.45], [0.1, 0.5, 0.15]])],
        )
        rest, faces = run.mesh(step, None)
        frames, metrics = run.simulate(step, rest, faces)
        self.assertEqual(frames.shape, (8, 121, 3))
        self.assertTrue(np.isfinite(frames).all())
        self.assertTrue((frames[:, step["pins"]] == rest[step["pins"]]).all())
        self.assertEqual(run.intersections(step, frames, faces), 0)
        self.assertLess(metrics["stretch"], 0.10)
        self.assertGreater(metrics["loop_jump"], 0.05)

    def test_newton_solver_handles_3d_cylindrical_skirt(self):
        n_ang, n_row = 16, 8
        verts = []
        for j in range(n_row):
            y = 0.9 - 0.55 * (j / (n_row - 1))
            r = 0.18 + 0.08 * (j / (n_row - 1))
            for i in range(n_ang):
                th = 2 * np.pi * i / n_ang
                verts.append([r * np.cos(th), y, r * np.sin(th)])
        verts = np.asarray(verts, float)
        faces = []
        for j in range(n_row - 1):
            for i in range(n_ang):
                i2 = (i + 1) % n_ang
                a, b = j * n_ang + i, j * n_ang + i2
                c, d = (j + 1) * n_ang + i, (j + 1) * n_ang + i2
                faces.append([a, c, b])
                faces.append([b, c, d])
        faces = np.asarray(faces, int)
        step = _job(
            pins=list(range(n_ang)), frames=8, fps=24, solver="newton",
            proxies=[dict(radius=0.10, centers=[[0.0, 0.55, 0.0], [0.0, 0.55, 0.18]])],
        )
        frames, metrics = run.simulate(step, verts, faces)
        self.assertTrue(np.isfinite(frames).all())
        self.assertEqual(run.intersections(step, frames, faces), 0)
        self.assertLess(metrics["stretch"], 0.10)


if __name__ == "__main__":
    unittest.main()
