"""Offline installation and launcher checks from outside the checkout."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "third_party/robosandbox_api"


class SandboxPackagingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1",
                        PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1")
        self.env.pop("PYTHONPATH", None)

    def command(self, *args):
        result = subprocess.run(args, cwd=self.work, env=self.env, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_wheel_and_editable_install(self):
        # pip normally isolates build requirements. This offline test uses the
        # active interpreter's tools so it never downloads a build backend.
        try:
            version("pip")
            version("wheel")
            supports_editable = int(version("setuptools").split(".")[0]) >= 68
        except PackageNotFoundError:
            supports_editable = False
        if not supports_editable:
            self.skipTest("Offline packaging test requires pip, setuptools>=68 and wheel in the test environment")

        # Build a small source copy so setuptools never writes to the checkout.
        source = self.work / "checkout"
        source.mkdir()
        for path in [*ROOT.glob("*.py"), ROOT / "pyproject.toml", ROOT / "LICENSE"]:
            shutil.copy2(path, source)
        for name in ("client_server", "evaluation", "utils", "policy/demo_policy", "policy/demo_agent",
                     "policy/Codex_Harness"):
            shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "checkpoints"))
        shutil.copy2(ROOT / "policy/__init__.py", source / "policy")
        if (SDK / "src/robosandbox_api/__init__.py").is_file():
            (source / "third_party").mkdir()
            (source / "third_party/robosandbox_api").symlink_to(SDK, target_is_directory=True)

        pip = (sys.executable, "-m", "pip")
        flags = ("--no-deps", "--no-build-isolation")
        self.command(*pip, "wheel", *flags, source)
        wheel, = self.work.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            files = set(archive.namelist())
            for name in ("evaluation/examiner.py", "evaluation/runner.py", "evaluation/trials.py",
                         "evaluation/recovery.py", "policy/demo_policy/model.py",
                         "policy/demo_policy/deploy.py",
                         "policy/demo_agent/agent.py",
                         "policy/demo_agent/deploy.py", "policy/demo_agent/deploy.yml",
                         "policy/Codex_Harness/agent.py", "policy/Codex_Harness/deploy.yml",
                         "policy/Codex_Harness/codex_config.toml", "sandbox_api.py",
                         "policy/demo_policy/deploy.yml", "utils/process_data.py",
                         "policy_template.py"):
                self.assertIn("XPolicyLab/" + name, files)
            self.assertIn("client_server/ws/model_server.py", files)
            for name in files:
                self.assertFalse({"third_party", "robosandbox_api", "adapters", "demos"} & set(Path(name).parts))
                self.assertNotIn(os.fsencode(source), archive.read(name))

        # Reuse dependency directories without loading any pre-existing editable
        # install hooks. Only the test checkout gets an editable install.
        env = self.work / "venv"
        venv.EnvBuilder(with_pip=False).create(env)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        target = Path(self.command(python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))").strip())
        self.command(*pip, "install", *flags, "--target", target, "-e", source)
        (target / "dependencies.pth").write_text("\n".join(site.getsitepackages()) + "\n")
        loaded = self.command(python, "-c", "import XPolicyLab.policy.demo_policy.model as m; print(m.__file__)")
        self.assertEqual(Path(loaded.strip()), source / "policy/demo_policy/model.py")
        if (source / "third_party/robosandbox_api").exists():
            for entry in ("examiner", "runner"):
                self.assertIn("usage:", self.command(python, "-m", "XPolicyLab.evaluation." + entry, "--help"))
            paths = self.command(python, "-c", (
                "import XPolicyLab.evaluation, robosandbox_api, sys\n"
                "print(*sys.path, sep='\\n')"
            ))
            self.assertNotIn(SDK.resolve(), {Path(p).resolve() for p in paths.splitlines()})

    @unittest.skipUnless((SDK / "src/robosandbox_api/__init__.py").is_file(), "SDK checkout required")
    def test_launcher_forwards_optional_arguments(self):
        python = self.work / "python"
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
        python.chmod(0o755)
        self.env.update(PATH=str(self.work) + os.pathsep + self.env["PATH"],
                        EVAL_EPISODES="3", EVAL_TIMEOUT_S="12.5")
        for checkpoint in ("", "null", "relative path/model"):
            with self.subTest(checkpoint=checkpoint):
                args = self.command("bash", ROOT / "policy/demo_policy/eval.sh", "RoboDojo", "stack_bowls",
                                    checkpoint, "arx_x5", "7", "2", "4", "current", "current").splitlines()
                self.assertEqual(args[:3], ["4", "-m", "XPolicyLab.evaluation.examiner"])
                self.assertEqual(args[args.index("--seed") + 1], "7")
                self.assertEqual(args[args.index("--episodes") + 1], "3")
                self.assertEqual(args[args.index("--timeout-s") + 1], "12.5")
                self.assertNotIn("--action-type", args)
                command = args[args.index("--command") + 1:]
                self.env["XPL_CALLER_PYTHON"] = str(python)
                expected = ["2", "-m", "XPolicyLab.evaluation.runner", "--policy", "demo_policy"]
                if checkpoint not in ("", "null"):
                    expected += ["--checkpoint=" + checkpoint]
                self.assertEqual(self.command(*command).splitlines(), expected)

    @unittest.skipUnless((SDK / "src/robosandbox_api/__init__.py").is_file(), "SDK checkout required")
    def test_launcher_accepts_checkpoint_starting_with_dash(self):
        self.env.update(PYTHONPATH=os.pathsep.join((str(ROOT.parent), str(SDK / "src"))),
                        EVAL_ENV_TYPE="debug", EVAL_MAX_STEPS="1", EVAL_TIMEOUT_S="10")
        output = self.command("bash", ROOT / "policy/demo_policy/eval.sh", "MockRobot", "align_blocks",
                              "-latest", "arx_x5", "7", "0", "0", "current", "current")
        self.assertIn("[MAIN] eval finished", output)

    def test_demo_stubs_use_checkpoint_name_and_robot(self):
        for script in ("process_data.sh", "train.sh"):
            shutil.copy2(ROOT / "policy/demo_policy" / script, self.work)
        args = ["RoboDojo", "run", "arx_x5"]
        self.assertIn("/data/RoboDojo-run-arx_x5\n", self.command("bash", "process_data.sh", *args, "10"))
        for index in range(3):
            empty = args.copy()
            empty[index] = ""
            result = subprocess.run(["bash", "process_data.sh", *empty], cwd=self.work,
                                    env=self.env, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)
        self.command("bash", "train.sh", *args, "7", "0")
        self.assertTrue((self.work / "checkpoints/RoboDojo-run-arx_x5-7").is_dir())
        for script, extra in (("process_data.sh", ["joint"]), ("train.sh", ["ee", "7", "0"])):
            result = subprocess.run(["bash", script, *args, *extra], cwd=self.work, env=self.env,
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)

    def test_exact_dojo_count_forwarded_only_for_native_dojo(self):
        python = self.work / "python"
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        python.chmod(0o755)
        self.env.update(PATH=str(self.work) + os.pathsep + self.env["PATH"], EVAL_NUM="25")
        for mode, bench in (("sim", "RoboDojo"), ("sim", "RoboTwin"), ("debug", "RoboDojo")):
            self.env["EVAL_ENV_TYPE"] = mode
            args = self.command("bash", ROOT / "policy/demo_policy/eval.sh", bench, "stack_bowls",
                                "null", "arx_x5", "7", "2", "4", "current", "current").splitlines()
            if (mode, bench) == ("sim", "RoboDojo"):
                self.assertEqual(args[args.index("--eval-num") + 1], "25")
            else:
                self.assertNotIn("--eval-num", args)

    def test_removed_argument_is_rejected_before_launch(self):
        result = subprocess.run(
            ["bash", ROOT / "policy/demo_policy/eval.sh", "RoboDojo", "stack_bowls",
             "demo", "arx_x5", "joint", "7", "0", "0", "current", "current"],
            cwd=self.work, env=self.env, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("ROBOT SEED", result.stderr)
        self.assertNotIn("ACTION", result.stderr)
