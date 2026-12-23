"""The model owns the control loop. The environment owns the episode."""

import os
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "third_party/robosandbox_api"
if not (SDK / "src/robosandbox_api/__init__.py").exists():
    raise unittest.SkipTest("Initialize the RoboSandbox submodule for sandbox integration tests")
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))
from XPolicyLab.evaluation import EnvManager, PolicyManager, examiner
from XPolicyLab.policy_template import BasePolicy, ModelPolicy
from demos.consumer.evaluation.demo_policy import DemoPolicy, eval_episode as sdk_eval_episode
from demos.provider.mock_robot import DemoSourceRobotEnv
from robosandbox_api import ErrorCode, SandboxError, hold_action
from robosandbox_api.access import SessionAuth, link_session
from XPolicyLab.evaluation.examiner import benchmark_root, examine, make_environment
from XPolicyLab.evaluation.runner import PolicyRunner, load_config, run_episode
from XPolicyLab.policy.demo_policy import deploy
from XPolicyLab.policy.demo_policy.model import Model
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class SandboxEvaluationTests(unittest.TestCase):
    def test_demo_defines_one_local_entry_point(self):
        self.assertIs(PolicyRunner("demo_policy").policy_class, Model)
        self.assertTrue(issubclass(Model, ModelPolicy))
        self.assertTrue(issubclass(ModelPolicy, BasePolicy))
        self.assertEqual(BasePolicy.__abstractmethods__, {"__init__", "reset", "close"})
        self.assertFalse(issubclass(PolicyRunner("demo_agent").policy_class, ModelPolicy))
        from XPolicyLab.evaluation import model_loop
        self.assertIs(deploy.eval_one_episode, model_loop.eval_one_episode)
        self.assertFalse(hasattr(deploy, "eval_episode"))
        self.assertFalse(hasattr(deploy, "eval_one_episode_batch"))
        for cls in (Model, PolicyManager):
            self.assertFalse(hasattr(cls, "get_action_batch"))
            self.assertFalse(hasattr(cls, "update_obs_batch"))

    def test_model_policy_defaults(self):
        policy = ModelPolicy()
        self.assertEqual(policy.max_num_envs, 1)
        self.assertIsNone(policy.model)
        policy.prepare_case({})
        policy.reset()
        with self.assertRaisesRegex(NotImplementedError, "update_obs"):
            policy.update_obs([])
        with self.assertRaisesRegex(NotImplementedError, "get_action"):
            policy.get_action()
        policy.on_trial_end({})
        policy.close()

    def test_one_or_many_slots_use_the_same_list_contract(self):
        for n in (1, 3):
            with self.subTest(num_envs=n), DemoSourceRobotEnv() as provider:
                provider.create_session(tasks="align_blocks", num_envs=n, max_steps=3)
                provider.reset()
                with link_session(env=provider) as link:
                    env = EnvManager(link)
                    model = PolicyManager(Model, {}, env).policy
                    with patch.object(model, "prepare_case") as prepare, \
                         patch.object(model, "on_trial_end") as end, \
                         patch.object(model, "reset", wraps=model.reset) as reset, \
                         patch.object(model, "update_obs", wraps=model.update_obs) as observe, \
                         patch.object(model, "get_action", wraps=model.get_action) as predict:
                        deploy.eval_one_episode(env, model)
                    ids = list(range(n))
                    prepare.assert_called_once_with({"task_name": "align_blocks", "bench_name": "MockRobot"})
                    reset.assert_called_once_with()
                    end.assert_called_once_with({})
                    self.assertEqual([c.kwargs["env_ids"] for c in predict.call_args_list], [ids, ids])
                    self.assertEqual([c.kwargs["env_ids"] for c in observe.call_args_list],
                                     [ids, ids, ids])
                    self.assertEqual(env.step_counts, [3] * n)

    def test_env_ids_defaults_to_all_slots_and_supports_take_action_chunk(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=2, max_steps=3)
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                policy = PolicyManager(Model, {}, env).policy
                frames = env.get_obs()["observations"]
                policy.update_obs(frames)
                chunks = policy.get_action()
                self.assertEqual(len(chunks[0]), 2)
                res = env.take_action_chunk(chunks)
                self.assertEqual(res["executed_steps"], [2, 2])
                res2 = env.take_action_chunk([[chunks[1][0]]], env_ids=[1])
                self.assertEqual(res2["executed_steps"], [0, 1])
                self.assertEqual(env.step_counts, [2, 3])

    def test_benchmark_root_prefers_explicit_then_parent_then_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            module = root / "XPolicyLab/evaluation/examiner.py"
            with patch("XPolicyLab.evaluation.examiner.__file__", str(module)):
                for name, marker in (("RoboDojo", "env_cfg/sim/sim_config.yml"),
                                     ("RoboTwin", "env_cfg/task_config/_eval_step_limit.yml")):
                    key = name.upper() + "_ROOT"
                    with self.subTest(name=name), patch.dict(os.environ, {key: ""}):
                        self.assertIsNone(benchmark_root(name))
                        (root / marker).parent.mkdir(parents=True)
                        (root / marker).touch()
                        self.assertEqual(benchmark_root(name), root)
                        os.environ[key] = str(root / "custom")
                        self.assertEqual(benchmark_root(name), root / "custom")

    def test_sdk_and_xpolicylab_drive_the_same_episode(self):
        def record(use_sdk, n):
            with DemoSourceRobotEnv() as provider:
                provider.create_session(tasks="align_blocks", num_envs=n, max_steps=4)
                provider.reset(seeds=list(range(n)))
                if n == 3:
                    # Slot 1 finishes halfway through the second prediction.
                    obs = provider.get_obs(env_ids=[1])["observations"][0]
                    provider.take_action([hold_action(obs, provider.action_spec)], env_ids=[1])
                with link_session(env=provider) as link, \
                     patch.object(link, "get_obs", wraps=link.get_obs) as read, \
                     patch.object(link, "take_action", wraps=link.take_action) as step:
                    if use_sdk:
                        with patch("builtins.print"):
                            sdk_eval_episode(link, DemoPolicy(link.action_spec))
                    else:
                        run_episode(link, "demo_policy")
                    self.assertTrue(link.is_done)
                    reads = [c.kwargs["env_ids"] for c in read.call_args_list]
                    moves = [(c.kwargs["env_ids"], c.args[0]) for c in step.call_args_list]
                return reads, moves, provider.finish()["scores"]

        for n in (1, 3):
            with self.subTest(num_envs=n):
                actual = record(False, n)
                np.testing.assert_equal(actual, record(True, n))
                self.assertEqual(actual[0][-1], [0] if n == 1 else [0, 2])
                self.assertEqual(actual[2], [1.0] * n)

    def test_same_session_accepts_joint_and_ee_and_rejects_conflict(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=1, max_steps=4)
            provider.reset(seeds=[0])
            with link_session(env=provider) as link:
                env = EnvManager(link)
                obs = env.get_obs()["observations"][0]
                joint_act = hold_action(obs, env.action_spec)
                self.assertEqual(list(joint_act["left_arm"]), ["joint_state"])
                ee_act = {
                    "left_arm": {"ee_pose": obs["state"]["left_arm"]["ee_pose"]},
                    "left_ee": {"joint_state": obs["state"]["left_ee"]["joint_state"]},
                    "right_arm": {"ee_pose": obs["state"]["right_arm"]["ee_pose"]},
                    "right_ee": {"joint_state": obs["state"]["right_ee"]["joint_state"]},
                }
                conflict_act = {
                    **joint_act,
                    "left_arm": {
                        "joint_state": obs["state"]["left_arm"]["joint_state"],
                        "ee_pose": obs["state"]["left_arm"]["ee_pose"],
                    },
                }
                self.assertEqual(env.take_action([joint_act])["step_counts"], [1])
                self.assertEqual(env.take_action([ee_act])["step_counts"], [2])
                with self.assertRaises(SandboxError) as err:
                    env.take_action([conflict_act])
                self.assertIs(err.exception.code, ErrorCode.INVALID_ACTION)
                self.assertEqual(env.step_counts, [2])
            provider.finish()
            provider.reset(seeds=[1])
            with link_session(env=provider) as link, \
                 patch.object(link, "take_action", wraps=link.take_action) as step:
                self.assertEqual(run_episode(link, "demo_policy"), [4])
                for call in step.call_args_list:
                    sent = call.args[0][0]
                    self.assertEqual(list(sent["left_arm"]), ["joint_state"])
                    self.assertEqual(list(sent["right_arm"]), ["joint_state"])

    def test_local_jpeg_frames_reach_model_in_rgb_with_current_ids(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=3, image_encoding="jpeg")
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                policy = PolicyManager(Model, {}, env).policy
                for ids in ([0, 1, 2], [2, 0]):
                    frames = env.get_obs(env_ids=ids)["observations"]
                    policy.update_obs(frames, ids)
                color = policy.obs_buffer[2]["vision"]["cam_head"]["color"]
                self.assertIsInstance(color, np.ndarray)
                self.assertEqual((color.dtype, color.shape), (np.uint8, (24, 24, 3)))
                self.assertGreater(color[8, 2, 0], 150)
                self.assertLess(color[8, 2, 2], 20)
                self.assertEqual(list(policy.obs_buffer), [2, 0])
                self.assertEqual(len(policy.get_action([2, 0])), 2)

    def test_examiner_rejects_wrong_robot_before_reset_and_releases_session(self):
        args = Mock(benchmark="RoboTwin", task="align_blocks", robot="typo", depth=False,
                    num_envs=1, max_steps=3, mode="sim", seed=0)
        with DemoSourceRobotEnv() as env, patch("XPolicyLab.evaluation.examiner.connect_rpc") as rpc:
            rpc.return_value.__enter__.return_value = env
            with patch.object(env, "_build_task_spec", wraps=env._build_task_spec) as build_spec:
                spec = env._build_task_spec("align_blocks", "aloha_agilex")
                spec["bench_name"] = args.benchmark
                build_spec.return_value = spec
                with patch.object(env, "reset", wraps=env.reset) as reset:
                    with self.assertRaisesRegex(ValueError, "typo.*aloha_agilex"):
                        examine("unused", "unused", args)
                    reset.assert_not_called()
                self.assertIsNone(env.health()["active_session_id"])

    def test_environment_owns_runtime_fields(self):
        config = yaml.safe_load((ROOT / "policy/demo_policy/deploy.yml").read_text())
        self.assertEqual(set(config), {"policy_name", "ckpt_name", "action_horizon"})
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="cover_blocks", num_envs=2)
            reset = provider.reset(seeds=[9, 12])
            with link_session(env=provider) as link:
                private = EnvManager(link)
                self.assertNotIn("seed", private.model_metadata())
                self.assertNotIn("seeds", private.model_metadata())
                self.assertNotIn("action_type", private.model_metadata())
                env = EnvManager(link, seeds=reset["seeds"])
                policy = PolicyManager(Model, config, env).policy
                cfg = policy.model_cfg
                self.assertEqual((cfg["bench_name"], cfg["task_name"]), ("MockRobot", "cover_blocks"))
                self.assertNotIn("action_type", cfg)
                self.assertEqual(cfg["env_cfg_type"], "arx_x5")
                self.assertEqual((cfg["seed"], cfg["seeds"], cfg["num_envs"]), (9, [9, 12], 2))
                self.assertEqual(policy.action_dim, 14)
                self.assertEqual((policy.env_cfg_type, policy.batch_size), ("arx_x5", 2))
                self.assertEqual(policy.action_spec, env.action_spec)
                self.assertEqual(policy.robot_action_dim_info, {"arm_dim": [6, 6], "ee_dim": [1, 1]})
                self.assertFalse(hasattr(env, "take_action_batch"))
                for key in ("bench_name", "task_name", "env_cfg_type", "seed", "num_envs", "gpu_id"):
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                        PolicyManager(Model, {**config, key: None}, private)
                with patch.object(Model, "max_num_envs", 1), self.assertRaisesRegex(ValueError, "at most 1"):
                    PolicyManager(Model, config, env)

    def test_description_widths_do_not_count_physical_fingers(self):
        robot = {"parts": {"arm": {"joint_dim": 7},
                           "ee": {"control_dim": 1, "joint_names": ["finger1", "finger2"]}}}
        self.assertEqual(get_robot_action_dim_info(robot), {"arm_dim": [7], "ee_dim": [1]})
        del robot["parts"]["ee"]["control_dim"]
        with self.assertRaisesRegex(ValueError, "control_dim"):
            get_robot_action_dim_info(robot)

    def test_mid_chunk_completion_preserves_ids_and_history(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks", num_envs=3, max_steps=3)
            provider.reset()
            with link_session(env=provider) as link:
                action = hold_action(link.initial_obs()[1], link.action_spec)
                link.take_action([action], env_ids=[1])
                link.take_action([action], env_ids=[1])
                with patch.object(link, "take_action", wraps=link.take_action) as step, \
                     patch.object(link, "get_obs", wraps=link.get_obs) as read:
                    self.assertEqual(run_episode(link, "demo_policy"), [3, 3, 3])
                    self.assertTrue(link.is_done)
                    for call in (step, read):
                        self.assertEqual([c.kwargs["env_ids"] for c in call.call_args_list],
                                         [[0, 1, 2], [0, 2], [0, 2]])

    def test_invalid_action_rejected_by_environment(self):
        with DemoSourceRobotEnv() as provider:
            provider.create_session(tasks="align_blocks")
            provider.reset()
            with link_session(env=provider) as link:
                env = EnvManager(link)
                model = PolicyManager(Model, {}, env).policy
                with patch.object(model, "get_action", return_value=[[{}]]):
                    with self.assertRaises(SandboxError):
                        deploy.eval_one_episode(env, model)
                self.assertEqual(link.step_counts, [0])

    def test_null_checkpoint_preserves_deployment_default(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "deploy.yml"
            config.write_text("policy_name: demo_policy\nckpt_name: pretrained\n")
            for ckpt in (None, "", " ", "null", " NULL "):
                self.assertEqual(load_config(config, "demo_policy", ckpt)["ckpt_name"], "pretrained")
            self.assertEqual(load_config(config, "demo_policy", "best")["ckpt_name"], "best")

    def test_runner_rejects_legacy_action_override(self):
        with self.assertRaises(TypeError):
            PolicyRunner("demo_policy", action_type="ee")
        result = subprocess.run(
            [sys.executable, "-m", "XPolicyLab.evaluation.runner", "--policy", "demo_policy",
             "--action-type", "ee"], input="", text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unrecognized arguments", result.stderr)

    def test_reuse_model_reset_and_seed_visibility(self):
        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        with DemoSourceRobotEnv() as env:
            env.create_session(tasks="align_blocks", num_envs=2, max_steps=2)
            for i, seeds in enumerate(([10, 11], [12, 13], None)):
                env.reset(seeds=seeds)
                with link_session(env=env) as link:
                    self.assertEqual(runner.run(link, seeds=seeds), [2, 2])
                if i == 0:
                    model = runner.manager.policy
                    model.reset = Mock(wraps=model.reset)
                self.assertIs(model, runner.manager.policy)
                self.assertEqual(model.model_cfg.get("seeds"), seeds)
                self.assertEqual(model.model_cfg.get("seed"), seeds[0] if seeds else None)
                env.finish()
            self.assertEqual(model.reset.call_count, 2)
        with DemoSourceRobotEnv() as other:
            other.create_session(tasks="cover_blocks", num_envs=2)
            other.reset()
            with link_session(env=other) as link, self.assertRaisesRegex(ValueError, "task_name"):
                runner.run(link)
            self.assertEqual(other.get_obs()["step_counts"], [0, 0])

    def test_policy_timeout_revokes_grant_and_releases_worker_and_session(self):
        for rounds in (1, 2):
            with self.subTest(rounds=rounds), tempfile.TemporaryDirectory() as folder:
                pid_file = Path(folder) / "pid"
                script = ("import os,sys,time; from pathlib import Path; "
                          "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)")
                args = SimpleNamespace(mode="debug", task="align_blocks", robot="arx_x5",
                                       num_envs=1, max_steps=1, seed=0,
                                       episodes=rounds, timeout_s=1.0, command=[sys.executable, "-c", script, str(pid_file)])
                grant = SessionAuth("unused", "unused", "grant", 9999999999)
                with DemoSourceRobotEnv() as env, \
                     patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
                     patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
                     patch("XPolicyLab.evaluation.examiner.revoke_token") as revoke, \
                     patch.object(env, "finish", wraps=env.finish) as finish:
                    with self.assertRaisesRegex(TimeoutError, "round 1"):
                        examine("unused", "unused", args)
                    revoke.assert_called_once_with(env, grant.grant_id)
                    finish.assert_not_called()
                    self.assertIsNone(env.health()["active_session_id"])
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int(pid_file.read_text()), 0)

    def test_each_round_gets_fresh_seeds_and_a_separate_grant(self):
        args = SimpleNamespace(mode="debug", task="align_blocks", robot="arx_x5",
                               num_envs=2, max_steps=1, seed=7,
                               episodes=3, timeout_s=20, command=["unused"])
        grants = [SessionAuth("unused", "unused", str(i), 9999999999) for i in range(3)]
        runner = PolicyRunner("demo_policy")
        self.addCleanup(runner.close)
        requests = []

        def drive(payload, number):
            self.assertEqual(revoke.call_count, number - 1)
            requests.append((payload["grant_id"], payload["seeds"]))
            with link_session(env=env) as link:
                runner.run(link, seeds=payload["seeds"])

        with DemoSourceRobotEnv() as env, \
             patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
             patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(drive)) as worker, \
             patch("XPolicyLab.evaluation.examiner.issue_token", side_effect=grants), \
             patch("XPolicyLab.evaluation.examiner.revoke_token") as revoke:
            examine("unused", "unused", args)
            worker.assert_called_once_with(args.command, 3, 20, stop=None)
            self.assertEqual(requests, [("0", [7, 8]), ("1", [9, 10]), ("2", [11, 12])])
            self.assertEqual([c.args[1] for c in revoke.call_args_list], ["0", "1", "2"])
            self.assertIsNone(env.health()["active_session_id"])

    def test_robodojo_replays_distinct_layouts_from_one_seed_group(self):
        args = SimpleNamespace(mode="sim", benchmark="RoboDojo", task="stack_bowls", robot="arx_x5",
                               num_envs=2, max_steps=3, seed=7, episodes=2, timeout_s=20, command=["unused"])
        rpc = Mock()
        rpc.capabilities.return_value = {"max_slots": 10}
        spec = {"env_cfg_type": args.robot, "task_name": args.task, "bench_name": args.benchmark}
        rpc.create_session.return_value = {"task_specs": [spec] * 2, "num_envs": 2}
        rpc.close_session.return_value = {"ok": True}
        rpc.reset.return_value = {"seeds": [7, 7], "max_steps_per_env": [3, 3]}
        rpc.finish.return_value = {"scores": [0.5, 1.0], "goal_success": [False, True],
                                   "dones": [True, True], "step_counts": [3, 3], "summary": {}}
        grant = SessionAuth("unused", "unused", "grant", 9999999999)
        with patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(rpc)), \
             patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(Mock())), \
             patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
             patch("XPolicyLab.evaluation.examiner.revoke_token"):
            examine("unused", "unused", args)
        self.assertEqual([c.kwargs for c in rpc.reset.call_args_list], [
            {"seeds": [7, 7], "layout_ids": [0, 1]},
            {"seeds": [7, 7], "layout_ids": [2, 3]},
        ])
        self.assertEqual(rpc.finish.call_count, 2)
        rpc.close_session.assert_called_once()

    def test_robotwin_accepts_canonical_robot_name_and_uses_episode_seeds(self):
        args = SimpleNamespace(mode="sim", benchmark="RoboTwin", task="align_blocks", robot="ARX-X5",
                               num_envs=1, max_steps=1, seed=7, episodes=2, timeout_s=20, command=["unused"])
        grant = SessionAuth("unused", "unused", "grant", 9999999999)
        def drive(payload, number):
            with link_session(env=env) as link:
                run_episode(link, "demo_policy", seeds=payload["seeds"])

        with DemoSourceRobotEnv() as env, \
             patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
             patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(drive)), \
             patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
             patch("XPolicyLab.evaluation.examiner.revoke_token"), \
             patch.object(env, "reset", wraps=env.reset) as reset, \
             patch.object(env, "_build_task_spec", return_value={
                 **env._build_task_spec("align_blocks", "arx_x5"), "bench_name": args.benchmark}):
            examine("unused", "unused", args)
            self.assertEqual([c.kwargs for c in reset.call_args_list], [{"seeds": [800000]}, {"seeds": [800001]}])

    def test_debug_robot_aliases_produce_canonical_specs(self):
        for alias, robot in (("ARX-X5", "arx_x5"), ("ARX_X5", "arx_x5"), ("Aloha-Agilex", "aloha_agilex")):
            args = SimpleNamespace(mode="debug", benchmark="RoboTwin")
            with self.subTest(alias=alias), make_environment(args) as env:
                session = env.create_session(tasks="beat_block_hammer", env_cfg_type=alias)
                self.assertEqual(session["task_specs"][0]["env_cfg_type"], robot)

    def test_examiner_rejects_incomplete_or_malformed_finish(self):
        args = SimpleNamespace(mode="debug", benchmark="MockRobot", task="align_blocks", robot="arx_x5",
                               num_envs=2, max_steps=3, seed=7, episodes=1, timeout_s=10, command=["unused"])
        grant = SessionAuth("unused", "unused", "grant", 9999999999)
        valid = {"dones": [True, True], "goal_success": [True, True],
                 "step_counts": [3, 3], "scores": [1.0, 1.0]}
        for bad in (None, {"scores": [1.0]}, {"scores": [0, float("nan")]},
                    {"step_counts": [0, 3]}, {"step_counts": [2, 3]}, {"step_counts": [4, 3]},
                    {"dones": [True, False]}, {"scores": [True, 0.0]},
                    {"summary": {"invalid_env_ids": [0]}}, {"summary": {"valid_count": 1}}):
            with self.subTest(bad=bad), DemoSourceRobotEnv() as env, \
                 patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(env)), \
                 patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(Mock())), \
                 patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
                 patch("XPolicyLab.evaluation.examiner.revoke_token") as revoke:
                # The unmodified provider returns zero steps for a worker that exits immediately.
                if bad is not None:
                    env.finish = Mock(return_value={**valid, **bad})
                with self.assertRaisesRegex(RuntimeError, "Invalid evaluation"):
                    examine("unused", "unused", args)
                revoke.assert_called_once()
                self.assertIsNone(env.health()["active_session_id"])

    def test_robodojo_missing_layout_is_not_retried_as_instability(self):
        args = SimpleNamespace(mode="sim", benchmark="RoboDojo", task="align_blocks", robot="arx_x5",
                               num_envs=2, max_steps=2, seed=7, episodes=1, timeout_s=10, command=["unused"])
        missing = SandboxError(ErrorCode.RESET_FAILED, "missing layout", details={"layout_id": 3})
        unstable = SandboxError(ErrorCode.RESET_FAILED, "unstable", details={"unstable_envs": [0, 1]})
        with DemoSourceRobotEnv() as env, \
             patch.object(env, "reset", side_effect=[unstable, missing]) as reset, \
             patch.object(env, "_build_task_spec", return_value={
                 **env._build_task_spec(args.task, args.robot), "bench_name": args.benchmark}), \
             patch.object(examiner, "connect_rpc", return_value=nullcontext(env)), \
             patch.object(examiner, "policy_worker", return_value=nullcontext(Mock())), \
             patch.object(examiner, "issue_token") as issue:
            with self.assertRaisesRegex(SandboxError, "missing layout"):
                examine("unused", "unused", args)
            self.assertEqual(reset.call_count, 2)
            issue.assert_not_called()
            self.assertIsNone(env.health()["active_session_id"])

    def test_robodojo_refills_only_invalid_slots_and_excludes_padding(self):
        layouts, active, targets = [], [], []

        class UnstableEnv(DemoSourceRobotEnv):
            def evaluation_limits(self, task, robot, seed):
                return 2, 5

            def num_envs_limit(self, task, robot):
                return 2

            def _build_task_spec(self, task_name, env_cfg_type=None):
                spec = super()._build_task_spec("align_blocks", env_cfg_type)
                return {**spec, "bench_name": "RoboDojo", "task_name": task_name}

            def _make_obs(self, idx):
                obs = super()._make_obs(idx)
                for arm in ("left_arm", "right_arm"):
                    del obs["state"][arm]["joint_state"]
                return obs

            def _on_reset(self, session_id, params):
                ids = params["layout_ids"]
                layouts.append(ids)
                if ids == [0, 1]:
                    raise SandboxError(ErrorCode.RESET_FAILED, "unstable", details={"unstable_envs": [0, 1]})
                res = super()._on_reset(session_id, params)
                self.invalid = [i for i, layout in enumerate(ids) if layout in (2, None)]
                self._dones = [i in self.invalid for i in range(2)]
                return {**res, "dones": self._dones}

            def _on_take_action(self, session_id, actions, *, batch_id=None, env_ids=None):
                active.append(env_ids)
                targets.extend(list(a[arm]) for a in actions for arm in ("left_arm", "right_arm"))
                return super()._on_take_action(session_id, actions, batch_id=batch_id, env_ids=env_ids)

            def _on_finish(self, session_id, *, batch_id=None):
                result = super()._on_finish(session_id, batch_id=batch_id)
                result["summary"]["invalid_env_ids"] = self.invalid
                return result

        # Exercise real grants, reset snapshots and the variable-length worker
        # protocol. Only the physics provider is replaced.
        argv = ["examiner", "--mode", "sim", "--benchmark", "RoboDojo", "--task", "align_blocks_random",
                "--robot", "arx_x5", "--num-envs", "6", "--max-steps", "2", "--seed", "7",
                "--timeout-s", "15", "--command", sys.executable, "-B", "-m", "XPolicyLab.evaluation.runner",
                "--policy", "demo_policy"]
        with patch.object(sys, "argv", argv), patch.object(examiner, "make_environment", return_value=UnstableEnv()), \
             patch.object(examiner, "revoke_token", wraps=examiner.revoke_token) as revoke, \
             patch("builtins.print") as report:
            examiner.main()
            self.assertEqual(layouts, [[0, 1], [2, 3], [4, None]])
            self.assertEqual(active, [[1], [1], [0], [0]])
            self.assertEqual(targets, [["ee_pose"]] * 8)
            self.assertEqual(revoke.call_count, 2)
            self.assertIn("2 trials, mean score=1.000000", str(report.call_args_list))

    def test_twin_continues_after_actual_accepted_seed(self):
        args = SimpleNamespace(mode="sim", benchmark="RoboTwin", task="beat_block_hammer", robot="arx_x5",
                               num_envs=1, max_steps=3, seed=0, episodes=2, timeout_s=10, command=["unused"])
        rpc, run = Mock(), Mock()
        rpc.capabilities.return_value = {"max_slots": 1}
        spec = {"env_cfg_type": args.robot, "task_name": args.task, "bench_name": args.benchmark}
        rpc.create_session.return_value = {"num_envs": 1, "task_specs": [spec]}
        rpc.close_session.return_value = {"ok": True}
        rpc.reset.side_effect = [{"seeds": [i], "max_steps_per_env": [3]} for i in (100002, 100006)]
        rpc.finish.return_value = {"dones": [True], "goal_success": [True],
                                   "scores": [1.0], "step_counts": [3]}
        grant = SessionAuth("unused", "unused", "grant", 9999999999)
        with patch("XPolicyLab.evaluation.examiner.connect_rpc", return_value=nullcontext(rpc)), \
             patch("XPolicyLab.evaluation.examiner.policy_worker", return_value=nullcontext(run)), \
             patch("XPolicyLab.evaluation.examiner.issue_token", return_value=grant), \
             patch("XPolicyLab.evaluation.examiner.revoke_token"):
            examine("unused", "unused", args)
        self.assertFalse(rpc.create_session.call_args.kwargs["terminate_on_success"])
        self.assertEqual([c.kwargs["seeds"] for c in rpc.reset.call_args_list], [[100000], [100003]])
        self.assertEqual([c.args[0]["seeds"] for c in run.call_args_list], [[100002], [100006]])

    def launch(self, n, *, encoded=False, examiner="current", path=None, episodes=1, checkpoint="demo"):
        paths = [str(Path(sys.executable).parent), os.environ["PATH"]]
        if path:
            paths.insert(0, str(path))
        child_env = dict(os.environ, EVAL_ENV_TYPE="debug", EVAL_MAX_STEPS="3", NUM_ENVS=str(n),
                         DEBUG_OBS_ENCODED=str(int(encoded)), PATH=os.pathsep.join(paths),
                         EVAL_EPISODES=str(episodes), EVAL_TIMEOUT_S="15")
        return subprocess.run(
            ["bash", str(ROOT / "policy/demo_policy/eval.sh"), "RoboDojo", "stack_bowls",
             checkpoint, "arx_x5", "7", "0", "0", "current", examiner],
            env=child_env, text=True, capture_output=True, timeout=30,
        )

    def test_split_process_debug_launcher(self):
        for n, encoded in ((1, False), (3, True)):
            with self.subTest(n=n, encoded=encoded):
                result = self.launch(n, encoded=encoded)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Control steps by slot: {[3] * n}", result.stdout)
                self.assertIn("image_encoding=" + ("jpeg" if encoded else "raw"), result.stdout)
                self.assertIn(f"Scores: {[1.0] * n}", result.stdout)
                self.assertIn("[MAIN] eval finished", result.stdout)

    def test_debug_respects_provider_capacity(self):
        result = self.launch(9)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("max_slots=8", result.stderr)
        self.assertNotIn("[POLICY]", result.stdout)

    def test_multiple_resets_over_rpc(self):
        result = self.launch(2, encoded=True, episodes=3, checkpoint="null")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("Control steps by slot: [3, 3]"), 3)
        self.assertEqual(result.stdout.count("Scores: [1.0, 1.0]"), 3)
        self.assertIn("3 rounds, 6 trials, mean score=1.000000", result.stdout)

    def test_current_policy_python_survives_examiner_activation(self):
        # Exercise a mixed launch without requiring a real Conda install.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("caller", "examiner"):
                binary = base / name / "bin/python"
                binary.parent.mkdir(parents=True)
                binary.write_text(f'#!/bin/bash\necho "{name} $2" >> "{base}/log"\nexec "{sys.executable}" "$@"\n')
                binary.chmod(0o755)
            conda = base / "caller/bin/conda"
            conda.write_text(f'#!/bin/bash\necho "{base}"\n')
            conda.chmod(0o755)
            hook = base / "etc/profile.d/conda.sh"
            hook.parent.mkdir(parents=True)
            hook.write_text(f'conda() {{ export CONDA_PREFIX="{base}/$2"; export PATH="$CONDA_PREFIX/bin:$PATH"; }}\n')
            result = self.launch(1, examiner="examiner", path=conda.parent)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((base / "log").read_text().splitlines(), [
                "examiner XPolicyLab.evaluation.examiner", "caller XPolicyLab.evaluation.runner",
            ])
