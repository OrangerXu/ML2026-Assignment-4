#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""作业四本地自评。执行 python evaluate.py 跑完整的五轮，--trials 2 可快速检查。
提交 solution.py、analysis.py、report.md 和完整评测生成的 result.json。
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

EVALUATOR_VERSION = "2026.4.1"
ASSIGNMENT = "ML2026-Assignment-4"
CODE_FILES = ["solution.py"]
STEPS = 200
PUBLIC_SEEDS = [20260401, 20260402, 20260403, 20260404, 20260405]
PUBLIC_TRIALS = len(PUBLIC_SEEDS)
DEFAULT_PARAMS = {"phi": 0.90, "sigma": 1.8, "tau": 8.0, "attract": 0.15}

FORBIDDEN_LIBS = [
    "sklearn", "scikit-learn", "tensorflow", "torch", "pytorch",
    "keras", "xgboost", "lightgbm", "catboost", "statsmodels",
    "gym", "gymnasium", "stable_baselines3", "sb3", "dopamine", "libsvm", "liblinear",
    "thundersvm", "cuml", "shotgun",
]


def scan_forbidden():
    hits = []
    for name in CODE_FILES:
        tree = ast.parse(Path(name).read_text(encoding="utf-8-sig"), filename=name)
        for node in ast.walk(tree):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                      [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for module in modules:
                if module.split(".")[0] in FORBIDDEN_LIBS:
                    hits.append("{}:{}: {}".format(name, node.lineno, module))
                if module.split(".")[0] in ("evaluate", "env"):
                    hits.append("{}:{}: 不允许导入评测器/环境模块 {}".format(name, node.lineno, module))
    return hits


# ---------------- 环境（在父进程中更新目标位置和奖励） ----------------

def _move(p, action):
    p2 = p + int(action)
    if p2 < 0:
        p2 = 0 + abs(p2) // 2
    if p2 > 99:
        p2 = 99 - (p2 - 99) // 2
    return int(min(max(p2, 0), 99))


class Env:
    """目标 q 动量随机游走 + 对智能体位置的弱吸引；奖励 0.5*exp(-|P-q|/tau)。"""

    def __init__(self, seed, params):
        self.rng = np.random.default_rng(seed)
        self.phi = float(params["phi"])
        self.sigma = float(params["sigma"])
        self.tau = float(params["tau"])
        self.attract = float(params["attract"])
        self.p = int(self.rng.integers(0, 100))
        self.q = int(self.rng.integers(0, 100))
        self.v = float(self.rng.uniform(-3, 3))

    def step(self, action):
        self.p = _move(self.p, action)
        self.v = self.phi * self.v + self.rng.normal(0, self.sigma)
        pull = self.attract * np.tanh((self.p - self.q) / 10.0)
        self.q = int(np.clip(round(self.q + self.v + pull), 0, 99))
        reward = 0.5 * float(np.exp(-abs(self.p - self.q) / self.tau))
        return self.p, reward


# ---------------- 策略子进程（逐行 JSON 协议） ----------------

def check_action(action):
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not -99 <= int(action) <= 99:
        raise ValueError("policy 必须返回 [-99, 99] 内的整数动作")
    return int(action)


class PolicyWorker:
    """本地自评使用子进程通信，超时终止本次自评。"""

    def __init__(self, timeout):
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.daemon = True
        self.timer.start()

    def _exchange(self, obj):
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline(4097)
        except OSError as exc:
            raise RuntimeError("策略进程已退出或超时") from exc
        if not line or len(line) > 4096:
            raise RuntimeError("策略进程超时、异常退出或响应过长")
        response = json.loads(line)
        if "fatal" in response:
            raise RuntimeError(response["fatal"])
        return response

    def reset(self, trial_idx):
        if self._exchange({"cmd": "reset", "trial": trial_idx}) != {"ready": True}:
            raise RuntimeError("策略初始化失败")

    def act(self, state, trajectory):
        reply = self._exchange({"cmd": "step", "state": int(state), "trajectory": trajectory})
        return check_action(reply["action"])

    def close(self):
        self.timer.cancel()
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def _worker_main():
    # 预留 stdout 给评测协议，策略中的 print 仍可在本地终端查看。
    protocol = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, os.getcwd())
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            if msg["cmd"] == "reset":
                seed = 1000 + msg["trial"]
                random.seed(seed)
                np.random.seed(seed)
                from solution import Solution
                sol = Solution()
                reply = {"ready": True}
            elif msg["cmd"] == "step":
                trajectory = [tuple(item) for item in msg["trajectory"]]
                reply = {"action": check_action(sol.policy(msg["state"], trajectory))}
            else:
                return
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:400]
            print(json.dumps({"fatal": error}, ensure_ascii=True), file=protocol, flush=True)
            return
        print(json.dumps(reply), file=protocol, flush=True)


def run_trial(worker, seed, params):
    env = Env(seed, params)
    traj = []
    total = 0.0
    for _ in range(STEPS):
        action = worker.act(env.p, traj)
        p2, reward = env.step(action)
        traj.append((p2, action, reward))
        total += reward
    return total


def main():
    ap = argparse.ArgumentParser(description="Assignment 4 本地评测")
    ap.add_argument("--out", default="result.json", help="结果输出文件")
    ap.add_argument("--student-id", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--trials", type=int, default=PUBLIC_TRIALS,
                    help="公开种子试验数（最多 %d）" % PUBLIC_TRIALS)
    ap.add_argument("--timeout", type=int, default=600, help="总超时秒数")
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker:
        _worker_main()
        return

    for name in CODE_FILES:
        if not Path(name).exists():
            sys.exit("缺少文件: {}（请在仓库根目录运行）".format(name))
    hits = scan_forbidden()
    if hits:
        sys.exit("[禁止] 检测到禁用引用:\n  " + "\n  ".join(hits))

    if not 1 <= args.trials <= PUBLIC_TRIALS or args.timeout <= 0:
        ap.error("--trials 应为 1 至 5，--timeout 须为正整数")
    seeds = PUBLIC_SEEDS[:args.trials]
    code_hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in CODE_FILES}
    print("Running {} public trials (steps={}, params={}) ...".format(
        len(seeds), STEPS, DEFAULT_PARAMS))

    t0 = time.perf_counter()
    worker = PolicyWorker(timeout=args.timeout)
    try:
        totals = []
        for i, seed in enumerate(seeds):
            worker.reset(i)
            total = run_trial(worker, seed, DEFAULT_PARAMS)
            totals.append(round(total, 4))
            print("  trial {} (seed={}): TotalReward = {:.4f}".format(i + 1, seed, total))
    except (RuntimeError, ValueError) as exc:
        sys.exit(f"评测失败（第 {i+1} 轮）: {exc}")
    finally:
        worker.close()
    for name, expected in code_hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            sys.exit("评测中源码发生变化，请重新评测。")
    wall = time.perf_counter() - t0

    mean_reward = sum(totals) / len(totals)
    print("=" * 50)
    print("Mean TotalReward: {:.4f}".format(mean_reward))
    print("Trials: {}".format(totals))
    print("Time:   {:.2f}s".format(wall))
    print("=" * 50)

    result = {
        "assignment": ASSIGNMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "student": {"id": args.student_id, "name": args.name},
        "test_file": {"name": "public_seeds", "steps": STEPS,
                      "rows": int(len(seeds)), "seeds": seeds},
        "metrics": {"mean_total_reward": round(mean_reward, 4)},
        "trial_rewards": totals,
        "prediction_time_s": round(wall, 3),
        "code_sha256": code_hashes,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"结果已写入 {args.out}")
    if len(seeds) < PUBLIC_TRIALS:
        print("这是调试结果。提交前请运行 python evaluate.py 完成全部五轮。")


if __name__ == "__main__":
    main()
