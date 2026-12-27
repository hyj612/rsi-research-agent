# -*- coding: utf-8 -*-
"""阶段 3：受限 Python 沙箱（Agent 唯一的计算工具）。

为什么需要沙箱
--------------
14B 模型直接"心算"均值/标准差不可靠，正确做法是让它写代码算。但代码必须受限：

1. **只读单份输入**：任务 CSV 被复制为沙箱目录下的 `input.csv`，并预载为变量 `df`；
   代码里禁止出现任何文件读写调用，也就无法读到 `data/gt`（Ground Truth 目录）。
2. **禁止逃逸**：禁 import os/sys/subprocess/socket/pathlib 等，禁 eval/exec/__import__。
3. **独立子进程 + 超时**：以 `python -I` 在隔离工作目录执行，默认 30s 上限，
   崩溃/超时只作为观察结果返回，不影响主进程与 GPU。
4. **静态白名单校验**：执行前用正则黑名单检查源码，命中即拒绝并给出原因，
   Agent 会看到拒绝理由并据此改写代码。

这不是安全内核级隔离（没有容器/命名空间），而是"可审计的静态白名单 + 子进程隔离"，
在 EXPERIMENT_PROTOCOL 的威胁模型（模型不会恶意攻击，只需防止误读 GT）下是充分的。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# (正则, 人类可读原因, 检查范围)；命中任意一条即拒绝。
# scope="code"：先剥离字符串字面量再检查，避免注释/提示文本里出现关键词被误伤；
# scope="raw" ：只剥离注释，保留字符串，用于识别试图访问 GT 路径的字符串。
FORBIDDEN_PATTERNS = [
    (r"\bopen\s*\(", "open() 文件读写", "code"),
    (r"\bread_csv\b", "read_csv() 读文件（df 已预载，直接用）", "code"),
    (r"\bread_table\b", "read_table() 读文件", "code"),
    (r"\bread_excel\b", "read_excel() 读文件", "code"),
    (r"\bto_csv\b", "to_csv() 写文件", "code"),
    (r"\bto_pickle\b", "to_pickle() 写文件", "code"),
    (r"\bimport\s+(os|sys|subprocess|socket|shutil|glob|pathlib|requests|urllib|importlib|ctypes|pickle)\b",
     "禁止 import 系统/网络/文件模块", "code"),
    (r"\bfrom\s+(os|sys|subprocess|socket|shutil|glob|pathlib|requests|urllib|importlib|ctypes|pickle)\b",
     "禁止从系统/网络/文件模块导入", "code"),
    (r"\b(__import__|eval|exec|compile|globals|locals|getattr|setattr|vars|input)\s*\(",
     "禁止动态执行/反射调用", "code"),
    (r"data/gt|data\\\\gt|/gt/|\.\./|/home/", "禁止访问 Ground Truth 或项目外路径", "raw"),
]

PRELUDE = '''# -*- coding: utf-8 -*-
# 沙箱预载（由 agent/tools.py 自动注入，不是模型代码）
import math
import statistics
import json
import pandas as pd
import numpy as np

df = pd.read_csv("input.csv")
'''

STDOUT_LIMIT = 2000
STDERR_LIMIT = 800


def check_code(code: str):
    """返回 (ok, reason)。ok=False 时 reason 说明命中的禁止项。"""
    if not isinstance(code, str) or not code.strip():
        return False, "代码为空"
    # 剥离注释；再剥离字符串字面量。两版代码分别用于不同范围的检查。
    no_comment = re.sub(r"#[^\n]*", "", code)
    no_string = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', '""', no_comment)
    for pattern, reason, scope in FORBIDDEN_PATTERNS:
        target = no_comment if scope == "raw" else no_string
        if re.search(pattern, target):
            return False, reason
    return True, None


class PythonSandbox:
    """每个任务实例化一次：准备 input.csv，之后反复执行模型给出的代码。"""

    def __init__(self, workdir: str | Path, task_id: str, timeout: int = 30):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.task_id = task_id
        self.timeout = timeout
        self.n_steps = 0

    def prepare(self, csv_path: str | Path):
        shutil.copyfile(csv_path, self.workdir / "input.csv")
        return self

    def run(self, code: str) -> dict:
        self.n_steps += 1
        ok, reason = check_code(code)
        if not ok:
            return {"ok": False, "blocked": True, "reason": reason,
                    "stdout": "", "stderr": "", "seconds": 0.0}

        script = self.workdir / f"step_{self.n_steps:02d}.py"
        script.write_text(PRELUDE + "\n" + code + "\n", encoding="utf-8")
        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=str(self.workdir),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env={"PATH": "/usr/bin:/bin", "HOME": str(self.workdir),
                     "TMPDIR": str(self.workdir), "PYTHONIOENCODING": "utf-8",
                     "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2"},
            )
            stdout = proc.stdout[-STDOUT_LIMIT:]
            stderr = proc.stderr[-STDERR_LIMIT:]
            return {"ok": proc.returncode == 0, "blocked": False, "reason": None,
                    "stdout": stdout, "stderr": stderr,
                    "seconds": round(time.time() - t0, 2)}
        except subprocess.TimeoutExpired:
            return {"ok": False, "blocked": False, "reason": f"执行超时(>{self.timeout}s)",
                    "stdout": "", "stderr": "", "seconds": self.timeout}
        except Exception as exc:  # 沙箱自身异常也不能拖垮实验
            return {"ok": False, "blocked": False, "reason": f"沙箱异常: {exc}",
                    "stdout": "", "stderr": "", "seconds": round(time.time() - t0, 2)}

    @staticmethod
    def observe(result: dict) -> str:
        """把沙箱结果转成回喂给模型的一段文本。"""
        if result.get("blocked"):
            return (f"代码被拒绝：{result['reason']}。"
                    "请只用已预载的 df、pandas/numpy 和 print，不要读写文件。")
        if result.get("reason"):
            return f"执行失败：{result['reason']}"
        parts = [f"执行{'成功' if result['ok'] else '失败'}（耗时 {result['seconds']}s）"]
        if result["stdout"].strip():
            parts.append("stdout:\n" + result["stdout"].strip())
        if not result["ok"] and result["stderr"].strip():
            parts.append("stderr:\n" + result["stderr"].strip())
        if not result["stdout"].strip() and result["ok"]:
            parts.append("（没有 print 输出，请 print 你需要的中间结果）")
        return "\n".join(parts)
