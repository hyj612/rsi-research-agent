# -*- coding: utf-8 -*-
"""阶段 3：本地 Qwen2.5-14B-Instruct（BF16，冻结）推理封装。

设计约束
--------
1. 模型只做前向推理：不训练、不微调、不改权重，`requires_grad=False`、`eval()`。
2. 必须离线：`HF_HUB_OFFLINE=1` + `use_kernels=False`，否则 transformers 5.x 会去
   HuggingFace 拉 rotary kernel（本机不可达）而静默卡死。
3. 贪心解码（do_sample=False），保证同输入同输出，便于复现实验。
4. 每次调用记录 prompt/completion token 与耗时，供成本核算（阶段 5 需要）。
5. 延迟加载：单元测试导入本模块时不应占用 28GB 显存。
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class LocalLLM:
    """对 transformers 生成接口的薄封装，接口与测试用的 FakeLLM 保持一致。"""

    def __init__(self, model_cfg: dict):
        self.cfg = dict(model_cfg)
        self.model = None
        self.tokenizer = None
        self.load_seconds = None
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_seconds = 0.0
        self.n_calls = 0

    # ------------------------------------------------------------------ 加载
    def load(self):
        if self.model is not None:
            return self
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(int(self.cfg.get("seed", 1234)))
        device_map = {"": 0} if self.cfg.get("device_map", "single") == "single" else "auto"
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["path"])
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg["path"],
            dtype=torch.bfloat16,
            device_map=device_map,
            use_kernels=bool(self.cfg.get("use_kernels", False)),
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.load_seconds = round(time.time() - t0, 1)
        return self

    # ------------------------------------------------------------------ 生成
    def chat(self, messages: list, max_new_tokens: int | None = None) -> dict:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}]"""
        import torch

        self.load()
        n_new = int(max_new_tokens or self.cfg.get("max_new_tokens", 512))
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=n_new,
                do_sample=bool(self.cfg.get("do_sample", False)),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.time() - t0

        completion_tokens = int(out.shape[1]) - prompt_tokens
        answer = self.tokenizer.decode(
            out[0][prompt_tokens:], skip_special_tokens=True
        )
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_seconds += dt
        self.n_calls += 1
        return {
            "text": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "seconds": round(dt, 2),
            # 达到上限说明很可能被截断，runner 会据此标记为可疑输出
            "truncated": completion_tokens >= n_new,
        }

    # ------------------------------------------------------------------ 统计
    def usage(self) -> dict:
        return {
            "model_calls": self.n_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "generation_seconds": round(self.total_seconds, 2),
            "load_seconds": self.load_seconds,
        }
