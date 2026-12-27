# -*- coding: utf-8 -*-
"""阶段 0：Qwen2.5-14B-Instruct BF16 真实推理冒烟测试。

不做工具调用，只验证：权重可加载、BF16 精度生效、GPU 可用、生成稳定，
并记录 token 数与耗时，供后续成本估算。

用法：
    python scripts/smoke_test_model.py [--device-map single|auto]

注意（实测坑）：
    transformers 5.x 默认会在 from_pretrained 时尝试从 HF Hub 拉取 rotary 自定义 kernel；
    本机无法访问 huggingface.co，会导致加载后长时间卡住（GPU 0%）。
    因此必须设 HF_HUB_OFFLINE=1 并传 use_kernels=False。
"""
import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import time
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/home/test1/models/Qwen2.5-14B-Instruct"
OUT_DIR = "/home/test1/rsi_research_agent/results/stage0"

PROMPTS = [
    {
        "id": "p1_instruct",
        "system": "You are a helpful scientific assistant.",
        "user": "用一句话解释什么是模型消融实验（ablation study）。",
        "max_new_tokens": 96,
    },
    {
        "id": "p2_json",
        "system": "You must answer with a single JSON object and nothing else.",
        "user": (
            '给定数据 [["Baseline",0.81],["Genos",0.87],["Fusion",0.84]]，'
            '输出 JSON：{"best_method": <方法名>, "best_score": <数值>, "mean_score": <数值>}'
        ),
        "max_new_tokens": 128,
    },
    {
        "id": "p3_csv_reasoning",
        "system": "You are a research data analysis assistant.",
        "user": (
            "下面是消融实验结果（Method,Seed,Macro-F1）：\n"
            "Baseline,42,0.801\nBaseline,123,0.812\nGenos,42,0.865\nGenos,123,0.871\nFusion,42,0.842\n"
            "请说明哪个方法表现最好，并列出你需要计算的统计量。"
        ),
        "max_new_tokens": 192,
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-map", default="single", choices=["single", "auto"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rec = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": MODEL_PATH,
        "device_map": args.device_map,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "load_seconds": None,
        "dtype": None,
        "runs": [],
    }
    device_map = {"": 0} if args.device_map == "single" else "auto"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map=device_map,
        use_kernels=False,
    )
    model.eval()
    rec["load_seconds"] = round(time.time() - t0, 1)
    rec["dtype"] = str(next(model.parameters()).dtype)
    dev_map = {}
    for _, p in model.named_parameters():
        d = str(p.device)
        dev_map[d] = dev_map.get(d, 0) + 1
    rec["param_devices"] = dev_map

    for spec in PROMPTS:
        msgs = [{"role": "system", "content": spec["system"]},
                {"role": "user", "content": spec["user"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=spec["max_new_tokens"],
                do_sample=False,          # 贪心解码，等价 temperature=0
                pad_token_id=tok.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.time() - t1
        new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        rec["runs"].append({
            "id": spec["id"],
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "completion_tokens": int(new_tokens),
            "seconds": round(dt, 2),
            "tokens_per_sec": round(new_tokens / dt, 2) if dt > 0 else None,
            "output": answer,
        })
        print(f"[{spec['id']}] {new_tokens} tok / {dt:.2f}s ({new_tokens / dt:.1f} tok/s)")
        print(answer[:500])
        print("-" * 60)

    rec["peak_mem_gb"] = {i: round(torch.cuda.max_memory_allocated(i) / 1024 ** 3, 2)
                          for i in range(torch.cuda.device_count())}
    out_path = os.path.join(OUT_DIR, f"smoke_test_{args.device_map}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in rec.items() if k != "runs"}, ensure_ascii=False, indent=2))
    print("SAVED", out_path)


if __name__ == "__main__":
    main()
