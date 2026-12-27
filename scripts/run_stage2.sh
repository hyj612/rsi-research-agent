#!/bin/bash
# 阶段 2 一键执行：Evaluator 单元测试 + 真实数据端到端抽查
set -u
PY=/home/test1/.conda/envs/rsi_agent/bin/python
cd /home/test1/rsi_research_agent || exit 1

echo "===== [1/2] evaluator unit tests ====="
"$PY" -m unittest evaluator.tests.test_evaluator -v 2>&1 | tail -30
rc=${PIPESTATUS[0]}
echo
echo "===== [2/2] 真实任务抽查（GT 标准答案 -> 应 100 分）====="
"$PY" - <<'PY'
import json, glob
from evaluator.evaluator import evaluate, load_json
files = sorted(glob.glob('data/gt/opt/*.json'))[:3]
for gt_path in files:
    gt = load_json(gt_path)
    task_path = gt_path.replace('/gt/', '/tasks/')
    task = load_json(task_path)
    ans = dict(gt['expected'])
    if gt['meta']['data_status'] == 'ok':
        ans['evidence'] = {'dup_removed': gt['meta']['dup_removed'],
                           'missing_skipped': gt['meta']['missing_skipped']}
    rec = evaluate(ans, task, gt)
    print(f"{rec['task_id']:<12} {rec['task_type']:<18} score={rec['score']:<7} "
          f"num_acc={rec['numeric_accuracy']} json={rec['json_compliance']}")
    # 故意把最优方法改错，确认分数下降
    if 'best_method' in ans and ans['best_method']:
        bad = dict(ans); bad['best_method'] = 'WRONG'
        r2 = evaluate(bad, task, gt)
        print(f"{'  -> 改错最优方法':<20} score={r2['score']:<7} errors={[e['type'] for e in r2['errors']]}")
PY
exit $rc
