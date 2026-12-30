#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/autodl-tmp/workspace/ULA"
cd "$ROOT"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PY="${PY:-$ROOT/external/pi05/.venv/bin/python}"
TOTAL="${TOTAL:-100}"
CHUNK="${CHUNK:-10}"
STRIDE="${STRIDE:-20}"
OUT_PREFIX="${OUT_PREFIX:-results/eval100}"
FORCE="${FORCE:-0}"

ALL_TASKS=(
  hanging_mug
  lift_pot
  handover_block
  open_microwave
  pick_diverse_bottles
  pick_dual_bottles
  place_a2b_left
  place_a2b_right
  place_bread_skillet
  place_can_basket
  place_cans_plasticbox
  place_dual_shoes
  place_fan
  place_mouse_pad
  place_object_basket
  press_stapler
  put_bottles_dustbin
  put_object_cabinet
  scan_object
  shake_bottle_horizontally
  shake_bottle
  stack_bowls_three
  stack_bowls_two
)

usage() {
  cat << 'EOF'
用法:
  ./run_eval100_chunked.sh --list
  ./run_eval100_chunked.sh --summary [task_name|all]
  ./run_eval100_chunked.sh <task_name|all> [both|demo_clean|demo_randomized]

环境变量（可选）:
  TOTAL=100          每个模式总集数（默认 100）
  CHUNK=10           每个子进程跑的集数，防单卡显存/内存泄漏（默认 10，重任务可设 8）
  STRIDE=20          相邻分片 seed 间隔，防止 UnStableError 跳 seed 重叠（默认 20）
  OUT_PREFIX=results/eval100   输出目录前缀
  FORCE=0            设为 1 强制重跑已完成分片（默认 0 自动断点续跑）

示例:
  ./run_eval100_chunked.sh stack_bowls_three both
  CHUNK=8 ./run_eval100_chunked.sh put_object_cabinet demo_randomized
  nohup ./run_eval100_chunked.sh all both > /tmp/eval100_all.log 2>&1 < /dev/null &
  ./run_eval100_chunked.sh --summary all
EOF
}

get_rule_args() {
  local TASK="$1"
  RULE=""
  EXTRA_ARGS=()
  case "$TASK" in
    hanging_mug)
      RULE="rule_snapshots/hanging_mug/hanging_mug_rgbd_v1.yaml"
      ;;
    lift_pot)
      RULE="rule_snapshots/lift_pot/lift_pot_rgbd_v3.yaml"
      EXTRA_ARGS=(--allow-missing-geometry)
      ;;
    handover_block)
      RULE="rule_snapshots/handover_block/handover_block_rgbd_v3.yaml"
      ;;
    open_microwave)
      RULE="rule_snapshots/open_microwave/open_microwave_rgbd_v2.yaml"
      ;;
    pick_diverse_bottles)
      RULE="rule_snapshots/pick_diverse_bottles/pick_diverse_bottles_rgbd_v1.yaml"
      ;;
    pick_dual_bottles)
      RULE="rule_snapshots/pick_dual_bottles/pick_dual_bottles_rgbd_v1.yaml"
      ;;
    place_a2b_left)
      RULE="rule_snapshots/place_a2b_left/place_a2b_left_rgbd_left_v1.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/place_a2b_left/place_a2b_left_rgbd_right_v1.yaml)
      ;;
    place_a2b_right)
      RULE="rule_snapshots/place_a2b_right/place_a2b_right_rgbd_left_v1.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/place_a2b_right/place_a2b_right_rgbd_right_v1.yaml)
      ;;
    place_bread_skillet)
      RULE="results/demo_primitives_place_bread_skillet_skillet_left_v2/tasks/place_bread_skillet/rule.yaml"
      EXTRA_ARGS=(--right-rule results/demo_primitives_place_bread_skillet_skillet_right_v2/tasks/place_bread_skillet/rule.yaml)
      ;;
    place_can_basket)
      RULE="results/place_can_basket_extraction_v1_MROmeA/left_seed1/final/rule.yaml"
      EXTRA_ARGS=(--right-rule results/place_can_basket_extraction_v1_MROmeA/right/final/rule.yaml)
      ;;
    place_cans_plasticbox)
      RULE="results/demo_primitives_place_cans_plasticbox_v1/tasks/place_cans_plasticbox/rule.yaml"
      ;;
    place_dual_shoes)
      RULE="rule_snapshots/place_dual_shoes/place_dual_shoes_demo_extracted_v2.yaml"
      ;;
    place_fan)
      RULE="rule_snapshots/place_fan/place_fan_rgbd_left_v2.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/place_fan/place_fan_rgbd_right_v2.yaml)
      ;;
    place_mouse_pad)
      RULE="rule_snapshots/place_mouse_pad/place_mouse_pad_rgbd_left_v1.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/place_mouse_pad/place_mouse_pad_rgbd_right_v1.yaml)
      ;;
    place_object_basket)
      RULE="rule_snapshots/place_object_basket/place_object_basket_rgbd_left_v1.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/place_object_basket/place_object_basket_rgbd_right_v1.yaml)
      ;;
    press_stapler)
      RULE="rule_snapshots/press_stapler/press_stapler_demo_left_v1.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/press_stapler/press_stapler_demo_right_v1.yaml)
      ;;
    put_bottles_dustbin)
      RULE="rule_snapshots/put_bottles_dustbin/put_bottles_dustbin_rgbd_v1.yaml"
      ;;
    put_object_cabinet)
      RULE="rule_snapshots/put_object_cabinet/put_object_cabinet_rgbd_v1.yaml"
      ;;
    scan_object)
      RULE="rule_snapshots/scan_object/scan_object_demo_left_v4.yaml"
      EXTRA_ARGS=(--right-rule rule_snapshots/scan_object/scan_object_demo_right_v4.yaml)
      ;;
    shake_bottle_horizontally)
      RULE="rule_snapshots/shake_bottle_horizontally/shake_bottle_horizontally_rgbd_v1.yaml"
      ;;
    shake_bottle)
      RULE="rule_snapshots/shake_bottle/shake_bottle_rgbd_v1.yaml"
      ;;
    stack_bowls_three)
      RULE="rule_snapshots/stack_bowls_three/stack_bowls_three_rgbd_v1.yaml"
      ;;
    stack_bowls_two)
      RULE="rule_snapshots/stack_bowls_two/stack_bowls_two_rgbd_v1.yaml"
      ;;
    *)
      echo "不支持的任务: $TASK（用 --list 查看全部 23 个任务）" >&2
      exit 1
      ;;
  esac
}

chunk_is_done() {
  local OUT_DIR="$1"
  local EXPECTED="$2"
  [[ -d "$OUT_DIR" ]] || return 1
  "$PY" - "$OUT_DIR" "$EXPECTED" << 'PYEOF'
import json, pathlib, sys
d, exp = pathlib.Path(sys.argv[1]), int(sys.argv[2])
for name in ("live_summary.json", "summary.json"):
    p = d / name
    if not p.exists():
        continue
    try:
        j = json.load(open(p))
        rows = j.get("results") or j.get("rows")
        if isinstance(rows, list) and len(rows) >= exp:
            sys.exit(0)
    except Exception:
        pass
sys.exit(1)
PYEOF
}

run_task_cfg() {
  local TASK="$1"
  local CFG="$2"
  get_rule_args "$TASK"

  local REM="$TOTAL"
  local K=0
  while (( REM > 0 )); do
    local N="$CHUNK"
    if (( REM < N )); then
      N="$REM"
    fi
    local SEED=$((K * STRIDE))
    local OUT_DIR="${OUT_PREFIX}_${TASK}_${CFG}_c${K}"

    if [[ "$FORCE" != "1" ]] && chunk_is_done "$OUT_DIR" "$N"; then
      echo "[skip] task=$TASK cfg=$CFG chunk=$K ($N eps already done in $OUT_DIR)"
    else
      if [[ -d "$OUT_DIR" ]]; then
        rm -rf "$OUT_DIR"
      fi
      echo "[run ] gpu=${CUDA_VISIBLE_DEVICES} task=$TASK cfg=$CFG chunk=$K episodes=$N seed=$SEED out=$OUT_DIR"
      if ! "$PY" -u scripts/run_compiled_rule.py \
        --rule "$RULE" "${EXTRA_ARGS[@]}" \
        --policy-backend worldla \
        --task-config "$CFG" \
        --episodes "$N" \
        --seed "$SEED" \
        --output "$OUT_DIR"; then
        echo "[err ] gpu=${CUDA_VISIBLE_DEVICES} task=$TASK cfg=$CFG chunk=$K failed (continuing)" >&2
      fi
    fi

    REM=$((REM - N))
    K=$((K + 1))
  done
}

print_summary() {
  local TARGET_LIST=("$@")
  "$PY" - "$OUT_PREFIX" "${TARGET_LIST[@]}" << 'PYEOF'
import glob, json, pathlib, sys

prefix = sys.argv[1]
tasks = sys.argv[2:]

print()
print("| Task | demo_clean | demo_randomized |")
print("| --- | ---: | ---: |")

tot_c_ok = tot_c_n = tot_r_ok = tot_r_n = 0
for t in tasks:
    cells = []
    for cfg in ("demo_clean", "demo_randomized"):
        ok = n = 0
        for d_str in sorted(glob.glob(f"{prefix}_{t}_{cfg}_c*")):
            d = pathlib.Path(d_str)
            rows = None
            for name in ("live_summary.json", "summary.json"):
                p = d / name
                if not p.exists():
                    continue
                try:
                    j = json.load(open(p))
                    cand = j.get("results") or j.get("rows")
                    if isinstance(cand, list):
                        rows = cand
                        break
                except Exception:
                    pass
            if rows:
                n += len(rows)
                for r in rows:
                    ev = r.get("final_evaluation") or r.get("eval") or {}
                    if (
                        r.get("official_success")
                        or r.get("task_success")
                        or r.get("success")
                        or ev.get("official_success")
                        or ev.get("success")
                    ):
                        ok += 1
        if n > 0:
            cells.append(f"{ok}/{n} ({100.0 * ok / n:.1f}%)")
            if cfg == "demo_clean":
                tot_c_ok += ok; tot_c_n += n
            else:
                tot_r_ok += ok; tot_r_n += n
        else:
            cells.append("-")
    print(f"| `{t}` | {cells[0]} | {cells[1]} |")

c_str = f"**{tot_c_ok}/{tot_c_n} ({100.0 * tot_c_ok / tot_c_n:.1f}%)**" if tot_c_n else "-"
r_str = f"**{tot_r_ok}/{tot_r_n} ({100.0 * tot_r_ok / tot_r_n:.1f}%)**" if tot_r_n else "-"
print(f"| **TOTAL** | {c_str} | {r_str} |")
print()
PYEOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$1" == "--list" ]]; then
  printf "%s\n" "${ALL_TASKS[@]}"
  exit 0
fi

if [[ "$1" == "--summary" ]]; then
  TARGET="${2:-all}"
  if [[ "$TARGET" == "all" ]]; then
    print_summary "${ALL_TASKS[@]}"
  else
    print_summary "$TARGET"
  fi
  exit 0
fi

TARGET="$1"
MODE="${2:-both}"

case "$MODE" in
  both) CFGS=(demo_clean demo_randomized) ;;
  demo_clean|demo_randomized) CFGS=("$MODE") ;;
  *) echo "无效模式: $MODE（可选 both / demo_clean / demo_randomized）" >&2; exit 1 ;;
esac

if [[ "$TARGET" == "all" ]]; then
  RUN_TASKS=("${ALL_TASKS[@]}")
elif [[ "$TARGET" == *,* ]]; then
  IFS=',' read -r -a RUN_TASKS <<< "$TARGET"
else
  RUN_TASKS=("$TARGET")
fi

for T in "${RUN_TASKS[@]}"; do
  for CFG in "${CFGS[@]}"; do
    run_task_cfg "$T" "$CFG"
  done
done

print_summary "${RUN_TASKS[@]}"
