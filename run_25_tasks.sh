#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/autodl-tmp/workspace/ULA"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/external/pi05/.venv/bin/python}"
CAL="results/p1_compiled_cup_rand50_20261122_v1/calibration_used.json"

ALL_TASKS=(
  adjust_bottle
  beat_block_hammer
  blocks_ranking_rgb
  blocks_ranking_size
  click_bell
  dump_bin_bigbin
  grab_roller
  handover_mic
  move_can_pot
  move_pillbottle_pad
  move_stapler_pad
  open_laptop
  place_bread_basket
  place_burger_fries
  place_container_plate
  place_empty_cup
  place_object_scale
  place_object_stand
  place_phone_stand
  place_shoe
  rotate_qrcode
  stack_blocks_two
  stack_blocks_three
  stamp_seal
  turn_switch
)

usage() {
  cat << EOF
用法:
  ./run_25_tasks.sh --list
  ./run_25_tasks.sh <task_name> [demo_clean|demo_randomized] [episodes] [seed] [output_dir]
  ./run_25_tasks.sh all         [demo_clean|demo_randomized] [episodes] [seed]

示例:
  ./run_25_tasks.sh stamp_seal demo_randomized 10 0
  ./run_25_tasks.sh place_shoe demo_clean 100 0
  nohup ./run_25_tasks.sh stack_blocks_three demo_clean 100 0 > /tmp/stack_blocks_three.log 2>&1 < /dev/null &
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage; exit 0
fi
if [[ "$1" == "--list" ]]; then
  printf "%s\n" "${ALL_TASKS[@]}"; exit 0
fi

run_one() {
  local TASK="$1"
  local CFG="${2:-demo_clean}"
  local EPS="${3:-10}"
  local SEED="${4:-0}"
  local OUT="${5:-results/eval_${TASK}_${CFG}_ep${EPS}_s${SEED}}"
  local RULE=""
  local EXTRA=""
  case "$TASK" in
    adjust_bottle) RULE="rule_snapshots/adjust_bottle/adjust_bottle_rgbd_left_v1.yaml"; EXTRA="--allow-missing-geometry" ;;
    beat_block_hammer) RULE="rule_snapshots/beat_block_hammer/beat_block_hammer_rgbd_left_v1.yaml"; EXTRA="" ;;
    blocks_ranking_rgb) RULE="rule_snapshots/blocks_ranking_rgb/blocks_ranking_rgb_rgbd_left_v1.yaml"; EXTRA="" ;;
    blocks_ranking_size) RULE="rule_snapshots/blocks_ranking_size/blocks_ranking_size_rgbd_left_v1.yaml"; EXTRA="" ;;
    click_bell) RULE="rule_snapshots/click_bell/click_bell_rgbd_left_v1.yaml"; EXTRA="--allow-missing-geometry" ;;
    dump_bin_bigbin) RULE="rule_snapshots/dump_bin_bigbin/dump_bin_bigbin_rgbd_v1.yaml"; EXTRA="" ;;
    grab_roller) RULE="rule_snapshots/grab_roller/grab_roller_rgbd_left_v1.yaml"; EXTRA="--allow-missing-geometry" ;;
    handover_mic) RULE="rule_snapshots/handover_mic/handover_mic_rgbd_left_v1.yaml"; EXTRA="" ;;
    move_can_pot) RULE="rule_snapshots/move_can_pot/move_can_pot_rgbd_right_v2.yaml"; EXTRA="" ;;
    move_pillbottle_pad) RULE="rule_snapshots/move_pillbottle_pad/move_pillbottle_pad_rgbd_v1.yaml"; EXTRA="" ;;
    move_stapler_pad) RULE="rule_snapshots/move_stapler_pad/move_stapler_pad_rgbd_left_v1.yaml"; EXTRA="" ;;
    open_laptop) RULE="rule_snapshots/open_laptop/open_laptop_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_bread_basket) RULE="rule_snapshots/place_bread_basket/place_bread_basket_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_burger_fries) RULE="rule_snapshots/place_burger_fries/place_burger_fries_rgbd_dual_v1.yaml"; EXTRA="" ;;
    place_container_plate) RULE="rule_snapshots/place_container_plate/place_container_plate_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_empty_cup) RULE="rule_snapshots/place_empty_cup/place_empty_cup_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_object_scale) RULE="rule_snapshots/place_object_scale/place_object_scale_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_object_stand) RULE="rule_snapshots/place_object_stand/place_object_stand_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_phone_stand) RULE="rule_snapshots/place_phone_stand/place_phone_stand_rgbd_left_v1.yaml"; EXTRA="" ;;
    place_shoe) RULE="rule_snapshots/place_shoe/place_shoe_rgbd_v2.yaml"; EXTRA="" ;;
    rotate_qrcode) RULE="rule_snapshots/rotate_qrcode/rotate_qrcode_rgbd_left_v1.yaml"; EXTRA="" ;;
    stack_blocks_two) RULE="rule_snapshots/stack_blocks_two/stack_blocks_two_rgbd_v1.yaml"; EXTRA="" ;;
    stack_blocks_three) RULE="rule_snapshots/stack_blocks_three/stack_blocks_three_rgbd_v1.yaml"; EXTRA="" ;;
    stamp_seal) RULE="rule_snapshots/stamp_seal/stamp_seal_rgbd_v2.yaml"; EXTRA="" ;;
    turn_switch) RULE="rule_snapshots/turn_switch/turn_switch_rgbd_v1.yaml"; EXTRA="" ;;
    *) echo "不支持的任务: $TASK（用 --list 查看全部 25 个任务）" >&2; exit 1 ;;
  esac
  echo "[run_25_tasks] task=$TASK config=$CFG episodes=$EPS seed=$SEED output=$OUT"
  "$PYTHON" -u scripts/run_compiled_rule.py \
    --rule "$RULE" $EXTRA \
    --calibration "$CAL" \
    --task-config "$CFG" \
    --episodes "$EPS" \
    --seed "$SEED" \
    --policy-backend worldla \
    --output "$OUT"
}

if [[ "$1" == "all" ]]; then
  CFG="${2:-demo_clean}"
  EPS="${3:-10}"
  SEED="${4:-0}"
  for t in "${ALL_TASKS[@]}"; do
    run_one "$t" "$CFG" "$EPS" "$SEED"
  done
else
  run_one "$@"
fi
