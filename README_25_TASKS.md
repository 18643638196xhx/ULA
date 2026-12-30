# ULA 25 任务运行说明

- 工作目录：`/root/autodl-tmp/workspace/ULA`
- 运行环境：`/root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python`（已配置好 RoboTwin、WorldLA、SAM3/GroundingDINO 与全部权重，直接运行即可）
- 统一启动脚本：`./run_25_tasks.sh`

## 快速使用
```bash
cd /root/autodl-tmp/workspace/ULA

# 查看全部 25 个任务名
./run_25_tasks.sh --list

# 运行单个任务：./run_25_tasks.sh <任务名> [demo_clean|demo_randomized] [集数] [起始seed] [输出目录]
./run_25_tasks.sh stamp_seal demo_randomized 10 0
./run_25_tasks.sh place_shoe demo_clean 100 0

# 100 集长评测建议后台运行
nohup ./run_25_tasks.sh stamp_seal demo_randomized 100 0 > /tmp/stamp_seal_rand100.log 2>&1 < /dev/null &

# 顺序批量跑全部 25 个任务（如各 10 集 clean）
nohup ./run_25_tasks.sh all demo_clean 10 0 > /tmp/all25_clean10.log 2>&1 < /dev/null &
```

## 输出结果位置
默认输出到 `results/eval_<任务名>_<配置>_ep<集数>_s<seed>/`，汇总成功率在目录下的 `summary.json` 或 `live_summary.json` 中（若目标输出目录已存在，请先删除或传入第 5 个参数指定新目录）。

## 25 个任务清单与对应规则
| # | 任务名 | 规则文件 | 附加参数 |
| --- | --- | --- | --- |
| 1 | `adjust_bottle` | `rule_snapshots/adjust_bottle/adjust_bottle_rgbd_left_v1.yaml` | `--allow-missing-geometry` |
| 2 | `beat_block_hammer` | `rule_snapshots/beat_block_hammer/beat_block_hammer_rgbd_left_v1.yaml` | `` |
| 3 | `blocks_ranking_rgb` | `rule_snapshots/blocks_ranking_rgb/blocks_ranking_rgb_rgbd_left_v1.yaml` | `` |
| 4 | `blocks_ranking_size` | `rule_snapshots/blocks_ranking_size/blocks_ranking_size_rgbd_left_v1.yaml` | `` |
| 5 | `click_bell` | `rule_snapshots/click_bell/click_bell_rgbd_left_v1.yaml` | `--allow-missing-geometry` |
| 6 | `dump_bin_bigbin` | `rule_snapshots/dump_bin_bigbin/dump_bin_bigbin_rgbd_v1.yaml` | `` |
| 7 | `grab_roller` | `rule_snapshots/grab_roller/grab_roller_rgbd_left_v1.yaml` | `--allow-missing-geometry` |
| 8 | `handover_mic` | `rule_snapshots/handover_mic/handover_mic_rgbd_left_v1.yaml` | `` |
| 9 | `move_can_pot` | `rule_snapshots/move_can_pot/move_can_pot_rgbd_right_v2.yaml` | `` |
| 10 | `move_pillbottle_pad` | `rule_snapshots/move_pillbottle_pad/move_pillbottle_pad_rgbd_v1.yaml` | `` |
| 11 | `move_stapler_pad` | `rule_snapshots/move_stapler_pad/move_stapler_pad_rgbd_left_v1.yaml` | `` |
| 12 | `open_laptop` | `rule_snapshots/open_laptop/open_laptop_rgbd_left_v1.yaml` | `` |
| 13 | `place_bread_basket` | `rule_snapshots/place_bread_basket/place_bread_basket_rgbd_left_v1.yaml` | `` |
| 14 | `place_burger_fries` | `rule_snapshots/place_burger_fries/place_burger_fries_rgbd_dual_v1.yaml` | `` |
| 15 | `place_container_plate` | `rule_snapshots/place_container_plate/place_container_plate_rgbd_left_v1.yaml` | `` |
| 16 | `place_empty_cup` | `rule_snapshots/place_empty_cup/place_empty_cup_rgbd_left_v1.yaml` | `` |
| 17 | `place_object_scale` | `rule_snapshots/place_object_scale/place_object_scale_rgbd_left_v1.yaml` | `` |
| 18 | `place_object_stand` | `rule_snapshots/place_object_stand/place_object_stand_rgbd_left_v1.yaml` | `` |
| 19 | `place_phone_stand` | `rule_snapshots/place_phone_stand/place_phone_stand_rgbd_left_v1.yaml` | `` |
| 20 | `place_shoe` | `rule_snapshots/place_shoe/place_shoe_rgbd_v2.yaml` | `` |
| 21 | `rotate_qrcode` | `rule_snapshots/rotate_qrcode/rotate_qrcode_rgbd_left_v1.yaml` | `` |
| 22 | `stack_blocks_two` | `rule_snapshots/stack_blocks_two/stack_blocks_two_rgbd_v1.yaml` | `` |
| 23 | `stack_blocks_three` | `rule_snapshots/stack_blocks_three/stack_blocks_three_rgbd_v1.yaml` | `` |
| 24 | `stamp_seal` | `rule_snapshots/stamp_seal/stamp_seal_rgbd_v2.yaml` | `` |
| 25 | `turn_switch` | `rule_snapshots/turn_switch/turn_switch_rgbd_v1.yaml` | `` |
