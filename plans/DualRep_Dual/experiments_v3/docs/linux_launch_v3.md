# Linux 三张 3090 直接运行 DualRep V3

从以前运行 V2 的主仓库启动。使用本机 V2 四个训练机位的原图、标定及首帧点云。V3 单独训练 Joints 和共同预热，保留 V2 结果。无需跨机传文件、安装 FreeTimeGS++ 或重跑 RoMa。

## 启动

先确保包含 V3-C009 的代码已提交并推送到 experiment/DualRep。服务器已有 dualgs 环境时在该环境执行。

```bash
cd /mnt/data0/4DGS_Projects/DuoGS
git switch experiment/DualRep
git pull --ff-only origin experiment/DualRep
python plans/DualRep_Dual/experiments_v3/scripts/run_linux.py --execute
```

建议提前进入 tmux 会话。去掉 `--execute` 可预览，换为 `--prepare-only` 会在固定提交工作区只准备并检查数据。首次执行使用主仓库 `.venv/bin/python`，若 .venv 完全不存在，会将 .venv 软链接到已激活的 Conda 环境。已有 .venv 保持原样。启动器默认固定 HEAD 并打印完整提交号，运行中可切换主仓库分支。

默认使用三张可见物理卡，按打印的 UUID 分配。可追加 `--gpus GPU-… GPU-… GPU-…` 指定顺序。第一张卡依次完成 Joints 和 500 步预热后，三张卡分别运行 A → HS → HST2、H → G → T_psd、S → T2。预热期间其他两张卡空闲是正常现象。此入口显式执行全部八项，不要求跨机准入文件，也不按实测耗时裁剪。原 `run_v3.py --host L --units ... --admission ...` 仍保留硬件准入和预算检查。

## 数据与恢复

默认输入为主仓库 `output/DualRep_Dual/v2/actor4_bass_074_115/shared`，可用 `--v2-shared /实际路径/shared` 指定。需要如下原有文件。

- `source/actor4_bass_v1_074_115/gap2_roma_init/ring4/data/` 中第 74–115 帧的 0、24、30、60 号 PNG、sparse/0 和 roma_init_manifest.json，以及同级 `run/stage1/manifest.json`。
- `prepare/train/v2_inputs.json` 与 `prepare/init_evidence.json`。不使用 V2 重新编码的训练图、旧骨架或预热权重。

校验成功后才发布 V3 的 prepare。原图和点云优先使用本机硬链接，文件系统不支持时由脚本本机复制。两端输入均应保持只读。再次启动会复核原有 V3 输入。查看进度可另开终端执行以下命令。

```bash
cd /mnt/data0/4DGS_Projects/DuoGS/output/DualRep_Dual/v3
nvidia-smi
ls -lt bass074_115/seed_17/joints/logs/
ls -lt bass074_115/seed_17/warmup/logs/
tail -n 2 bass074_115/seed_17/skins/*/stage2/train_log.jsonl
cat status/L_*.json
```

中断后确认旧进程已退出，在主仓库用原命令和相同 GPU 顺序重启。若 HEAD 改变，加 `--revision 原完整提交号`。已完成的父项和分支会校验后复用。出现 failure.json 时保留记录并检查所在组的 logs/ 和检查点，先查明失败原因。训练和结果回传是独立操作，后续统一评分另用 `DualRep_Dual.v3.archive pack-host`。
