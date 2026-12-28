# V2-D010 · 独立执行与原地续训调度

## 目标与边界

本轮没有开启后续长训。新脚本 [d010_dispatch.py](../scripts/d010_dispatch.py) 是一个薄的、显式的本机串行调度器，不替代训练器、不改变 loss/数值计算、不创建后台服务。它消费已审核、包含新恢复协议的固定独立 worktree。原来的 `v2_queue.py` 仍可读取旧队列，其 `exclusive/resource_guard/atomic/fingerprint` 复用在新工具中；不能将旧 queue 的新目录式恢复混为本工具的原地继续。Windows 旧 watch 的 `-auto/attempt_*/out` 会新建训练目录，不是本轮推荐流程。Linux 旧 `linux_binding.py` 是 Actor4 专用设备流程，不作为新通用调度依赖。

| 需求 | 入口 | 说明 |
|---|---|---|
| 独立准备 | `v2.py actor4-prepare` / `audit` | 手工提供数据、分割、初始化，不自动调度 |
| 独立训练 | `v2.py train / motion-train / binding-warmup / binding-field / binding-train` | 每项单独执行，显式输入和父项；完成预热后可注册多个独立子项 |
| 原地继续 | 同一原生训练命令 + `--resume-in-place` | 使用同一目录、同一输入与原有配置；普通续训与消融分叉不是一件事 |
| 独立评分 | `actor4_eval.py score` | 只读已有模型、已声明机位和末步；缺模型就失败 |
| 独立汇总 | `actor4_eval.py report` | 只读显式传入的原始评分包；不触发评分或训练 |
| CPU 检查 | `python -B -m unittest ...` | 只选审核过的测试类/模块；新调度工具在 test/summary 子进程清空 CUDA_VISIBLE_DEVICES |

新调度器只支持 V2 新恢复协议，以及上述 Actor4 评分/报告入口。旧实验保持原样；它不迁移历史签名，不收养已有的未知输出。其他 scorer 使用其自己的明确入口（本轮 `d010_results.py verify` 就是完全独立的 CPU 操作）。Motion/Skins 的恢复细节与实测覆盖在独立恢复记录中；调度测试不能证明 CUDA 训练数值等价。

## 下一次正式运行时如何冻结工作环境

下面只是用法，未执行正式 worktree 创建或提交。先审核并提交本轮必要的训练恢复和调度改动。按根 AGENTS.md，`DualRep_Dual/tests/` 及实验输出留在本机，并由 .gitignore 忽略；不要将测试目录强制加入版本库。冻结 worktree 可能没有本机测试模块。需要验证时，在主仓对应正确源码版本上运行本地测试（明确记录所验证的源码版本），或使用冻结 worktree 已有的独立生产入口执行经授权的小步 smoke；不复制测试脚本或为此增加生产代码。

```powershell
$main = 'E:\3dgs-exp\DuoGS'
Set-Location $main
# 由负责人指定已经审阅的完整 commit；不会自动切走当前开发分支。
$reviewedCommit = '替换为已审阅完整提交'
$rev = (git rev-parse $reviewedCommit).Trim()
$w = "E:\3dgs-exp\DuoGS-v2-$($rev.Substring(0,8))"
# 下行仅在负责人确实要建立新隔离工作区时手动执行一次
git worktree add --detach $w $rev
$py = Join-Path $main '.venv\Scripts\python.exe'
$script = Join-Path $main 'plans\DualRep_Dual\experiments_v2\scripts\d010_dispatch.py'
$scene = 'actor4_bass_074_115_v2next'
$v = Join-Path $main "output\DualRep_Dual\v2\$scene"
$s = Join-Path $w 'plans\DualRep_Dual\experiments_v2\scripts'
$cfg = Join-Path $s '..\configs\actor4_direction_dev.yaml'
$input = Join-Path $v 'shared\prepare\train'
$j = Join-Path $v 'motion\A-safe\stage1\joints'
$warm = Join-Path $v 'binding\A-safe\warmup'
$field = Join-Path $v 'binding\A-safe\field'
$d = Join-Path $v 'binding\A-safe\D'
$gt = '<实际核验的 Actor4 ring8 绝对路径>'
```

采用主仓已有解释器，cwd 固定在独立 worktree。Linux 对应解释器为 `.venv/bin/python`。调度器确认 Git common-dir 属于主仓库、工作区是 detached 固定完整提交、干净且与主仓目录不重叠。冻结 worktree 是为了避免开发中修改影响运行，不是科学上把机器/git 版本的差当成因果控制；恢复本身由训练器核对实际签名和状态。运行时不需要创建新虚拟环境。工作区只读代码，输出统一在主仓，不写入 worktree 的 output。

### 不使用批处理也能单独执行

示例假设初始化、父骨架、预热、字段已经由对应原生入口单独完成。

```powershell
Set-Location $w
# 首次独立 Binding 分叉。必须明确输出 D，不能把 warmup 目录当 D。
& $py -B -u "$s\v2.py" binding-train --inputs $input --config $cfg --archive $j --warmup $warm --field $field --group D --route F_M --gate strict --out $d
# 同一分支意外退出之后，核对没有活的训练进程，才在完全相同位置继续。
& $py -B -u "$s\v2.py" binding-train --inputs $input --config $cfg --archive $j --warmup $warm --field $field --group D --route F_M --gate strict --out $d --resume-in-place
# 独立评分，必须显式提供最终 checkpoint；不会调用 train。
& $py -B -u "$s\actor4_eval.py" score --inputs $input --run $d --source $gt --joints $j --checkpoint "$d\stage2\checkpoints\step_030000.pt" --field $field --warmup $warm --lpips --out "$v\scores\A-safe-D"
# 独立汇总：全部指定 score 文件夹，无依赖扩展。
& $py -B -u "$s\actor4_eval.py" report --scores "$v\scores\A-safe-D" --out "$v\analysis\one_arm"
```

### 显式选择小批次

若要自动检测失败和只补指定未完成项，用一个本地 JSON 文件（自己审核，非第三方指令），每项只有 id、kind、args、out。**out 是相对于固定场景目录的子目录；其他文件参数应为明确的绝对路径**。以下利用前面变量生成计划；若尚未授权开下一轮，只阅读，勿执行 `--run`。

```powershell
$plan = Join-Path $main 'plans\DualRep_Dual\v2next.batch.local.json'
$registry = @(
  @{id='D-train'; kind='train'; out='binding/A-safe/D'; args=@('binding-train','--inputs',$input,'--config',(Resolve-Path $cfg).Path,'--archive',$j,'--warmup',$warm,'--field',$field,'--group','D','--route','F_M','--gate','strict')},
  @{id='D-score'; kind='score'; out='scores/A-safe-D'; args=@('score','--inputs',$input,'--run',$d,'--source',$gt,'--joints',$j,'--checkpoint',"$d\stage2\checkpoints\step_030000.pt",'--field',$field,'--warmup',$warm,'--lpips')},
  @{id='D-summary'; kind='summarize'; out='analysis/one_arm'; args=@('report','--scores',"$v\scores\A-safe-D")}
)
ConvertTo-Json -InputObject $registry -Depth 6 | Set-Content -Encoding UTF8 $plan
$common = @('--main',$main,'--worktree',$w,'--revision',$rev,'--scene',$scene,'--tasks',$plan)
# 默认只打印精确命令、工作区，不创建结果目录，不启动子进程。
& $py -B $script train @common --id D-train
# 负责人授权之后才启用 --run；--auto-resume 明确表示允许有限重试。
& $py -B $script train @common --id D-train --run --auto-resume
& $py -B $script score @common --id D-score --run
& $py -B $script summarize @common --id D-summary --run
```

如在计划中再注册 X/D-same 子项，使用各自的固定 out；同一 `train` 阶段可以重复 `--id D-train --id X-train` 执行指定两项（按计划顺序，第一项失败停止）。不同阶段必须分别调用；调度 test 仅适用于所选 worktree 中实际已经存在的测试模块，本轮本机测试请使用下文独立主仓 unittest 命令。summary 不会“补齐祖先”去训练，score 不会重新创建骨架，任何缺少的输入当场失败。调度器拒绝重叠输出、路径穿越、重复 ID，以及用户手工在 args 添加 `--out/--resume`；调度器统一注入其自身固化的输出/恢复标志。正式报告使用各组真正不同的 warmup 记录，不因名称相同而归一化。

## 崩溃恢复的工作方式

- 初次任务由调度器建立 `V/dispatch/<id>/state.json`；运行 PID、精确命令、关闭状态和各次 std 日志在同目录 `attempt_0001/` 等。每次训练仍只写该组在计划中指定的同一个 out，日志目录不是第二个训练目录。调度器使用原有本机输出锁和独占 journal；不自动删锁、不抢占旧进程。
- 子进程返回零还不算成功：训练调用新 `DualRep_Dual.v2.resume.inspect(run)` CPU 校验已签终态、检查点和归档，在 journal 固化新 `training_complete.json` 的哈希。field 使用原生 `actor4_artifacts.verify_delivery`；评分用 native read_scores 和 run/输入/帧/LPIPS/终点验证；汇总逐包复读、核对结果组数及签名，且原生状态须 completed。后两者固化该产物树指纹。再次调用，已成功任务先检验当前请求的真实依赖，再核对已签产物，二者均通过才跳过。训练复读 run.json 签名及当前准备清单原生校验（含全部登记训练图像、相机与点云实际 SHA）、配置继承链的内容与实际生效配置、随机流、父骨架索引及分片、预热终点与字段索引/分片/收据。评分复核当前开发 GT、标定、实际模型和父项；汇总验证每个 source score_manifest 内容哈希与已生成报告一一对应。输入路径名称没有变但实际字节变化，同样拒绝旧产物复用；如确需改变科研配置，请指定新实验 ID 和新输出，不自动重训。不会检查与请求无关的目录或正式留出像素，也不将无关 OS/Git 版本变化当作科研差异（调度仍保持预先明确的冻结 worktree）。没有 journal 的旧目录不自动“收养”。
- 崩溃后只有显式 `--auto-resume` 才尝试自动重试。Windows 仅自动处理原生退出码 C0000005 与 C0000374（有历史依据的访问冲突/heap corruption）；Linux 仅 SIGSEGV 或 SIGBUS。日志出现 Python traceback、非有限值、OOM、磁盘或依赖异常等均停止。此白名单不是根因诊断：不把访问冲突认定为同一个库或硬件。非零但有进度不意味着恢复安全；CPU inspect 提供可恢复边界，训练入口仍需独立验证真实完整状态、配置、输入和锁。
- 比较恢复函数返回的 Skins step 或 Joints frame/iteration/phase，而不是日志更新时间、最新文件修改时间或 checkpoint 名。默认第一次重启后若没有更前的可恢复边界则停止；`--max-retries` 默认 3，`--max-same` 默认 1，均有限。旧协议/不支持/无恢复状态停止。不会自动从零重新开始，也不会把损坏的新 checkpoint 删除后假称恢复成功。
- Ctrl+C 请求向本调度器亲自创建的子进程组发送优雅中断（Windows CTRL_BREAK、POSIX SIGINT），最长等待 `--grace-seconds` 默认 30 秒。不会因日志静默而抢杀，超时记录 stop_pending、交给负责人检查，绝不自动重启；父进程非正常丢失后 journal 仍会拦截同任务继续。手动停训后若要再次运行，应先核验子孙进程和锁，不在未知活动状态下强行续训。当前没有验证所有平台真实信号送达或 CUDA 安全点保存。
- 多机：各设备用各自现有解释器与实际训练数据、独立设备日志及分组归属，不共享一个可写训练目录。使用与旧 v2_queue 相同的保守主机 GPU 租约，无论默认设备、数字索引或 UUID，全部使用同一租约键，避免别名绕过同卡互斥。`--gpu <唯一物理索引或 GPU-UUID>` 只设置单卡 CUDA_VISIBLE_DEVICES，不改变锁；因此这个通用调度器在同一台三卡 Linux 主机也会串行。若需要三卡并行，使用已经核验的 Linux 专用分卡流程，明确分配每卡的唯一进程、任务和目录；不要与通用调度器混跑。该锁只约束遵守同一租约的工具，不能阻止独立手动训练或不使用锁的旧脚本。锁不是分布式集群管理器。具体设备按当时可用资源由负责人分配，不硬编码 5080/3090 数量。

## 实测与尚未覆盖

执行命令（主仓当前开发区，用项目已有解释器，未开启 GPU）：

```powershell
Set-Location E:\3dgs-exp\DuoGS
.\.venv\Scripts\python.exe -B -m unittest DualRep_Dual.tests.test_d010_dispatch -v
```

**11/11 通过。** 其中临时 CPU 子进程用 Windows ExitProcess 模拟指定原生退出码，而不是制造实际访问冲突。任务经过两次非零退出、两次同路径恢复到 step3 完成；再跑时跳过，篡改完成标志后拒绝。真实 YAML 继承链与签名清单同路径改值后拒绝复用（合成清单夹具，未模拟图片）；无进展、回退和数值异常能阻断自动重试；已有未知输出不收养；测试/评分/汇总入口互不启动训练；模拟默认/数字/UUID选卡共用同一主机租约；临时真实 Git worktree 验证预览不写 output、不改主分支、拒绝脏工作区；模拟 Ctrl+C 验证仅发送给自己子进程组且记录手动停止。

额外使用真实 D010 原始 A-safe-A 一份评分和包含 13 份成绩的 native report 走本工具的只读结果检查，两项通过；没有重评，没有 GPU。实际旧 A-safe-A 训练档案调用新 inspect 返回 `unsupported`（历史恢复协议），未启动训练。训练检查、终点完成与恢复的真实模型等价性请看新恢复协议自己的单测；本页的模拟子进程没有代替训练器验收。当前没有在 Linux 实机测试 GPU 锁/信号，没有在新 worktree 发起长训，没有实测操作系统突然断电后的恢复，也没有做强制接管孤儿进程。已有历史结果、旧 worktree 和旧队列原样保留。

不支持：把旧协议 checkpoint 迁移为新协议；自动处理输入/RNG/IP/字段签名改变；重启 Windows 主机后后台服务接管；自动跨 GPU 迁移同一任务；原生计算失败后盲目删除结果。后续如需清理中间断点，保留所有可恢复窗口、最终状态和真实日志，按清理方案单独确认，不由调度器删除。


