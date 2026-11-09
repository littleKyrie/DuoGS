# Windows 10/11 自动更新控制与后台训练笔记

更新日期：2026-11-09。适用于本机 Windows 10/11 上的 Python 训练及其他长时间计算任务，可跨项目复用。

本文约定项目位于 `E:\projects\MyProject`，虚拟环境为项目下的 `.venv`，训练入口为 `train.py`。使用时替换项目路径、入口和训练参数；`-s`、`-m` 仅为示例项目的输入、输出参数，并非 Python 或 Windows 通用参数。

## 1. 先区分不同的中断来源

| 情况 | 对训练的影响 |
| --- | --- |
| 关闭显示器、自动息屏 | 通常继续计算；显示器关闭和系统睡眠是独立设置 |
| 锁屏 | 通常继续计算，需保持用户会话和系统运行 |
| 系统睡眠、休眠 | 无法持续训练；唤醒后的 GPU 上下文能否正常工作取决于环境 |
| 关闭启动训练的终端 | 本文的独立进程启动方式可使本机任务继续运行 |
| 注销用户、重启、关机、断电 | 普通后台训练进程不能继续运行 |
| Python 异常、CUDA 错误、显存不足 | 后台进程仍可能退出，需要检查日志 |

后台运行、控制系统自动重启、保存可恢复的训练检查点分别解决不同问题。后台命令本身不会增加断点恢复能力，也不会在失败后自动重启训练。

## 2. 控制 Windows 自动更新

### 2.1 通过本地组策略关闭自动更新

此方法面向支持相应策略的专业版、企业版、教育版等版本。微软列出的 `AllowAutoUpdate` 策略支持版本包括 Pro、Enterprise、Education 和 IoT Enterprise；家庭版不提供内置的本地组策略编辑器，可使用下一节的暂停更新入口。[策略版本支持说明](https://learn.microsoft.com/en-us/windows/client-management/mdm/policy-csp-update#allowautoupdate)

1. 按 `Win + R`，输入 `gpedit.msc`，打开本地组策略编辑器；修改计算机策略需要管理员权限。
2. 找到以下位置：

   ```text
   计算机配置
     → 管理模板
       → Windows 组件
         → Windows 更新
           → 配置自动更新
   ```

   部分系统或管理模板会将“配置自动更新”放在“Windows 更新 → 管理最终用户体验”下。

3. 双击“配置自动更新”，选择 **已禁用**，点击“应用”和“确定”。
4. 如需立即刷新策略，在管理员 PowerShell 或 CMD 中运行：

   ```text
   gpupdate /target:computer /force
   ```

   若刷新过程提示需要注销或重启，在开始训练前完成。

5. 打开 Windows 更新设置，检查是否出现“某些设置由你的组织来管理”“你的组织已关闭自动更新”等提示。本机设置的策略也可能出现“组织”字样。

这里禁用的是“自动更新”策略。按微软文档，禁用后可通过 Windows 更新设置手动下载、安装更新；恢复时将同一策略改回“未配置”，再刷新策略。[自动更新策略说明](https://learn.microsoft.com/en-us/windows/deployment/update/waas-wu-settings#configure-automatic-updates)、[组策略所在位置](https://learn.microsoft.com/en-us/windows-server/administration/windows-server-update-services/deploy/4-configure-group-policy-settings-for-automatic-updates)

### 2.2 临时暂停更新

如果只需要覆盖一次训练周期，或使用家庭版，可在系统设置中暂停更新：

| 系统 | 设置入口 |
| --- | --- |
| Windows 10 | 设置 → 更新和安全 → Windows 更新 → 暂停更新；部分版本可在高级选项中选择日期 |
| Windows 11 | 设置 → Windows 更新 → 暂停更新，选择可用时长 |

暂停存在期限，到期后系统会恢复更新，达到暂停上限后可能需要先安装更新才能再次暂停。具体可选时长受版本和管理策略影响。[Windows 更新常见问题](https://support.microsoft.com/en-us/windows/deployment/updates-lifecycle/windows-update-faq)

### 2.3 启动长任务前的设置

- 如已有“需要重启”或预定重启，先在训练前完成更新与重启；新修改的策略不能作为取消已有重启安排的保证。
- 使用时间用于限制特定时段的自动重启，不能单独覆盖任意长的训练；更新截止期限等管理策略也会影响重启行为。[更新后的重启管理](https://learn.microsoft.com/en-us/windows/deployment/update/waas-restart)
- 在电源设置中将实际使用供电方式下的睡眠设为“从不”；息屏可以保留。笔记本还需检查合盖动作。
- 训练期间保持登录状态，可锁屏，避免注销。
- 按计划安排手动更新或恢复自动更新，兼顾训练时间和系统维护。

## 3. PowerShell：隐藏窗口并保存日志

### 3.1 最基本的启动命令

```powershell
Set-Location "E:\projects\MyProject"

Start-Process .\.venv\Scripts\python.exe -ArgumentList '-u train.py -s ./data/example -m ./output/run_001' -WindowStyle Hidden -RedirectStandardOutput train.out.log -RedirectStandardError train.err.log -PassThru
```

`Set-Location` 只负责切换当前目录，作用类似 CMD 的 `cd /d`。PowerShell 中也可用其别名 `cd`；已经处于项目根目录时可省略此行。

`Start-Process` 才真正创建训练进程。微软说明，本机 Windows 上创建的进程独立于启动它的 shell；启动成功后可以关闭原 PowerShell 窗口。此说明不直接适用于 PowerShell 远程会话。[Start-Process 官方文档](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/start-process)

| 项目 | 含义 |
| --- | --- |
| `.\.venv\Scripts\python.exe` | 使用项目虚拟环境中的 Python，无需先激活环境 |
| `-ArgumentList '...'` | 传给 Python 的命令行；内容依次是 Python 选项、脚本路径和脚本参数 |
| `-u` | Python 标准输出、标准错误使用无缓冲模式，便于及时查看重定向日志 |
| `train.py` | 实际训练入口，也可改为 `-m package.train` 形式运行模块 |
| `-s ...`、`-m ...` | 示例脚本的参数，跨项目时按目标入口的 `--help` 替换 |
| `-WindowStyle Hidden` | 隐藏新进程的窗口 |
| `-RedirectStandardOutput` | 将标准输出写入指定文件 |
| `-RedirectStandardError` | 将标准错误写入另一个文件；进度条也可能写入此流 |
| `-PassThru` | 返回进程对象，方便获取进程 ID（PID） |
| `-WorkingDirectory` | 可选，显式指定子进程工作目录 |
| `-Wait` | 可选，等待进程结束；后台示例省略它，让命令立即返回 |

相对脚本、数据和输出路径应基于子进程的工作目录理解。最基本示例先切换到项目根目录，因此工作目录和日志位置都在该目录下。标准输出和标准错误重定向必须使用两个不同文件；重用日志名可能覆盖旧日志，建议每次运行单独命名。

### 3.2 显式工作目录、独立日志和 PID

下面的模板可从任意目录启动，也能处理示例中的带空格路径。先替换路径和脚本参数，再执行整个代码块。

```powershell
$projectDir = "E:\projects\My Project"
$runName = Get-Date -Format "yyyyMMdd-HHmmss"
$logDir = Join-Path $projectDir "logs\$runName"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$launchOptions = @{
    FilePath = Join-Path $projectDir ".venv\Scripts\python.exe"
    WorkingDirectory = $projectDir
    ArgumentList = '-u train.py -s "./data/example scene" -m "./output/run_001"'
    WindowStyle = "Hidden"
    RedirectStandardOutput = Join-Path $logDir "train.out.log"
    RedirectStandardError = Join-Path $logDir "train.err.log"
    PassThru = $true
}

$trainingProcess = Start-Process @launchOptions
$trainingProcess.Id | Set-Content -LiteralPath (Join-Path $logDir "train.pid")
Write-Output "PID: $($trainingProcess.Id)"
Write-Output "Logs: $logDir"
```

`@launchOptions` 将哈希表中的字段作为命名参数传给 `Start-Process`。参数字符串外层使用单引号，内部对包含空格的数据路径保留双引号；仅将路径放入字符串数组不能保证传递后仍保留引号。[参数与引号说明](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/start-process#-argumentlist)

直接使用虚拟环境解释器可以省去 `uv run` 包装层。子进程通常继承启动终端的环境变量；如依赖额外的 DLL 搜索路径或 `CUDA_VISIBLE_DEVICES`，需在启动前设置好。

### 3.3 查看进度和进程

最基本示例在项目根目录查看日志：

```powershell
Get-Content .\train.out.log -Tail 50 -Wait
```

另开终端查看错误流：

```powershell
Get-Content .\train.err.log -Tail 50 -Wait
```

在查看日志的终端按 `Ctrl + C` 只结束日志跟踪。若使用独立日志模板，将路径换成打印出的日志目录。

用启动时返回的 PID 查询进程，下面的 `12345` 需要替换为实际值：

```powershell
Get-Process -Id 12345
```

查询不到进程说明该 PID 当前不存在；存在也不等于训练正常推进，需结合日志和 GPU 使用情况判断。

### 3.4 停止任务

优先使用训练程序自己提供的保存检查点、停止任务方式。需要终止进程时，核对 PID 后执行：

```powershell
Stop-Process -Id 12345
```

此操作不保证触发 Python 清理逻辑或保存最新检查点。如果训练入口还启动了子进程，需要一并确认相关进程是否退出。

## 4. CMD：新建最小化窗口运行

### 4.1 最基本的启动命令

以下命令在 **CMD** 中执行。PowerShell 中的 `start` 通常是 `Start-Process` 的别名，参数语法不同。

```cmd
cd /d E:\projects\MyProject
start "Training" /min cmd /c ".venv\Scripts\python.exe -u train.py -s ./data/example -m ./output/run_001 > train.log 2>&1"
```

命令创建一个独立的最小化 CMD 窗口执行训练。可以关闭原启动窗口，但需保留新创建的训练窗口；关闭训练窗口会中断任务。最小化窗口可从任务栏恢复。[start 官方文档](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/start)

| 项目 | 含义 |
| --- | --- |
| `cd /d 路径` | 同时切换盘符和目录，例如从 C 盘切换到 E 盘 |
| `start "Training"` | 新建窗口；首个双引号字符串作为窗口标题 |
| `/min` | 让新窗口以最小化状态启动 |
| `cmd /c "..."` | 在新 CMD 中执行引号内命令，命令结束后关闭该窗口 |
| `.venv\Scripts\python.exe` | 使用当前项目的虚拟环境解释器 |
| `-u` | 与 PowerShell 示例相同，及时输出日志 |
| `> train.log` | 将标准输出写入日志；已有文件会被覆盖 |
| `2>&1` | 将标准错误合并到已经重定向的标准输出，顺序需保留 |

若希望程序结束后保留窗口观察退出情况，可以将 `cmd /c` 改为 `cmd /k`。需要追加已有日志时，可将 `>` 改为 `>>`；通常仍建议为每次运行使用不同日志名。

`start /b` 使用当前控制台，不适合用来实现关闭原终端后继续训练的目的；`/wait` 会等待任务结束，后台示例省略它。

### 4.2 路径包含空格

嵌套命令的引号容易写错，可将训练命令放入项目根目录的 `run_training.cmd`：

```cmd
@echo off
cd /d "E:\projects\My Project"
".venv\Scripts\python.exe" -u "train.py" -s "./data/example scene" -m "./output/run_001" > "train.log" 2>&1
```

然后在 CMD 中启动：

```cmd
start "Training" /min cmd /c ""E:\projects\My Project\run_training.cmd""
```

### 4.3 查看日志与终止进程

CMD 中可一次性读取日志：

```cmd
type train.log
```

实时跟踪可调用 PowerShell，按 `Ctrl + C` 结束查看：

```cmd
powershell -NoProfile -Command "Get-Content -LiteralPath 'train.log' -Tail 50 -Wait"
```

可通过任务管理器的“详细信息”页，或以下命令核对 Python 的 PID 和完整命令行：

```cmd
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | Select-Object ProcessId, ParentProcessId, CommandLine | Format-List"
```

确认 PID 后，如需强制终止该训练及其子进程：

```cmd
taskkill /PID 12345 /T /F
```

`/T` 包含子进程，`/F` 强制结束。此操作不保证保存状态，避免按进程名批量结束所有 `python.exe`。

## 5. 跨项目使用与恢复训练

迁移时需要替换四类内容：项目工作目录、Python 解释器、训练入口及参数、日志与模型输出位置。PowerShell/CMD 只负责进程启动，具体数据格式和检查点参数由训练程序定义。

示例均表示启动一次训练。是否从历史状态恢复，取决于程序是否提供恢复入口以及保存了哪些状态；仅使用原输出目录或改变起始帧，不能据此认定为恢复训练。完整续训通常涉及模型、优化器、学习率调度、当前步数和随机数状态；部分程序只支持从已完成帧重新开始。

这些方法适用于本机交互登录后的后台执行。如果需要重启后自动启动、用户未登录时运行，应另行配置任务计划程序或服务，并结合程序自身的检查点恢复机制。Linux 的 `nohup`、`tmux` 同样不能让进程跨系统重启继续执行。
