# Windows Python 训练崩溃诊断与 WinDbg 分析

更新日期：2026-11-10。

本文记录从训练前准备、WER 完整转储采集，到 WinDbg 加载 PDB、导出分析日志的操作流程。适用于 Windows 上的 Python 长时间计算任务。第 3 节采用本项目当前训练命令，跨项目使用时替换项目目录、解释器、入口与训练参数。

## 1. 本次诊断约定

| 用途 | 路径或设置 |
| --- | --- |
| 项目目录 | `E:\3dgs-exp\DuoGS` |
| Python 解释器 | 项目下的 `.venv\Scripts\python.exe` |
| 训练输出和日志 | `output\DualGS\4K_Actor4_Bass_full_dump_run_01` |
| 本轮完整转储目录 | `F:\DuoGS_crashdumps\full_dump_run_01` |
| Python PDB 目录 | `F:\DuoGS_crashdumps\python_symbols\python` |
| Windows 符号缓存 | `F:\DuoGS_crashdumps\symbols` |
| WinDbg 分析输出 | 本轮转储目录下的 `analysis_full_symbols.txt` |

后续诊断轮次将各处的 `run_01` 一起改为 `run_02` 等新名称，以保留每轮数据。旧转储、旧分析日志和已下载的 PDB 可以继续保留。

WER 是 Windows 自带的错误报告机制。`.dmp` 保存崩溃现场，`.pdb` 帮助解析函数、类型和源码行，WinDbg 将分析过程导出为 `.txt`。完整转储可能占用数 GB 或更多磁盘空间，保存前确认 F 盘容量。完整用户态转储有助于检查进程的主机内存，GPU 设备内存问题还需要相应的 CUDA 诊断手段。

## 2. 管理员 PowerShell 中准备 WER

从开始菜单打开 PowerShell，选择“以管理员身份运行”。这一节使用绝对路径，可以在任意工作目录执行。

```powershell
$dumpDir = "F:\DuoGS_crashdumps\full_dump_run_01"
New-Item -ItemType Directory -Path $dumpDir -Force | Out-Null

reg add "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe" /v DumpFolder /t REG_EXPAND_SZ /d "$dumpDir" /f
reg add "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe" /v DumpType /t REG_DWORD /d 2 /f
reg add "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe" /v DumpCount /t REG_DWORD /d 1 /f

reg query "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe"
```

查询结果应包含以下三个值。

```text
DumpFolder    REG_EXPAND_SZ    F:\DuoGS_crashdumps\full_dump_run_01
DumpType      REG_DWORD        0x2
DumpCount     REG_DWORD        0x1
```

`DumpType=2` 选择完整转储，`DumpCount=1` 将该目录的轮换数量限制为一份。配置按 `python.exe` 名称生效，其他同名 Python 进程崩溃也可能写入该目录。每轮采用独立目录，并核对转储时间与 PID，可以区分不同任务。

若出现“拒绝访问”，确认当前窗口已经提升管理员权限。转储目录也需要允许实际训练账户写入。WER 设置会持续保留，下一轮需要更新目录或采集方式时，再修改这些值。[WER 官方配置说明](https://learn.microsoft.com/en-us/windows/win32/wer/collecting-user-mode-dumps)

## 3. 普通 PowerShell 中启动本轮训练

### 3.1 精简用法

第 2 节的 WER 设置完成后，在项目根目录的同一个普通 PowerShell 窗口中先设置环境变量，再执行已有训练命令即可。

```powershell
$env:PYTHONMALLOC = "debug"
$env:PYTHONFAULTHANDLER = "1"

Start-Process .\.venv\Scripts\python.exe -ArgumentList '-X faulthandler -u train.py -s ./data/DualGS_Dataset/4K_Actor4_Bass/image_white_undistortion -m ./output/DualGS/4K_Actor4_Bass --frame_st 0 --frame_ed 100 -r 2' -WindowStyle Hidden -RedirectStandardOutput ./output/DualGS/4K_Actor4_Bass/train.out.log -RedirectStandardError ./output/DualGS/4K_Actor4_Bass/train.err.log -PassThru
```

此示例使用当前已有的 `output/DualGS/4K_Actor4_Bass` 目录。日志重定向要求该目录事先存在，重复运行会覆盖同名日志。需要保留上一次记录时，先归档对应文件或修改输出路径。

### 3.2 可选的详细启动模板

需要自动创建独立实验目录、保存 PID 和训练参数时，可以使用以下模板。

打开用于训练的普通 PowerShell，在同一个窗口中执行整个代码块。这里沿用当前命令的帧范围和分辨率参数，迭代数等未显式传入的参数由当前 `train.py` 默认值决定。

```powershell
Set-Location "E:\3dgs-exp\DuoGS"

$runDir = Join-Path (Get-Location).Path "output\DualGS\4K_Actor4_Bass_full_dump_run_01"
if (Test-Path -LiteralPath $runDir) {
    throw "This run directory already exists. Choose a new run name before starting."
}
New-Item -ItemType Directory -Path $runDir | Out-Null

$env:PYTHONMALLOC = "debug"
$env:PYTHONFAULTHANDLER = "1"

$trainArgs = '-X faulthandler -u train.py -s ./data/DualGS_Dataset/4K_Actor4_Bass/image_white_undistortion -m "{0}" --frame_st 0 --frame_ed 100 -r 2' -f $runDir

$launchOptions = @{
    FilePath = (Resolve-Path .\.venv\Scripts\python.exe).Path
    WorkingDirectory = (Get-Location).Path
    ArgumentList = $trainArgs
    WindowStyle = "Hidden"
    RedirectStandardOutput = Join-Path $runDir "train.out.log"
    RedirectStandardError = Join-Path $runDir "train.err.log"
    PassThru = $true
}

$trainingProcess = Start-Process @launchOptions
$trainingProcess.Id | Set-Content -LiteralPath (Join-Path $runDir "train.pid")
$trainArgs | Set-Content -LiteralPath (Join-Path $runDir "training_arguments.txt")
Write-Output "PID: $($trainingProcess.Id)"
Write-Output "Run directory: $runDir"
```

该命令从第 0 帧开始本轮训练，结束帧为不包含的 100。独立输出目录同时保存模型和本轮日志。执行前若希望修改训练参数，应记录实际使用的参数，便于对应分析现场。

`PYTHONMALLOC=debug` 为 Python 内存分配器开启检查，`PYTHONFAULTHANDLER=1` 和 `-X faulthandler` 都可启用严重故障时的 Python 栈记录。环境变量作用于启动终端和随后继承其环境的进程。内存检查会改变开销和运行时序，崩溃发生帧可能随之变化。[Python 内存调试说明](https://docs.python.org/3.12/c-api/memory.html#debug-hooks-on-the-python-memory-allocators)、[faulthandler 文档](https://docs.python.org/3.12/library/faulthandler.html)

本轮继续使用两个日志文件，与提供的训练命令一致。需要单文件日志时，可使用后台训练笔记中的合并模板，并将相同训练参数与本轮输出目录传入。[后台运行与合并日志](windows_background_training.md#37-将标准输出和标准错误合并到同一个日志)

## 4. 保存环境信息和观察进度

### 4.1 精简查看日志

使用第 3.1 节的精简启动方式时，在项目根目录执行以下命令，查看标准输出日志的最后 100 行。

```powershell
Get-Content -LiteralPath ./output/DualGS/4K_Actor4_Bass/train.out.log -Tail 100
```

查看错误日志的最后 100 行可执行以下命令。

```powershell
Get-Content -LiteralPath ./output/DualGS/4K_Actor4_Bass/train.err.log -Tail 100
```

需要持续跟踪新增内容时，在命令末尾添加 `-Wait`，按 `Ctrl + C` 结束查看。崩溃后继续按第 5 节检查转储文件即可。

### 4.2 可选的环境记录和进程查询

使用第 3.2 节的详细模板时，可以继续执行下列操作，记录版本信息、查看独立目录的日志或查找进程。

在第 3 节的同一个 PowerShell 窗口中执行以下命令，可记录代码与依赖信息。

```powershell
git rev-parse HEAD | Set-Content -LiteralPath (Join-Path $runDir "commit.txt")
uv pip freeze --python .venv | Set-Content -LiteralPath (Join-Path $runDir "packages.txt")
nvidia-smi | Set-Content -LiteralPath (Join-Path $runDir "gpu.txt")
```

查看最后 100 行并跟踪后续输出。

```powershell
Get-Content -LiteralPath "$runDir\train.out.log" -Tail 100 -Wait
```

另开普通 PowerShell 查看错误流，可以使用绝对路径。

```powershell
Get-Content -LiteralPath "E:\3dgs-exp\DuoGS\output\DualGS\4K_Actor4_Bass_full_dump_run_01\train.err.log" -Tail 100 -Wait
```

查看日志时按 `Ctrl + C` 会结束跟踪。关闭启动终端后，可在新终端继续按路径查看日志和查询进程。按命令行识别实际训练进程时使用以下命令。

```powershell
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Select-Object ProcessId, ParentProcessId, CreationDate, CommandLine |
    Format-List
```

## 5. 崩溃后确认完整转储写入

在任意 PowerShell 窗口查询本轮目录。

```powershell
Get-ChildItem -LiteralPath "F:\DuoGS_crashdumps\full_dump_run_01" -Filter "*.dmp" |
    Sort-Object LastWriteTime -Descending |
    Select-Object Name, Length, LastWriteTime
```

转储通常名为 `python.exe.<PID>.dmp`，具体 PID 以实际计算进程为准。后台启动返回的 PID 可能属于虚拟环境启动器，需要结合进程列表、崩溃时间和日志核对。

间隔约 10～20 秒重复查询。文件仍在增长时继续等待，完整转储可能需要更长时间。文件大小与修改时间连续几次稳定后，尝试在 WinDbg 中打开。如果提示占用或不完整，继续等待后重试。大小稳定只是初步观察，最终还需由 WinDbg 确认文件能正常解析。

WER 在采集完成后才允许崩溃进程完成退出，因此崩溃后暂时仍看到进程存在，也可能是在写转储。若目录始终没有文件，检查第 2 节的注册表结果、目录写入权限、磁盘空间和相同时刻的 Windows 应用程序错误事件。附加调试器、自定义崩溃处理等也可能影响自动转储采集。[WER 采集行为](https://learn.microsoft.com/en-us/windows/win32/wer/collecting-user-mode-dumps)

## 6. 准备 WinDbg 与匹配的 Python PDB

已安装 WinDbg 和已匹配的 PDB 可以继续使用。安装 WinDbg 的命令为 `winget install Microsoft.WinDbg`，也可从微软页面下载安装器。[WinDbg 安装说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/)

本次已确认的解释器信息为 Python 3.12.15，uv 发布包为 `20261021`。当前 DLL 的 PDB 标识如下。

```text
PDB name: python312.pdb
GUID: D6795CC0-05D7-4984-A1CD-9E1983333258
Age: 1
```

如果需要重新取得符号，可下载同次发布的未精简安装包，并查找其中的 `python312.pdb`。将 PDB 保存在独立符号目录，随后由 WinDbg 校验是否与目标 DLL 匹配。解释器版本、架构、构建发生变化时，需要重新确认符号标识。[当前构建的含符号安装包](https://github.com/astral-sh/python-build-standalone/releases/download/20261021/cpython-3.12.15%2B20261021-x86_64-pc-windows-msvc-install_only.tar.gz)

本文后续使用已经验证过的目录 `F:\DuoGS_crashdumps\python_symbols\python`。如实际 PDB 存放位置不同，调整 `.sympath+` 命令。

## 7. 在 WinDbg 中打开转储和 Command 窗口

启动 WinDbg，按 `Ctrl + D` 选择第 5 节生成的本轮 `.dmp` 文件。文件名使用当前目录中的实际名称。

加载后按 `Alt + 1` 打开或聚焦 Command 窗口，也可从 View 菜单选择 Command。命令输入框位于该窗口底部，旁边通常显示 `0:000>`。按 `Ctrl + M` 可在输出区和输入框之间切换。下面两节的命令均在 WinDbg 的输入框中执行。[命令窗口说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debuggercmds/using-debugger-commands)

## 8. 先验证符号加载

在 WinDbg 中逐行执行，等待每条命令完成。

```text
.logopen "F:\DuoGS_crashdumps\full_dump_run_01\analysis_full_symbols.txt"
.symfix F:\DuoGS_crashdumps\symbols
.sympath+ F:\DuoGS_crashdumps\python_symbols\python
!sym noisy
.reload /f python312.dll
lmvm python312
```

应看到类似以下结果。

```text
DBGHELP: python312 - private symbols & lines
python312 C (private pdb symbols)
```

这表明对应 PDB 已被加载。微软符号服务器没有该 uv 构建时，前面的联网查询可能返回 404，随后本地 PDB 仍可成功加载。以最终的模块符号状态为准。

若仍显示 `export symbols` 或报告 PDB 不匹配，保留加载输出，检查文件所在目录与构建匹配关系。报告中的临时构建源码路径是编译时记录的信息。分析本地转储时，可以先利用 PDB 提供的函数和行号，后续再按需配置源码位置。[符号加载说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/symbols)

## 9. 导出完整的首轮分析日志

保持第 8 节的日志打开，在同一个 WinDbg 会话中继续执行。

```text
!sym quiet
vertarget
.dumpdebug
!analyze -v
.exr -1
.ecxr
kv
~* kb
lm
.logclose
```

| 命令 | 用途 |
| --- | --- |
| `vertarget` | 记录系统版本、进程和系统运行时间 |
| `.dumpdebug` | 显示转储头与流信息，帮助核对采集内容 |
| `!analyze -v` | 输出异常分析和故障摘要 |
| `.exr -1` | 输出异常代码、操作类别及异常地址 |
| `.ecxr` | 设置为崩溃发生时的寄存器上下文 |
| `kv` | 输出异常线程的原生调用栈 |
| `~* kb` | 输出所有线程的原生调用栈 |
| `lm` | 记录已加载模块及符号状态 |
| `.logclose` | 关闭并完成分析日志写入 |

完成后得到 `F:\DuoGS_crashdumps\full_dump_run_01\analysis_full_symbols.txt`。这里导出的是分析过程的文本记录，命令本身也包含在文件中。[异常分析说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debuggercmds/-analyze)、[异常上下文说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debuggercmds/-ecxr--display-exception-context-record-)

## 10. 提供给后续分析的材料

- 本轮 `analysis_full_symbols.txt`。
- 同次运行的 `train.out.log` 和 `train.err.log`，或合并日志。
- 实际使用的完整训练命令。采用详细模板时，还可提供 `training_arguments.txt` 和按第 4.2 节保存的环境信息。
- 完整 `.dmp` 的实际路径和文件名，继续保留在本地。

文本分析可以先确定异常函数与线程路径。进一步检查元组、元素、类型指针等对象内存时，可能需要读取完整 `.dmp`，或根据该次调用栈追加针对性的 WinDbg 命令。内存地址、栈帧编号均应取自本轮转储。

此前 Mini dump 已定位到 `gc_collect_main → subtract_refs → tupletraverse → visit_decref → PyType_HasFeature`，但未包含若干相关对象的内存。完整转储用于补足这些检查所需的现场。它保存的是崩溃时刻的状态，能否追溯到最初的非法写入，还取决于现场信息。

## 11. 完成诊断后的设置

结束使用后，在训练 PowerShell 中移除临时环境变量。已启动的进程保留其启动时取得的环境。

```powershell
Remove-Item Env:\PYTHONMALLOC -ErrorAction SilentlyContinue
Remove-Item Env:\PYTHONFAULTHANDLER -ErrorAction SilentlyContinue
```

如果希望继续保留较小的自动崩溃转储，可在管理员 PowerShell 中改回 Mini dump。

```powershell
reg add "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\python.exe" /v DumpType /t REG_DWORD /d 1 /f
```

该命令保留当前保存目录和数量上限。旧转储和分析日志可按诊断轮次归档，匹配的 PDB 和符号缓存可继续复用。

## 12. 仍无法追溯时的现场捕获

先分析第 9 节结果，再决定是否增加这一轮检查。

### 12.1 附加 WinDbg 并持续运行

启动训练后，用第 4 节的进程查询识别实际计算的 Python PID。假设 PID 为 `12345`，在 PowerShell 中执行以下命令打开 WinDbg。

```powershell
WinDbgX.exe -p 12345
```

附加后在 WinDbg 中输入以下命令。`g` 让程序持续运行，异常发生时调试器会按设置暂停。正常迭代期间无需逐步操作。

```text
.logopen "F:\DuoGS_crashdumps\full_dump_run_01\live_analysis.txt"
.symfix F:\DuoGS_crashdumps\symbols
.sympath+ F:\DuoGS_crashdumps\python_symbols\python
sxe av
sxe 0xc0000374
g
```

捕获异常并暂停后，先保留当前现场，执行以下命令。

```text
.exr -1
kv
~* kb
.dump /ma "F:\DuoGS_crashdumps\full_dump_run_01\live_exception_full.dmp"
.logclose
```

调试器会捕获首次机会异常，其中可能有库能够自行处理的异常，需根据栈和异常记录判断是否为目标故障。附加调试器时，转储采集以现场 `.dump` 命令为准。`/ma` 会采集完整进程内存及附加信息，写入时需要足够磁盘空间。[WinDbg 转储命令说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debuggercmds/-dump--create-dump-file-)

### 12.2 视结果启用 PageHeap

`gflags.exe` 随 Windows SDK 的 Debugging Tools for Windows 组件提供。若需要安装，可在 SDK 安装器中只选该组件。常见 x64 路径如下，执行前确认实际文件存在。[工具安装说明](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/debugger-download-tools)

在管理员 PowerShell 中开启标准检查，随后重新启动训练并附加调试器。

```powershell
& "C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\gflags.exe" /p /enable python.exe
```

需要更早检测部分边界访问时，可在后续单独一轮启用完整 PageHeap。

```powershell
& "C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\gflags.exe" /p /enable python.exe /full
```

完整模式有明显的内存和性能开销。PageHeap 主要检查 Windows 堆，Python 小对象池和 GPU 设备内存具有各自的管理方式，覆盖范围需要结合实际分配路径判断。配置按映像名称对后续启动的进程生效，并持续保存到显式关闭。[PageHeap 原理与生效方式](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/gflags-and-pageheap)

检查当前 PageHeap 配置及结束后关闭的命令如下。

```powershell
& "C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\gflags.exe" /p
& "C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\gflags.exe" /p /disable python.exe
```
