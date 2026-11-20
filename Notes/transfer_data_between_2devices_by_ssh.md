# 通过 SMB 从 `.33` 复制 DualGS 数据到 `.31`

在 Windows 上通过 SSH 登录 GPU 服务器 `10.1.224.31`，然后在 `.31` 上运行 `smbclient`，打开 `10.1.224.33` 的共享目录 `e`。下载的数据直接保存到 `.31` 的 `/mnt/data0`。Windows 终端用来发送命令和查看输出。

## 1. 在 `.31` 上连接 `.33` 的共享

在 Windows PowerShell 中登录 `.31`：

```powershell
ssh MGTV_31Server
```

按当前流程登录堡垒机。到达 `.31` 的 Linux 终端后，若当前账号为 `ops`，先执行 `su - mgtv` 切换到训练账号，然后连接 SMB：

```bash
smbclient //10.1.224.33/e -U 'Administrator'
```

按提示输入平时访问 `.33` 共享时使用的密码。出现 `smb: \>` 表示连接成功。后续命令在这个 `smb:` 提示符下执行，每行执行一次。

## 2. 选择源目录和保存目录

以下命令以**复制整个 `4K_Actor4_Bass`** 为例。在 `.33` 的共享根目录执行：

```text
cd "\项目分类\2026\4DGS_Dataset\DualGS_Dataset\4K_Actor4_Bass"
ls
```

接着检查磁盘空间，创建并选择 `.31` 上的保存目录（其中`!`表示在打开当前smbclient的终端上执行衔接的linux指令）：

```text
! df -h /mnt/data0
! mkdir -p /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass
lcd /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass
! pwd
```

| 命令 | 作用 |
|---|---|
| `cd`、`ls` | 切换或查看 `.33` 上的 SMB 源目录 |
| `lcd` | 设置 `.31` 上的下载目录 |
| `! pwd` | 打印 `.31` 上当前的下载路径。若单独输入 `lcd` 没有输出，可以用它确认 |

确认 `! pwd` 显示 `/mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass`，并确认目标盘有足够空间。

### 如果只复制 `image_white_undistortion`

在源、目标都定位到 `4K_Actor4_Bass` 后，再执行下面四行，然后继续下载：

```text
cd image_white_undistortion
! mkdir -p /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass/image_white_undistortion
lcd /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass/image_white_undistortion
! pwd
```

## 3. 递归下载

在新开的 `smbclient` 会话中，确认两边目录正确后依次执行：

```text
recurse
prompt
mget *
```

`recurse` 开启递归，`prompt` 关闭逐文件确认。两者都是切换开关，同一会话里如果已经切换过，就直接执行 `mget *`。`mget *` 将当前源目录的内容下载到 `lcd` 指定的目录，保留子目录结构。

复制整场数据时，`.31` 上的图片目录应当是：

```text
/mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass/image_white_undistortion/
```

## 4. 检查下载结果

下载结束并重新出现 `smb:` 提示符后，检查终端是否有传输错误，然后查看 `.31` 上的目录大小和文件数：

```text
! du -sh .
! find . -type f | wc -l
quit
```
或者查看指定目录下的信息：
```text
! du -sh /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass
! find /mnt/data0/4DGS_Dataset/DualGS_Dataset/4K_Actor4_Bass -type f | wc -l
quit
```

将文件数与 Windows 资源管理器中同一源目录的属性对照。若目标目录之前已有文件，可以进一步按相机子目录核对文件数。

命令参考：[Samba smbclient 手册](https://www.samba.org/samba/docs/current/man-html/smbclient.1.html)
