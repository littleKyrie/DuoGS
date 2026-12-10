# MCP 入门与 3DGS 渲染示例

MCP（Model Context Protocol）是一套让 Agent 连接外部工具和数据的通信协议。`3dgs-renderer` 是实现这个协议的服务端程序。它可以由多个文件和模块组成，Agent 能调用的是它通过 MCP 公布的工具，例如 `import_scene`、`set_camera` 和 `render_frame`。 [MCP 架构说明](https://modelcontextprotocol.io/docs/learn/architecture)

## 客户端和服务端

| 角色 | 在本机示例中的职责 |
|---|---|
| Agent 宿主 | Codex、Antigravity 或 DeepSeek Harness。LLM 根据提示词和上下文选择工具、生成参数，再根据结果决定是否继续。 |
| MCP 客户端 | 在 Agent 宿主内建立连接，获取工具名和参数定义，发送工具调用并接收结果。 |
| MCP 服务端 | Node.js 运行的 `3dgs-renderer`。它读取 PLY、管理场景和相机，并向浏览器发出渲染指令。 |
| 浏览器渲染器 | 已连接的 gsplat 网页。它用 WebGL 绘制场景，捕获画布并把图像传回 Node 服务端。 |

## 如何注册 MCP

注册就是在客户端登记服务名和连接方式。客户端随后建立连接并获取工具列表，Agent 才能按工具定义传入参数。

- **本机 stdio**。填写启动命令、参数，以及所需的工作目录或环境变量。客户端启动子进程，通过标准输入和标准输出交换 MCP 消息。 [MCP stdio 文档](https://ts.sdk.modelcontextprotocol.io/v2/serving/stdio)
- **Streamable HTTP**。在客户端填写正在运行的 MCP 服务端 URL，按需提供认证。URL 可以指向本机、局域网或远程机器。连接建立后，工具调用仍传工具名和参数。 [MCP 客户端连接文档](https://ts.sdk.modelcontextprotocol.io/v2/clients/connect)

本机将公共配置放在 `C:\Users\KLYG\.agents\mcp\mcp.json`，程序放在同目录的 `3dgs-renderer` 子目录。Codex、Antigravity 和 DeepSeek Harness 各自使用自己的注册入口，现有注册通过兼容启动器读同一份公共配置。这个目录是本机部署约定。新客户端首次接入时，需要在自己的设置里登记这份服务。

本机 `3dgs-renderer` 条目中的启动命令和参数如下。采用 `mcpServers` JSON 结构的客户端可以使用这个写法，Codex 则可通过 `codex mcp add` 或 TOML 注册。 [Codex 注册说明](https://learn.chatgpt.com/docs/extend/mcp?surface=cli)

```json
{
  "mcpServers": {
    "3dgs-renderer": {
      "command": "C:/Program Files/nodejs/node.exe",
      "args": [
        "C:/Users/KLYG/.agents/mcp/3dgs-renderer/mcp-server/start-local.mjs"
      ]
    }
  }
}
```

## 常见调用链

```text
本机 stdio
提示词 → LLM 选择工具和参数 → MCP 客户端 → 本机服务端子进程 → 本地文件或程序

Streamable HTTP
提示词 → LLM 选择工具和参数 → MCP 客户端 → MCP HTTP 端点 → 服务端访问目标系统

本机 3DGS 渲染
Agent → stdio → Node MCP 服务端 → WebSocket → 浏览器 gsplat / WebGL
Agent 读取 PNG ← Node 返回截图路径 ← 浏览器捕获画布并回传
```

## 示例：从两个视角查看一份 PLY

1. 在 Agent 里调用 `3dgs-renderer`，让客户端启动服务。在浏览器打开当前客户端的渲染页并保持连接。Codex 用 [9842](http://127.0.0.1:9842/gsplat-renderer.html)，Antigravity 用 [9843](http://127.0.0.1:9843/gsplat-renderer.html?port=9843)，DeepSeek Harness 用 [9844](http://127.0.0.1:9844/gsplat-renderer.html?port=9844)。这些是渲染页和 WebSocket 的端口。Agent 与 Node 服务端之间走 stdio。
2. 用 `import_scene` 导入自带的 `test-3dgs-bin.ply`。用 `query_scene` 的 `stats` 查看高斯数量和包围盒。
3. 用 `set_camera` 设置相机位置和目标点，再调用 `render_frame`。Agent 打开返回的 `local_path` 所指向的 PNG。换相机后再渲染一次，即可对比两个视角。

可直接给 Agent 一条任务。

> 用 3dgs-renderer 导入 test-3dgs-bin.ply。从正面和侧面各渲染一张，打开截图并比较两个角度能看到的结构。

对于 DuoGS 导出的逐帧 PLY，可以让 Agent 每次导入一帧，用相同的相机参数截图，记录异常帧号和视角。当前查看器一次加载一帧，适合固定视角抽帧和异常帧补拍。连续播放和自由运镜可在 SuperSplat 中复核。
