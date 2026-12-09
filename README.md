# SWE Agent

SWE Agent 是一个用 Python 编写的命令行编程助手。你可以让它阅读项目、解释代码、修改文件、运行测试，也可以在执行过程中补充要求、审批操作或停止任务。

## 主要功能

- **两种使用方式。** 用 `ask` 提交单次任务，或用 `chat` 连续对话。两者可以共用同一个会话，都能实时查看执行进度。
- **保存会话。** 每个会话有自己的工作目录、配置和对话历史。关闭终端后，可以继续之前的对话。
- **工具审批。** 默认可以直接读取和搜索代码。写入文件、删除文件或调用 `run_command` 执行命令前，Agent 会展示具体操作，等你批准，具体审批策略设置可以在配置文件中更改。
- **上下文管理。** 自动读取项目中的 `AGENTS.md`。对话过长时，先缩短较早的工具输出，仍然放不下时再总结旧对话。原始记录保存在本地。
- **可选扩展。** 支持 Skill、本地 MCP 工具、Docker 命令沙箱和并发执行的子 Agent。

## 快速开始

需要 Python 3.12 或更高版本、uv，以及支持 OpenAI Responses API 和工具调用的模型服务。代码搜索依赖 ripgrep（`rg`），查看 Git 状态和改动需要 Git。

### 1. 安装并初始化

在项目根目录执行以下命令。示例使用 PowerShell。

```powershell
uv sync
.\.venv\Scripts\Activate.ps1
swe-agent init
```

在 Linux 或 macOS 的 Bash、Zsh 中，用 `source .venv/bin/activate` 激活虚拟环境。

### 2. 配置模型

`init` 默认在用户目录的 `.sweagent` 下创建三个文件。终端会显示它们的完整路径。

| 文件 | 用途 |
| --- | --- |
| `config.toml` | 在 `[session_defaults]` 中填写服务地址 `base_url`、主模型 `model` 和摘要模型 `compress_model`。两个模型可以相同。 |
| `.env` | 填写模型服务的密钥，默认格式为 `SWE_AGENT_API_KEY=你的密钥`。 |
| `sessions.sqlite3` | 保存会话数据，由程序管理。 |

如果要换一个数据目录，在初始化前请自行设置环境变量 `SWE_AGENT_HOME` 。完整配置见[配置模板](src/swe_agent/config.example.toml)。

### 3. 创建会话并提问

下面的命令会创建一个名为 `demo` 的会话（session create命令可以通过 --path 指定session工作目录，省略时默认以当前目录session工作目录）让 Agent 阅读当前项目，ask为非交互模式，chat为交互模式，在交互模式下允许你在agent运行过程中进行运行中控制，比如插入消息，停止运行（如果想在非交互式模式也就是使用ask命令时停止正在运行的agent，请使用ctrl + c）。

```powershell
swe-agent session create demo
swe-agent ask --session demo "阅读这个项目，告诉我程序入口在哪里。"
swe-agent chat --session demo
```

进入 `chat` 后，可以接着问“从收到用户输入到调用模型，依次经过哪些函数？”任务运行时也可以补充要求，Agent 会在后续请求中读到。

要处理其他项目，创建会话时指定工作目录即可，例如 `swe-agent session create app --path D:\projects\app`。

## 常用操作

### 审批和停止任务

在 `chat` 中可以使用以下命令。

| 命令 | 作用 |
| --- | --- |
| `/approve` | 批准当前操作，继续任务。 |
| `/reject` | 拒绝当前操作，跳过模型这次提出的其余操作，再请模型继续处理。 |
| `/stop` | 停止当前任务，包括正在等待审批的任务。 |
| `/exit` | 退出对话。正在运行的任务会取消，等待审批的任务会保留。 |

`ask` 遇到需要审批的操作时会保存进度，打印批准和拒绝命令，然后以退出码 `3` 退出。核对操作后，复制其中一条执行即可。也可以进入同一会话的 `chat` 处理审批。

在脚本中使用 `ask` 时，可以从标准输出读取最终回答。进度和审批提示会通过标准错误显示。

### 管理会话

```powershell
swe-agent session list                       # 列出会话
swe-agent session show demo                  # 查看配置、状态、Token 用量和子会话
swe-agent session history demo               # 查看对话和工具调用记录
swe-agent session config demo --max-steps 20 # 限制每轮最多请求主模型 20 次
```

创建会话时，程序会复制当时的默认配置。之后修改 `config.toml` 中的默认值只影响新会话。已有会话用 `session config` 修改，具体选项见 `swe-agent session config --help`。

如果只想临时更换模型或推理强度，可以给 `ask` 加上 `--model` 或 `--reasoning-effort`。

用 `swe-agent session delete demo` 删除会话。确认后会一并删除子会话和对话历史，工作目录中的文件会保留。

## 扩展功能

扩展功能默认关闭。可以为每个会话单独启用，例如用 `swe-agent session config demo --max-subagents 3` 开启任务委派。

| 功能 | 参数示例 | 用法 |
| --- | --- | --- |
| Skill | `--skill-dir skills` | 每个技能放在单独的子目录中。模型先看到 `SKILL.md` 中的名称和简介，需要时再读取正文。相对路径从配置文件所在目录算起。 |
| 本地 MCP | `--mcp filesystem` | 先在 `config.toml` 中定义服务的启动命令。Agent 通过 stdio 调用其工具，默认每个mcp工具都需要审批，可以通过配置更改。 |
| Docker 命令沙箱 | `--sandbox-image my-image:dev` | 使用准备好的本地 docker 镜像执行命令。默认只读挂载工作目录，禁止容器联网。 |
| 子 Agent | `--max-subagents 3` | 允许主 Agent 每轮最多创建 3 个子 Agent。它们可以并发阅读同一项目，各自保存对话，完成后将结果交给主 Agent。 |

**命令默认在本机执行。** 启用沙箱后，只有命令执行、Git 查询和代码搜索在容器内运行。文件读写和 MCP 服务仍在本机运行。容器可以读取挂载目录中的文件，包括其中的密钥文件。

## 一次任务怎么运行

用户每提交一个新任务，就开始一轮对话（turn）。一轮中可以多次请求模型。例如，模型先要求读取文件，程序读取后把内容发给模型。模型看到代码后，再决定是否需要修改文件或运行测试。

```mermaid
flowchart TD
    A[用户通过 ask 或 chat 提交任务] --> B[保存用户输入，确定本轮配置和可用工具]
    B --> C[根据项目规则、会话历史和可用工具构建上下文]
    C --> D[请求模型，将回复写入会话历史]
    D --> E{模型是否请求调用工具？}
    E -->|是| F[依次处理工具调用，需要审批时暂停并等待用户决定]
    F --> G[将工具结果写入会话历史]
    G --> C
    E -->|否| H{还有未发给模型的用户补充吗？}
    H -->|有| C
    H -->|没有| I[向用户展示最终回答，本轮结束]
```

同一会话一次处理一个任务。不同会话可以并发运行。等待审批时，程序将进度保存在 SQLite 中，因此可以换一个终端继续处理。

### 主要模块

源码位于 [src/swe_agent](src/swe_agent/)。

| 模块 | 职责 |
| --- | --- |
| `cli.py`、`chat.py`、`cli_output.py` | 接收命令和交互输入，展示进度、审批请求和结果。 |
| `orchestrator.py` | 控制任务执行顺序，调用模型和工具，处理审批、恢复和取消。 |
| `config.py`、`session.py`、`session_store.py` | 管理配置和会话，读写历史记录与执行进度。 |
| `context.py`、`prompt.py` | 组织提示词、项目规则、对话历史和工具说明，必要时压缩上下文。 |
| `model_client.py` | 通过 OpenAI 官方 Python SDK 异步调用 Responses API。 |
| `tools/` | 实现内置工具。编排器通过统一的 `ToolSpec` 获取工具说明并执行调用。 |
| `skills.py`、`mcp_client.py`、`sandbox.py`、`subagent.py` | 分别负责技能加载、MCP 连接、Docker 命令执行和子任务委派。 |

## 运行测试

```sh
uv run python -m unittest discover -s tests
```

测试使用模拟的模型回复，无需 API 密钥。要运行 Docker 相关测试，先启动 Docker，并将环境变量 `SWE_AGENT_TEST_IMAGE` 设为本地测试镜像名。
