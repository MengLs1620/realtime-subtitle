# 千问实时听写 + DeepSeek 草稿翻译（qwen 服务商）

这个本地改动新增了第四个服务商 **Qwen + DeepSeek**。它专为“VRChat 占满显卡，不能在本地跑识别模型”的场景设计：

- **听**：阿里云百炼（DashScope）的 `qwen3-asr-flash-realtime` 官方实时语音识别。音频流上传到云端，不加载本地 ASR 模型。
- **译**：DeepSeek 的 OpenAI 兼容聊天接口只接收识别出的文字。每收到一版新的中间识别稿，就把最新原文和上一版译文作为草稿交给 DeepSeek 重译；最终稿再确认一次。看起来是同一行译文不断长出来并修正，**不是 DeepSeek 的逐 token 流式接口**。
- 不经过作者托管中转，不需要作者的 credits，也不需要下载 Qwen3-ASR / Hy-MT3 的本地 GGUF 模型。

> 状态：功能已实现并通过离线/模拟测试（Qwen 相关后端测试 242 项通过；完整后端 1724 项通过、8 项原有环境失败；前端 102 个文件 1096 项通过）并已构建 Windows 可执行文件。**用户已于 2026-12-16 用自己的真实 Key 实测 v5.6.1，反馈“暂时没问题”**；这确认了基本链路可用。v5.6.2 新增“识别语言”选项，v5.6.3 把它放到主界面右侧边栏；真实日语/韩语识别效果仍需要用户实测。详见仓库 `VERIFICATION.md`。

> **重要更新（5.6.1，2026-12-16）**：修复首次启动时把旧的 OpenRouter 默认模型 `openai/gpt-oss-120b:google-vertex` 带入 DeepSeek 官方设置、导致 DeepSeek 报“模型无效”并反复弹错的问题。旧版本保存过的错误模型也会在新版启动加载设置时自动纠正为 `deepseek-flash`。如果你界面上显示“仅显示原文”，那只是字幕显示模式；点眼睛按钮一次切到“仅显示翻译”即可看到译文。

> **新增（5.6.2，2026-12-16）**：Qwen 设置里新增“识别语言”，默认自动检测；可固定为日语 `ja`、韩语 `ko`、英语 `en` 等千问支持的单一语种，用来减少外来词导致的自动语种误判。选语言只影响听写，不会改变要翻译成的目标语言；固定后也不保证过滤掉其他语言的真实语音。保存设置会自动重连并记住该选择。

> **新增（5.6.3，2026-12-18）**：主界面右侧控制栏新增“识别语言”快捷按钮（波形图标，在翻译语言按钮上方；鼠标悬停显示“识别语言”），和翻译语言一样点开就能选。选项仍是“自动检测”加 27 个受支持的固定语言；选好后点“应用”立即生效并自动重连，不需要再进设置，也不需要重启程序。该按钮只在 `Qwen + DeepSeek` 服务商下显示。设置 → 服务 → Qwen + DeepSeek 里的“识别语言”仍然保留，两处是同一份设置、会互相同步。

## 一、需要准备

1. **阿里云百炼 API Key**（华北2·北京默认，或新加坡；key 必须与选择的地域一致）。
2. **百炼业务空间 ID（Workspace ID）**。百炼控制台切换到目标地域（如北京）后，打开「管理 → 业务空间管理」（直达地址：`https://bailian.console.aliyun.com/cn-beijing/settings/workspace`），在表格里找到当前业务空间（通常是「默认业务空间」）那一行，复制 **「业务空间ID」列** 的值（形如 `llm-...` / `ws-...`）。不要填业务空间名称，也不要填旁边的 API Host 列。实时识别地址的域名需要它。
3. 在百炼开通 **`qwen3-asr-flash-realtime`** 模型（以控制台可见、账号有权限为准）。
4. **DeepSeek API Key**（在 DeepSeek 开放平台创建），以及账户余额。模型默认 `deepseek-flash`，base URL `https://api.deepseek.com`。默认会自动关闭 DeepSeek 思考，减少延迟。

官方参考：[Qwen-ASR-Realtime 服务端事件](https://help.aliyun.com/zh/model-studio/qwen-asr-realtime-server-events) · [DeepSeek 模型与价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [DeepSeek 思考模式开关](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

## 二、在应用里配置（推荐）

1. 启动这个修改版，打开 **设置（齿轮） -> 服务**。
2. 服务商选择 **`Qwen + DeepSeek`**。
3. 在 Qwen 设置区填写：
   - **Qwen / DashScope API Key**：填在原来的 API Key 输入框；
   - **Workspace ID**：百炼业务空间 ID；
   - **地域**：北京 `cn-beijing` 或新加坡 `ap-southeast-1`；东南亚国际地域价格不同；
   - **识别语言**：默认“自动检测”。如果日语、韩语里的外来词常被误判成其他语言，可固定选择日语、韩语、英语等。它只影响千问的听写，不会改变翻译目标语言。千问一次只能指定一种语言；固定后不是“只接受该语言”的强过滤，说别的语言可能被按所选语言转写出错误内容。首次配置时在这里选，保存后也可以随时在主界面右侧的“识别语言”按钮改。
   - **DeepSeek API Key**：密码输入框，可留空表示使用环境变量 `LLM_API_KEY`；
   - **DeepSeek 模型**：默认 `deepseek-flash`，可改；
   - **DeepSeek Base URL**：默认 `https://api.deepseek.com`；普通使用不用改。
4. 保存。应用会把设置推到本地后端（仅探测 localhost），开始连接千问。此前选中的其它 provider 的设置会保留。
5. 音频源照旧选择（要听 VRChat 里别人说话，选系统/桌面声音或混合；只选麦克风只会听你自己）。目标语言在右侧的翻译语言（文A图标）里选。
6. **之后想换识别语言**：直接点右侧控制栏的波形图标“识别语言”，选好后点“应用”，会自动重连；不必再打开设置。这个按钮只在 `Qwen + DeepSeek` 下出现。

**注意**：API Key / DeepSeek Key 会保存在浏览器 localStorage（和其它 provider 的 key 一样是明文的本机存储）；程序不会把它们写入 `.env` 或发到作者服务器。不要把 key 发到公开地方。若换了端口/浏览器配置，重新填写即可。

### 翻译模式

Qwen + DeepSeek 的“翻译模式”只有两种有意义的选项：

- **DeepSeek 流式草稿翻译**（内部值 `accurate`）：推荐，启用边听边改的草稿翻译；
- **关闭**：只显示原文，不调用 DeepSeek 翻译。

旧的 `fast` / `hybrid` 值在切换到 qwen 时会被规范为 `accurate`。其它 provider 的语义不变。

## 三、等价的 `.env` 配置（不依赖界面 / 锁定配置）

客户端程序旁边的 `.env`（或环境变量）可配置：

```ini
TRANSLATION_PROVIDER="qwen"
# 千问（阿里云百炼）
DASHSCOPE_API_KEY="你的百炼 API Key"
QWEN_REALTIME_WORKSPACE_ID="你的业务空间 ID"
QWEN_REALTIME_REGION="cn-beijing"        # 或 ap-southeast-1
QWEN_REALTIME_MODEL="qwen3-asr-flash-realtime"
QWEN_REALTIME_LANGUAGE=""                 # 留空或 auto = 自动检测；固定识别语言填 ja / ko / en 等
QWEN_REALTIME_SILENCE_MS="400"            # VAD 判定说完的静音时长；越小越早收句
QWEN_REALTIME_THRESHOLD="0.0"
# DeepSeek 翻译（项目通用 LLM_* 配置）
LLM_BASE_URL="https://api.deepseek.com"
LLM_API_KEY="你的 DeepSeek API Key"
LLM_MODEL="deepseek-flash"
LLM_REQUEST_JSON='{"thinking": {"type": "disabled"}}'
```

可调参数（不填用默认）：

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `QWEN_REALTIME_LANGUAGE` | 空（自动） | 指定千问听写的源语言，只能填一个官方支持的代码（如 `ja` 日语、`ko` 韩语、`en` 英语、`yue` 粤语）；界面保存的“识别语言”优先。它影响听写语言判断，不改变翻译目标语言，也不是强制的语言过滤。 |
| `QWEN_REALTIME_SILENCE_MS` | `400` | 服务端判断一句结束的静音毫秒；过小会切碎句子，过大延迟收句。范围 200–6000。 |
| `QWEN_REALTIME_THRESHOLD` | `0.0` | 服务端 VAD 灵敏度；越高越不敏感（环境很吵时可试调高）。 |
| `QWEN_REALTIME_RECONNECT_SECONDS` | `1.0` | 断线重连初始等待；客户端使用有上限的指数退避。 |
| `QWEN_DRAFT_MIN_CHARS` | `2` | 中间稿至少多长才触发草稿翻译。实际代码只把**到最后一个标点为止的稳定前缀**送去，不会每来一个词就调用。 |
| `QWEN_DRAFT_MAX_CONTEXT_PAIRS` | `6` | 给 DeepSeek 提供最近几条已完成原文/译文作背景，最多 12。 |
| `QWEN_DRAFT_TIMEOUT_SECONDS` | `25` | 单次 DeepSeek 草稿调用超时（5–60）。 |
| `QWEN_DRAFT_MAX_CONCURRENCY` | `2` | 最多同时翻译几行；同一行始终只跑一个，过时排队版本会被最新版合并/覆盖。 |
| `QWEN_REALTIME_URL` | 空 | 高级：覆盖完整 `wss://.../api-ws/v1/realtime` 地址（私有网关/测试）。设置后 `QWEN_REALTIME_WORKSPACE_ID` 可省略。 |

> 界面保存的 Qwen Workspace / 地域 / DeepSeek 模型/key 只在当前后端进程内存覆盖环境变量；重启后由界面 localStorage 再推一次恢复。若脱机启动或使用无界面的锁定配置，请用 `.env`。

## 四、它怎样做到“流式感”、花费和注意点

1. 千问服务端 VAD 自动检测说话起止；中间事件 `conversation.item.input_audio_transcription.text` 的 `text + stash` 被合并为当前识别稿，最终 `completed.transcript` 是最终稿。
2. 新的识别稿进入项目已有的行修订流水线（`LocalSubtitlePipeline`）。只有到最后一个标点的稳定前缀才变化时，才为该行排 DeepSeek 翻译。
3. 每个字幕行有自己的草稿翻译器：旧原文仍是新原文前缀时，把**上一版译文**附在给 DeepSeek 的提示里；要求翻最新整段、只沿用仍准确的措辞、删掉原文已不支持的内容。前缀对不上就不带旧稿，避免把已撤回的错话固化。
4. DeepSeek 每次返回整段译文（请求是普通非流式 `stream:false`）；同一行旧请求晚回不会覆盖新版本；来不及翻的中间版不重复排队，只保留最新版。最终稿翻译若看起来被截断/不完整，会在不带草稿的情况下救援一次并按公共前缀合并。
5. 最终译文出来后，使用项目原有的 `local_segments` / `refine_result` 通路更新面板、桌面悬浮窗、SteamVR 字幕和 VRChat OSC。

**花费会高于“一句只翻一次”**：一条长句在标点推进时可能提前翻几版，结尾再翻一次；失败重试/最终救援还会更多。草稿请求很快、文本量小，但仍按 DeepSeek 的输入/输出 token 计费；千问按接收的音频时长计费（官方当前北京原价 0.00033 元/秒，约 1.19 元/小时，以控制台账单为准）。不要把它当成“流式显示免费”。

**质量预期**：草稿是推测，会出现错词修正、译文改口和短时跳变；最终稿只取收敛后的版本。VRChat 的多人抢话、背景音乐、口音和噪声仍会影响千问识别；本改动没有替换 VAD、热词或说话人分离的云端高级设置。目标语言由你自己设定；当前 provider 只支持单向（与多数“外语→我的语言”场景一致），原“双向翻译”在 qwen 上会被后端降级为单向。

## 五、声音发到哪里

- 使用 qwen 时，**采集到的游戏/麦克风音频直接上传到阿里云百炼**做识别（这是云端听写的必要部分）。
- 识别文字（以及上一版译文、最近完成句对、提示词）发送到 `LLM_BASE_URL`（默认 DeepSeek 官方）。不向 DeepSeek 发送原始音频。
- 不连接作者的托管中转，也不使用 Soniox/Gemini，除非你主动切回那些 provider。
- `.env` 与本机 localStorage 中存有明文 API Key；不要把日志、浏览器配置或 `.env` 发给不可信的人。程序只从 localhost 接受设置变更，不会把 key 发布到公开网页。

## 六、代码入口（维护用）

- `realtime_subtitle/sessions/qwen_realtime_client.py`：官方 WebSocket 客户端（纯函数事件解析、重连、队列、结束收尾）。
- `realtime_subtitle/sessions/qwen_session.py`：会话生命周期、Qwen 回调 → 行流水线、配置校验。
- `realtime_subtitle/llm/draft_translate.py`：逐行同步草稿修订翻译（前缀保护、完整度救援）。
- `realtime_subtitle/core/config.py`、`provider_setup.py`、`server.py`、`realtime_subtitle/web/web_server.py`：provider 注册、配置、密钥、设置 API。
- `static/`：设置界面与中英文文案；`static/js/translation-mode-controller.js`：qwen 模式规范化。
- 测试：`tests/test_qwen_realtime_client.py`、`tests/test_llm_draft_translate.py`、`tests/test_qwen_session.py` 及受影响前端测试。

实现思路参考了同一作者的项目 febilly/Yakutan（MIT）中的“中间稿反复整段重译 + 上一版译文作草稿”做法；本修改版用独立的 Qwen 原生实时协议客户端和项目自己的行修订流水线重新实现。
