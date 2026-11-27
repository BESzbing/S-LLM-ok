# S-LLM-ok

**协议一致性 + 能力自检工具**：给一个已经跑起来的大模型服务（vLLM / SGLang / MindIE / 网关），
验证它在三种 OpenAI / Anthropic 风格协议下是否真的可用，覆盖普通对话、多轮对话、工具调用、流式输出。

- 零依赖：只用 Python 标准库（>=3.9），不联网也能跑
- 工具调用不查天气：用**本机目录**做工具（`list_dir` / `read_file`），完全离线
- 输出人读表格 + JSON 报告，退出码可直接接 CI

```
+-----------+---------------+--------+----------+-------+-----------------------------+
| PROTOCOL  | CASE          | RESULT |  LATENCY |   REQ | DETAIL                      |
+-----------+---------------+--------+----------+-------+-----------------------------+
| chat      | basic         | PASS   |     820ms |     1 | text='PONG'                 |
| chat      | tool_call     | PASS   |    1320ms |     2 | tool round-trip ok (1 call) |
| responses | basic         | PASS   |     910ms |     1 | text='PONG'                 |
| messages  | stream        | PASS   |    1100ms |     1 | 42 events, TTFT=180ms       |
+-----------+---------------+--------+----------+-------+-----------------------------+
summary: 15 pass, 0 fail, 0 skip, 0 error
```

## 三种协议

| protocol | endpoint | 鉴权头 | 备注 |
|---|---|---|---|
| `chat` | `POST /v1/chat/completions` | `Authorization: Bearer` | OpenAI Chat Completions，最通用 |
| `responses` | `POST /v1/responses` | `Authorization: Bearer` | OpenAI Responses API（`input` / `output` / `function_call`） |
| `messages` | `POST /v1/messages` | `x-api-key` + `anthropic-version` | Anthropic Messages（`content blocks` / `tool_use`） |

服务没实现某个协议时（404/405/501），该协议的用例会标为 **SKIP**，不算失败。

## 用例

### 正向用例（5）

| case | 验证什么 | 失败通常意味着 |
|---|---|---|
| `basic` | 单轮问答："只回答 PONG" | 服务不可用 / 模型答非所问 |
| `system_prompt` | system 是否生效（Responses 走 `instructions`，Messages 走顶层 `system`） | 适配层丢 system |
| `multi_turn` | 第一轮给代号，第二轮追问 | 多轮拼接错误 / 服务无状态 |
| `tool_call` | 模型调 `list_dir` → 本地执行 → 结果回灌 → 说出 `.log` 文件名 | 没开 tool parser / 回传格式错 |
| `stream` | SSE 真的分块、能拼回文本、有 TTFT | 假流式（一次性返回） |

### 负向用例（21）：错误处理

> 判定规则：**4xx + JSON 错误体 = PASS**（优雅拒绝）；**5xx 或连接被断开 = FAIL**；
> 2xx 表示服务不校验该字段，记 **SKIP** 并说明（不算失败）。

| case | 验证什么 | 服务应该 |
|---|---|---|
| `bad_model` | 不存在的模型名 | 400/404，不能 5xx、不能静默接受 |
| `bad_api_key` | 错误凭证 | 401/403（未开鉴权 → SKIP） |
| `malformed_json` | 坏 JSON | 400，且返回 JSON 错误体而不是 HTML/堆栈 |
| `empty_body` | 空 body | 400 |
| `invalid_utf8` | 非 UTF-8 字节 | 400，不能 500 |
| `wrong_content_type` | JSON 配 `text/plain` | 415/400，或宽容接受 |
| `empty_messages` | 空消息数组 | 400 |
| `missing_required_field` | 缺 messages/input/max_tokens | 400 |
| `bad_role` | `role: wizard` | 400 |
| `negative_max_tokens` | `max_tokens: -5` | 400 |
| `huge_max_tokens` | `max_tokens: 100000` | 截断或 400，不能 5xx |
| `oversize_input` | 远超上下文窗口的 prompt | 400/413，不能 OOM/断连 |
| `bad_tools_schema` | `parameters` 不是对象 | 400 |
| `unknown_tool_result` | 回灌一个从未下发过的 tool id | 400（宽容接受 → SKIP） |
| `missing_anthropic_version` | Messages 少 `anthropic-version` | 400（无强制 → SKIP） |
| `responses_input_wrong_type` | `input: 12345` | 400 |
| `unknown_endpoint` | 随机路径 | 404，不能 5xx |
| `wrong_method` | GET 打 POST 接口 | 404/405 |
| `unicode_payload` | 中文 + emoji + RTL | 200，不能 5xx |
| `special_chars` | 引号/换行/`</script>`/`<|im_end|>` | 200 或 4xx，不能 5xx |
| `stream_abort_recovery` | 流到一半客户端断开 | 服务仍健康，下一条请求正常 |
| `mixed_load` | **并发混合负载**：正常请求里掺 25% 畸形请求，再回打一条健康请求 | 0 个 5xx、0 次断连、健康流量不丢、服务仍可用 |

共 **5 正向 + 22 负向 = 27 条用例**，三种协议最多 81 次判定。

`mixed_load` 参数（默认 48 请求 / 8 并发 / 25% 畸形）：

```bash
sllmok --url ... --cases mixed_load \
  --load-requests 128 --load-concurrency 32 --bad-ratio 0.3
```

报告里会给 `baseline_p95_ms`（纯健康流量）、`mixed_p95_ms`、`slowdown`、`rps`、
`status_codes`（畸形请求各返回什么）、`healthy_after`。加 `--max-slowdown 2` 可把
"健康流量 p95 劣化超过 2 倍" 判成 FAIL。
## 安装与运行

```bash
# 方式一：源码直接用（无依赖）
git clone https://github.com/BESzbing/S-LLM-ok.git
cd S-LLM-ok
PYTHONPATH=. python3 -m sllmok --url http://127.0.0.1:8000

# 方式二：装成命令
pip install -e .
sllmok --url http://127.0.0.1:8000 --json-out report.json
```

常用参数：

```bash
sllmok --url http://10.0.0.5:8000 \
       --api-key sk-xxx \
       --model DeepSeek-V4.1-Flash \
       --protocols chat,responses,messages \
       --cases basic,multi_turn,tool_call \
       --timeout 240 --max-tokens 1024 \
       --json-out report.json --verbose
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--url` | 必填 | 服务 base url |
| `--api-key` | 空 | Bearer / x-api-key（也可用 `SLLMOK_API_KEY`） |
| `--model` | 自动探测 | 从 `/v1/models` 取第一个 |
| `--protocols` | `chat,responses,messages` | 逗号分隔 |
| `--cases` | `all` | `all` / `positive` / `negative` / 逗号分隔的名字 |
| `--timeout` | 120 | 单请求超时（秒） |
| `--max-tokens` | 512 | 每条请求的输出上限；思考型模型建议 1024+ |
| `--load-requests` | 48 | mixed_load 每次协议的请求总数 |
| `--load-concurrency` | 8 | mixed_load 并发数 |
| `--bad-ratio` | 0.25 | mixed_load 畸形请求占比 |
| `--max-slowdown` | 0 | >0 时，健康流量 p95 劣化超过该倍数判 FAIL |
| `--json-out` | 空 | 报告路径 |
| `--list` | — | 列出协议与用例 |

退出码：`0` 全部通过（SKIP 不算失败）；`1` 有 FAIL/ERROR；`2` 参数错误。

## 离线自测（不需要 GPU）

```bash
python3 mock_server.py --port 18099 &
PYTHONPATH=. python3 -m sllmok --url http://127.0.0.1:18099
# 15 pass, 0 fail
```

`mock_server.py` 同时是三种协议的**参考实现**：想知道某个请求/响应长什么样，直接看它。

## 和 AISBench 的关系

- 本工具回答"**服务能不能用、协议对不对、工具调用通不通**"——是压测前的前置检查
- AISBench 回答"**服务有多快、容量多大、长上下文/agent 扛不扛得住**"——是性能评测
- 已打进 `aisbench-eval` 镜像：`--scenario protocol` 会先跑这套自检，结果落 `/results/protocol/`

## JSON 报告

```json
{
  "tool": "sllmok",
  "url": "http://127.0.0.1:8000",
  "model": "DeepSeek-V4.1-Flash",
  "duration_s": 42.1,
  "summary": {"pass": 13, "fail": 1, "skip": 1, "error": 0},
  "results": [
    {"protocol": "chat", "case": "tool_call", "status": "PASS",
     "latency_ms": 1320, "requests": 2, "detail": "tool round-trip ok (1 call(s))"}
  ]
}
```

## License

MIT