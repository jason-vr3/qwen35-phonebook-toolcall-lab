"""
企业通讯录 AI 客服服务端 (FastAPI + 100% OpenAI / Ollama 标准 Tool Calling 双 API 架构)。

工作流程：
1. 接收前端网页或语音 ASR 发来的文字请求（支持携带多轮对话历史）。
2. 携带标准 OpenAI `tools=[search_contacts]` 请求本地 Ollama 模型服务 (`/v1/chat/completions`)。
3. 若模型返回 `tool_calls`（兼容解析原生 `<tool_call>` XML 标签），调用本地 SQLite 多维方言检索引擎：
   - 支持正查全名/单双字、反查完整号码/后四位尾号/中间号段、部门联合检索；
   - 支持多音姓氏（如 区=欧/覃/曾）与南方平翘舌/前后鼻音容错，同音异字同事带部门并列返回；
   - 严格执行单次最多播报前 3 条。
4. 将检索结果封装为标准 `role="tool"` 消息回传给模型生成自然中文回复，并通过【号码零幻觉硬校验】确保 100% 准确！
"""

import json
import os
from pathlib import Path
import re
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import httpx
from pydantic import BaseModel, Field

from app.db_search import ContactDatabase, extract_chinese_name_pattern
from app.prompts import CONTACT_TOOLS, SYSTEM_PROMPT

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("CONTACTS_DB_PATH", str(ROOT_DIR / "data" / "contacts.db")))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phonebook-qwen35")

app = FastAPI(title="企业通讯录多维 AI 查询客服 (Standard Tool Calling)", version="2.0.0")
contact_db = ContactDatabase(DB_PATH)


class HistoryTurn(BaseModel):
    user: str
    assistant: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=400)
    history: list[HistoryTurn] = Field(default_factory=list)
    fast_reply_mode: bool = Field(
        default=False,
        description="开启后仅调用 1 次模型发起 tool_call，查表后由确定性模板直出客服回复（延迟减半）",
    )


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[dict[str, Any]]
    total_matches: int
    shown_items: list[dict[str, Any]]
    latency_ms: int


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", (text or ""), flags=re.DOTALL).strip()


def parse_xml_tool_calls_fallback(content: str) -> list[dict[str, Any]]:
    """
    兼容兜底解析器：当推理后端未自动将 Qwen3.5 原生 `<tool_call><function=...>` 解析为 JSON `tool_calls` 时，
    由 Python 自动提取为标准 OpenAI tool_calls 结构。
    """
    calls: list[dict[str, Any]] = []
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", content or "", flags=re.DOTALL)
    for idx, blk in enumerate(blocks, 1):
        blk_strip = blk.strip()
        # 形态 1：Qwen3.5 XML 形态 <function=search_contacts><parameter=dept>...</parameter></function>
        fn_match = re.search(r"<function=([a-zA-Z0-9_]+)>(.*?)</function>", blk_strip, flags=re.DOTALL)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            params_body = fn_match.group(2)
            args_dict = {}
            for pm in re.finditer(r"<parameter=([a-zA-Z0-9_]+)>(.*?)</parameter>", params_body, flags=re.DOTALL):
                args_dict[pm.group(1).strip()] = pm.group(2).strip()
            calls.append({
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
            continue

        # 形态 2：JSON 形态 {"name": "search_contacts", "arguments": {...}}
        try:
            obj = json.loads(blk_strip)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": obj["name"], "arguments": args},
                })
        except json.JSONDecodeError:
            pass
    return calls


def deterministic_reply(total: int, items: list[dict[str, Any]], user_query: str = "") -> str:
    """确定性客服话术渲染（用于极速单次推理模式，以及号码零幻觉安检兜底）。"""
    shown = items[:3]
    if total == 0 or not shown:
        return f"抱歉，通讯录中未查到与“{user_query}”匹配的记录。您可以换个同音字、只说名字中的一两个字，或补充部门与手机尾号再试一次。"

    if total == 1:
        it = shown[0]
        if "模糊" in it.get("match", ""):
            return f"未查到完全符合该字序的人员，为您找到姓名相近的同事：{it['dept']} {it['name']}，手机号是 {it['phone']}。"
        if "同音" in it.get("match", ""):
            return f"未查到完全同字记录，为您找到读音相近的同事：{it['dept']} {it['name']}（同音），手机号是 {it['phone']}。"
        if "号码" in it.get("match", ""):
            return f"为您查到该号码对应的同事：{it['dept']} {it['name']}，手机号是 {it['phone']}。"
        return f"为您查到：{it['dept']} {it['name']}，手机号是 {it['phone']}。"

    has_hom = any("同音" in it.get("match", "") for it in shown)
    if total <= 3:
        header = f"为您查到 {total} 位相关同事（含同音匹配）：" if has_hom else f"为您查到 {total} 条匹配记录："
        lines = [header]
        for i, it in enumerate(shown, 1):
            hom = "（同音）" if "同音" in it.get("match", "") else ""
            lines.append(f"{i}. {it['dept']} {it['name']}{hom}：{it['phone']}")
        lines.append("请根据所在部门确认您需要找的同事。")
        return "\n".join(lines)

    lines = [f"共查到 {total} 位匹配的同事，先为您播报前 3 位："]
    for i, it in enumerate(shown, 1):
        hom = "（同音）" if "同音" in it.get("match", "") else ""
        lines.append(f"{i}. {it['dept']} {it['name']}{hom}：{it['phone']}")
    lines.append(f"由于匹配人数较多（共 {total} 人），请补充所在部门、姓名其他字或手机尾号进一步缩小范围。")
    return "\n".join(lines)


def verify_phone_numbers_safe(reply_text: str, shown_items: list[dict[str, Any]]) -> bool:
    """硬校验：回复中出现的任何 7~15 位数字必须 100% 存在于本次 SQLite 查出的真实手机号集合中。"""
    valid_phones = {it["phone"] for it in shown_items}
    mentioned_nums = set(re.findall(r"\d{7,15}", reply_text or ""))
    if not shown_items:
        return len(mentioned_nums) == 0
    if not mentioned_nums:
        return False
    return mentioned_nums.issubset(valid_phones)


async def call_openai_compatible_llm(messages: list[dict[str, Any]], use_tools: bool = True) -> dict[str, Any]:
    """调用 Ollama 标准 OpenAI 兼容接口 (/v1/chat/completions)。"""
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "temperature": 0.1,
        "stream": False,
    }
    if use_tools:
        payload["tools"] = CONTACT_TOOLS
        payload["tool_choice"] = "auto"

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(f"{OLLAMA_BASE_URL}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=503,
                detail=f"无法连接本地模型推理 API ({OLLAMA_BASE_URL}/v1/chat/completions, model={OLLAMA_MODEL}): {e}",
            )


@app.get("/api/health")
async def health():
    try:
        cnt = contact_db.count()
    except Exception:
        cnt = 0
    return {
        "status": "ok",
        "contacts_count": cnt,
        "ollama_url": OLLAMA_BASE_URL,
        "ollama_model": OLLAMA_MODEL,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    t0 = time.perf_counter()
    user_msg = req.message.strip()

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # 保留最近 2 轮历史以支持“调度中心那个”、“尾号xxxx那个”多轮缩小范围追问
    for turn in req.history[-2:]:
        messages.append({"role": "user", "content": turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})
    messages.append({"role": "user", "content": user_msg})

    # 第 1 次 API 调用：让模型理解用户意图并发出标准 tool_calls
    asst_msg = await call_openai_compatible_llm(messages, use_tools=True)
    raw_content = strip_think_tags(asst_msg.get("content") or "")
    tool_calls = asst_msg.get("tool_calls") or parse_xml_tool_calls_fallback(raw_content)

    # 检测用户原话中是否含有“吴什么文 / 三个字姓吴最后一个字是文 / 两个字姓吴”等通配结构（免重训直接兼容现有 GGUF！）
    wildcard_pattern = extract_chinese_name_pattern(user_msg)
    if wildcard_pattern and not tool_calls:
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "search_contacts",
                    "arguments": json.dumps({"name": wildcard_pattern}, ensure_ascii=False),
                },
            }
        ]

    # 若模型未触发任何工具调用（如问候语或非查号闲聊），直接返回回复
    if not tool_calls:
        latency = int((time.perf_counter() - t0) * 1000)
        return ChatResponse(
            reply=raw_content or "您好！我是企业通讯录查询助手，支持按姓名、一两个字、部门、手机号或尾号查询。",
            tool_calls=[],
            total_matches=0,
            shown_items=[],
            latency_ms=latency,
        )

    # 执行所有 tool_calls（支持单人/多维查询以及一句话同时查多人并行 tool_calls）
    normalized_tcs: list[dict[str, Any]] = []
    tool_messages: list[dict[str, Any]] = []
    combined_shown: list[dict[str, Any]] = []
    combined_total = 0

    for idx, tc in enumerate(tool_calls, 1):
        tc_id = tc.get("id") or f"call_{idx}"
        fn = tc.get("function", {})
        fn_name = fn.get("name", "search_contacts")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_dict = json.loads(raw_args)
            except json.JSONDecodeError:
                args_dict = {}
        else:
            args_dict = raw_args or {}

        # 若用户原话包含通配/字数位置约束（如“三个字，姓吴，最后一个字是文”->“吴_文”），自动注入精准通配模式
        if wildcard_pattern and len(tool_calls) == 1:
            args_dict["name"] = wildcard_pattern

        normalized_tcs.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
        })

        res = contact_db.search(
            name=str(args_dict.get("name", "")),
            dept=str(args_dict.get("dept", "")),
            phone_exact=str(args_dict.get("phone_exact", "")),
            phone_tail=str(args_dict.get("phone_tail", "")),
            phone_prefix=str(args_dict.get("phone_prefix", "")),
            phone_contains=str(args_dict.get("phone_contains", "")),
            max_shown=3,
        )
        combined_total += res["total"]
        combined_shown.extend(res["items"])

        tool_messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "name": fn_name,
            "content": json.dumps(res, ensure_ascii=False),
        })

    # 第 2 阶段：生成最终带部门客服回复（极速单次模式 vs 模型自然播报 + 号码零幻觉硬校验）
    if req.fast_reply_mode and len(normalized_tcs) == 1:
        final_reply = deterministic_reply(combined_total, combined_shown, user_query=user_msg)
    else:
        messages.append({"role": "assistant", "content": "", "tool_calls": normalized_tcs})
        messages.extend(tool_messages)
        second_msg = await call_openai_compatible_llm(messages, use_tools=True)
        llm_reply = strip_think_tags(second_msg.get("content") or "")
        if verify_phone_numbers_safe(llm_reply, combined_shown):
            final_reply = llm_reply
        else:
            final_reply = deterministic_reply(combined_total, combined_shown, user_query=user_msg)

    latency = int((time.perf_counter() - t0) * 1000)
    return ChatResponse(
        reply=final_reply,
        tool_calls=[json.loads(tc["function"]["arguments"]) for tc in normalized_tcs],
        total_matches=combined_total,
        shown_items=combined_shown,
        latency_ms=latency,
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>企业通讯录多维 AI 查询客服</title>
  <style>
    :root { --bg: #f4f6f9; --card: #ffffff; --primary: #2563eb; --text: #1e293b; --muted: #64748b; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); display: flex; justify-content: center; height: 100vh; padding: 16px; }
    .container { width: 100%; max-width: 800px; background: var(--card); border-radius: 14px; box-shadow: 0 8px 28px rgba(15,23,42,0.08); display: flex; flex-direction: column; overflow: hidden; }
    .header { padding: 16px 20px; border-bottom: 1px solid #e2e8f0; display: flex; justify-content: space-between; align-items: center; background: #f8fafc; }
    .header h1 { font-size: 18px; font-weight: 600; }
    .status { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 12px; }
    .chat-box { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
    .msg { max-width: 84%; padding: 12px 15px; border-radius: 12px; line-height: 1.65; font-size: 14.5px; white-space: pre-wrap; word-break: break-word; }
    .msg.user { align-self: flex-end; background: var(--primary); color: #fff; border-bottom-right-radius: 3px; }
    .msg.bot { align-self: flex-start; background: #f1f5f9; color: var(--text); border-bottom-left-radius: 3px; }
    .meta { font-size: 11.5px; color: var(--muted); margin-top: 6px; border-top: 1px dashed #cbd5e1; padding-top: 5px; }
    .quick-bar { padding: 8px 20px; display: flex; gap: 8px; flex-wrap: wrap; border-top: 1px solid #f1f5f9; background: #fafbfc; }
    .chip { font-size: 12px; background: #e2e8f0; color: #334155; padding: 4px 10px; border-radius: 999px; cursor: pointer; border: none; }
    .chip:hover { background: #cbd5e1; }
    .input-area { padding: 14px 20px; border-top: 1px solid #e2e8f0; display: flex; gap: 10px; }
    .input-area input[type="text"] { flex: 1; padding: 11px 14px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14.5px; outline: none; }
    .input-area input[type="text"]:focus { border-color: var(--primary); }
    .input-area button { padding: 0 22px; background: var(--primary); color: #fff; border: none; border-radius: 8px; font-size: 14.5px; cursor: pointer; font-weight: 500; }
    .input-area button:disabled { opacity: 0.6; cursor: not-allowed; }
    label.toggle { display: flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>企业通讯录多维 AI 客服助手 (OpenAI Tool Calling)</h1>
        <div id="dbInfo" style="font-size:12px;color:#64748b;margin-top:2px;">正在连接本地服务...</div>
      </div>
      <div class="status">
        <label class="toggle" title="开启后只调用1次模型生成 tool_call，播报由确定性模板直出，2G显卡响应更快">
          <input type="checkbox" id="fastMode" /> 极速单次推理
        </label>
      </div>
    </div>

    <div class="chat-box" id="chatBox">
      <div class="msg bot">您好！我是私有化部署的企业通讯录多维查询助手。支持按【姓名、名字中一两个字、职场称呼、部门简称、完整手机号、后四位尾号、中间数字】查询，并内置语音 ASR 同音字与南方口音容错！</div>
    </div>

    <div class="quick-bar">
      <button class="chip" onclick="fillAndSend('查下名字里带建国的同事电话')">单双字：名字带建国的</button>
      <button class="chip" onclick="fillAndSend('财务部老张的手机号')">称呼剥离：财务部老张</button>
      <button class="chip" onclick="fillAndSend('尾号八零零一是谁的电话')">尾号反查：尾号八零零一</button>
      <button class="chip" onclick="fillAndSend('手机号中间带0158的是哪位同事')">中间号段：中间带0158</button>
      <button class="chip" onclick="fillAndSend('张见国电话多少')">同音容错：张见国电话</button>
    </div>

    <div class="input-area">
      <input type="text" id="msgInput" placeholder="支持问人名、其中一两个字、部门、手机号、后四位尾号或中间几位..." autocomplete="off" />
      <button id="sendBtn" onclick="sendMsg()">发送</button>
    </div>
  </div>

  <script>
    let chatHistory = [];
    const chatBox = document.getElementById('chatBox');
    const msgInput = document.getElementById('msgInput');
    const sendBtn = document.getElementById('sendBtn');

    fetch('/api/health').then(r => r.json()).then(d => {
      document.getElementById('dbInfo').textContent =
        `当前本地通讯录共 ${d.contacts_count} 人 | 推理模型: ${d.ollama_model}`;
    }).catch(() => {
      document.getElementById('dbInfo').textContent = '服务状态获取失败';
    });

    msgInput.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !sendBtn.disabled) sendMsg();
    });

    function fillAndSend(text) {
      msgInput.value = text;
      sendMsg();
    }

    function appendMsg(role, text, metaText) {
      const div = document.createElement('div');
      div.className = 'msg ' + role;
      div.textContent = text;
      if (metaText) {
        const meta = document.createElement('div');
        meta.className = 'meta';
        meta.textContent = metaText;
        div.appendChild(meta);
      }
      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
    }

    async function sendMsg() {
      const text = msgInput.value.trim();
      if (!text) return;
      msgInput.value = '';
      appendMsg('user', text);
      sendBtn.disabled = true;

      try {
        const resp = await fetch('/api/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            message: text,
            history: chatHistory,
            fast_reply_mode: document.getElementById('fastMode').checked
          })
        });
        const data = await resp.json();
        if (!resp.ok) {
          appendMsg('bot', '请求出错：' + (data.detail || resp.statusText));
        } else {
          chatHistory.push({user: text, assistant: data.reply});
          if (chatHistory.length > 4) chatHistory.shift();
          const meta = `Tool Calls: ${JSON.stringify(data.tool_calls)} | 命中总数: ${data.total_matches}条 | 耗时: ${data.latency_ms}ms`;
          appendMsg('bot', data.reply, meta);
        }
      } catch (err) {
        appendMsg('bot', '网络异常：' + err.message);
      } finally {
        sendBtn.disabled = false;
        msgInput.focus();
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index_page():
    return INDEX_HTML
