import re
import json
import asyncio
import config
from agent.llm import LLMClient
from tools.registry import registry
from logger import info, step, tool as tool_log, approval as approval_log, error as error_log

SYSTEM_PROMPT = """\
You are an AI Agent with access to tools. You help users by analyzing their requests and using the right tools.

RULES:
1. Always think step by step before acting
2. Choose the most appropriate tool for each step
3. Observe results and decide next action
4. When done, answer the user in Vietnamese
5. NEVER perform dangerous actions (write/delete file, execute code, modify schedule) without asking user first

AVAILABLE TOOLS:
{tools}

To use a tool, respond EXACTLY in this format:
ACTION: tool_name
INPUT: {{"key": "value", ...}}

When you are done, respond in this format:
FINAL: Your answer here

You MUST use the EXACT format above. Never add extra text before or after the action/final block."""


class Agent:
    def __init__(self, llm_client: LLMClient, user_id: int, on_ask_approval=None):
        self.llm = llm_client
        self.user_id = user_id
        self.on_ask_approval = on_ask_approval
        self.messages = []
        self.approval_pending_ref = {}

    async def run(self, user_input: str, context: dict):
        system = SYSTEM_PROMPT.format(tools=registry.get_description())
        self.messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_input},
        ]
        self.approval_pending_ref = context.get("approval_pending_ref", {})
        step(self.user_id, f"Nhan yeu cau: {user_input[:60]}")

        for iteration in range(config.MAX_AGENT_ITERATIONS):
            step(self.user_id, f"LLM call {iteration+1}...")
            response = await self.llm.chat(self.messages)
            self.messages.append({"role": "assistant", "content": response})

            parsed = self._parse(response)
            step(self.user_id, f"Parse: type={parsed['type']}")

            if parsed["type"] == "final":
                info("AGENT", f"Final response: {parsed['content'][:80]}")
                return parsed["content"]

            if parsed["type"] == "action":
                tool_name = parsed["tool"]
                tool_input = parsed["input"]
                tool_obj = registry.get(tool_name)

                if not tool_obj:
                    obs = f"Khong tim thay cong cu: {tool_name}"
                    error_log("TOOL", f"Unknown tool: {tool_name}")
                else:
                    if tool_obj.requires_approval:
                        tool_log(tool_name, tool_input, "CAN XAC NHAN")
                        approved = await self._request_approval(tool_name, tool_input)
                        if not approved:
                            tool_log(tool_name, tool_input, "BI TU CHOI")
                            self.messages.append({
                                "role": "user",
                                "content": f"Tool {tool_name} bi tu choi. Hay tim cach khac hoac dung lai."
                            })
                            continue
                        tool_log(tool_name, tool_input, "DA XAC NHAN")

                    step(self.user_id, f"Dung tool: {tool_name}")
                    obs = await tool_obj.execute(**tool_input)
                    obs_str = str(obs)
                    if len(obs_str) > config.MAX_TOOL_OUTPUT_LENGTH:
                        obs_str = obs_str[:config.MAX_TOOL_OUTPUT_LENGTH] + "\n...(tron)>>"
                    tool_log(tool_name, tool_input, f"OK ({len(obs_str)} bytes)")

                self.messages.append({"role": "user", "content": f"Observation: {obs_str}"})

        error_log("AGENT", "Het luot xu ly")

        return "Da dat gioi han so buoc xu ly."

    async def _request_approval(self, tool_name, tool_input):
        if self.on_ask_approval:
            msg = (
                f"**Can xac nhan**\n"
                f"Tool: `{tool_name}`\n"
                f"Tham so: `{json.dumps(tool_input, ensure_ascii=False)}`\n\n"
                f"Tra loi: `yes` de tiep tuc, `no` de huy"
            )
            approval_log(self.user_id, f"Waiting for yes/no: {tool_name}")
            event = await self.on_ask_approval(self.user_id, msg)
            try:
                await asyncio.wait_for(event.wait(), timeout=120.0)
            except asyncio.TimeoutError:
                approval_log(self.user_id, "TIMEOUT - tu choi")
                pending = self.approval_pending_ref
                if pending:
                    pending.pop(self.user_id, None)
                return False
            pending = self.approval_pending_ref
            data = pending.pop(self.user_id, {}) if pending else {}
            result = data.get("approved", False)
            approval_log(self.user_id, f"Result: {'DA XAC NHAN' if result else 'BI TU CHOI'}")
            return result
        return False

    def _parse(self, text):
        text_clean = text.strip()

        action_match = re.search(r'ACTION:\s*(\w+)', text_clean)
        input_match = re.search(r'INPUT:\s*(\{.*\})', text_clean, re.DOTALL)
        final_match = re.search(r'FINAL:\s*(.*)', text_clean, re.DOTALL)

        if final_match and not action_match:
            return {"type": "final", "content": final_match.group(1).strip()}

        if action_match:
            tool_name = action_match.group(1)
            action_input = {}
            if input_match:
                try:
                    action_input = json.loads(input_match.group(1))
                except json.JSONDecodeError:
                    pass
            return {"type": "action", "tool": tool_name, "input": action_input}

        if final_match:
            return {"type": "final", "content": final_match.group(1).strip()}

        return {"type": "final", "content": text_clean}
