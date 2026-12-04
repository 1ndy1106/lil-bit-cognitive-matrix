import asyncio, random, re, time, uvicorn
from fastapi import FastAPI, Request

def create_mock_node(role_name: str, base_logprob: float):
    node = FastAPI()

    @node.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        body = await req.json()
        messages = body.get("messages", [])
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        await asyncio.sleep(random.uniform(0.15, 0.35))

        if role_name == "b-brain":
            m = re.search(r"User:\s*(.+?)\nCharacter:", last_user, re.DOTALL)
            u_text = m.group(1).strip() if m else last_user
            is_code = any(k in u_text.lower() for k in ["code", "python", "math", "regex", "calculate", "sql"])
            new_temp = 0.15 if is_code else 0.75
            imp = 8.8 if ("remember" in u_text.lower() or len(u_text) > 35) else 5.2
            mem = f"User noted: {u_text[:90]}" if len(u_text) > 8 else ""
            reply = f'{{"new_temp": {new_temp}, "memory": "{mem}", "importance": {imp}}}'
        elif "17 multiplied by 24" in last_user:
            reply = "408"
        else:
            reply = f"[{role_name.upper()}] Processed: '{last_user[:60]}' (temp={body.get('temperature', 0.65)})"

        tokens = reply.split()
        logprob_items = [{"token": t, "logprob": round(base_logprob + random.uniform(-0.04, 0.04), 4)} for t in tokens]
        return {
            "id": f"chatcmpl-{int(time.time())}", "object": "chat.completion", "created": int(time.time()),
            "model": role_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "logprobs": {"content": logprob_items}, "finish_reason": "stop"}]
        }
    return node

async def main():
    configs = [("c-standard", 8001, -0.25), ("b-brain", 8002, -0.15), ("bs-stem", 8003, -0.10), ("c-candidate", 8004, -0.27)]
    servers = [uvicorn.Server(uvicorn.Config(create_mock_node(n, lp), host="127.0.0.1", port=p, log_level="warning")).serve() for n, p, lp in configs]
    print("Mock LLM Cluster running on ports 8001, 8002, 8003, 8004...")
    await asyncio.gather(*servers)

if __name__ == "__main__":
    asyncio.run(main())
