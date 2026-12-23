"""模拟 vLLM:/v1/completions 流式、/health、/metrics。仅用于本地测试脚本,不代表真实性能。
--mode agg:prefill 与 decode 共用一个"算力",prefill 期间 decode 步变慢;--mode pd:prefill 独占一条队列,decode 不受影响。"""
import argparse, asyncio, json, time
from aiohttp import web

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--mode", default="agg")
ap.add_argument("--prefill-s", type=float, default=0.05)
ap.add_argument("--tpot-s", type=float, default=0.004)
a = ap.parse_args()
st = {"running": 0, "waiting": 0, "prefilling": 0}
lock = None

async def completions(req):
    global lock
    if lock is None:
        lock = asyncio.Lock()
    body = await req.json()
    n = int(body.get("max_tokens", 16))
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    st["waiting"] += 1
    async with lock:
        st["waiting"] -= 1
        st["running"] += 1
        st["prefilling"] += 1
        await asyncio.sleep(a.prefill_s)
        st["prefilling"] -= 1
    async def chunk(i):
        await resp.write(b"data: " + json.dumps({"choices": [{"text": "x"}]}).encode() + b"\n\n")
    await chunk(0)
    for i in range(1, n):
        step = a.tpot_s * (1 + 0.02 * st["running"])
        if a.mode == "agg" and st["prefilling"]:
            step += a.prefill_s * st["prefilling"]
        await asyncio.sleep(step)
        await chunk(i)
    st["running"] -= 1
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": n}}).encode() + b"\n\n")
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp

async def health(req):
    return web.Response(text="ok")

async def metrics(req):
    t = (f"vllm:num_requests_running {st['running']}\nvllm:num_requests_waiting {st['waiting']}\n"
         f"vllm:kv_cache_usage_perc {min(1, st['running'] / 200)}\nvllm:num_preemptions_total 0\n")
    return web.Response(text=t)

app = web.Application()
app.add_routes([web.post("/v1/completions", completions), web.get("/health", health), web.get("/metrics", metrics)])
web.run_app(app, port=a.port, print=None)
