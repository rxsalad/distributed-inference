#!/usr/bin/env python3
"""抓包代理(仅自测用):转发到后端,并把每个请求的请求体、响应、时间点写成 JSON 行。

用法: python3 lab3_proxy.py --listen 8101 --target http://127.0.0.1:8100 --log /root/lab3/selftest/proxy_p.jsonl
把 router 的 --prefill / --decode 指到代理上,就能看到 router 实际发给 P、D 的内容。
时间点用 time.perf_counter()(同机可比):
  t_recv 收到请求  t_first 后端响应的第一个字节到达  t_end 响应结束
请求体里 prompt 太长,只记长度和前 5 个元素。
"""
import argparse, json, time

import aiohttp
from aiohttp import web


def shrink(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "prompt" and isinstance(v, list):
                out[k] = {"len": len(v), "head": v[:5], "type": "list"}
            elif k == "prompt" and isinstance(v, str):
                out[k] = {"len": len(v), "head": v[:30], "type": "str"}
            else:
                out[k] = v
        return out
    return obj


def make_app(target, logpath):
    async def handler(req):
        t_recv = time.perf_counter()
        body = await req.read()
        try:
            parsed = shrink(json.loads(body)) if body else None
        except Exception:
            parsed = "<non-json>"
        sess = req.app["sess"]
        headers = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}
        async with sess.request(req.method, target + req.path_qs, data=body, headers=headers) as r:
            resp = web.StreamResponse(status=r.status, headers={k: v for k, v in r.headers.items()
                                                                  if k.lower() in ("content-type",)})
            await resp.prepare(req)
            t_first, chunks, head = None, 0, b""
            async for chunk in r.content.iter_any():
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
                if len(head) < 4000:
                    head += chunk[:4000 - len(head)]
                await resp.write(chunk)
            await resp.write_eof()
        t_end = time.perf_counter()
        if req.path != "/health" and not req.path.startswith("/metrics"):
            with open(logpath, "a") as f:
                f.write(json.dumps(dict(path=req.path, method=req.method, t_recv=t_recv, t_first=t_first, t_end=t_end,
                                        status=r.status, req=parsed, resp_head=head.decode("utf-8", "replace"),
                                        chunks=chunks)) + "\n")
        return resp

    async def on_start(app):
        app["sess"] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                            timeout=aiohttp.ClientTimeout(total=1500))

    async def on_stop(app):
        await app["sess"].close()

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", handler)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    web.run_app(make_app(a.target.rstrip("/"), a.log), host="127.0.0.1", port=a.listen, print=None)
