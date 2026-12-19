"""SENTINEL 3D Vercel gateway.

Vercel hosts this lightweight API gateway. The long-running AI engine stays on a
persistent container and is reached using BACKEND_URL + BACKEND_API_KEY.
"""
from __future__ import annotations

import os
from typing import Iterable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response, StreamingResponse

app = FastAPI(title="SENTINEL 3D API Gateway", docs_url=None, redoc_url=None)

_origins = [x.strip() for x in os.getenv("FRONTEND_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    allow_credentials=False,
)

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}
FORWARD_REQUEST_HEADERS = {"content-type", "accept", "range", "if-none-match", "if-modified-since"}
FORWARD_RESPONSE_HEADERS = {
    "content-type", "content-disposition", "cache-control", "etag", "last-modified",
    "content-range", "accept-ranges",
}


@app.get("/_gateway/health")
async def gateway_health():
    return {"ok": True, "service": "sentinel-vercel-gateway"}


async def _forward(path: str, request: Request):
    backend_url = os.getenv("BACKEND_URL", "").strip().rstrip("/")
    backend_key = os.getenv("BACKEND_API_KEY", "").strip()
    if not backend_url or not backend_key:
        raise HTTPException(
            status_code=503,
            detail="Set BACKEND_URL and BACKEND_API_KEY in the Vercel project environment variables.",
        )

    query = request.url.query
    target = f"{backend_url}/{path}" if path else f"{backend_url}/"
    if query:
        target = f"{target}?{query}"

    headers = {k: v for k, v in request.headers.items() if k.lower() in FORWARD_REQUEST_HEADERS}
    headers["x-sentinel-api-key"] = backend_key
    body = await request.body()
    timeout = httpx.Timeout(connect=12.0, read=None, write=60.0, pool=12.0)
    client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
    try:
        upstream_request = client.build_request(
            method=request.method,
            url=target,
            headers=headers,
            content=body if body else None,
        )
        upstream = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"AI backend is unavailable: {exc.__class__.__name__}") from exc

    response_headers = {
        k: v for k, v in upstream.headers.items()
        if k.lower() in FORWARD_RESPONSE_HEADERS and k.lower() not in HOP_BY_HOP
    }
    media_type = upstream.headers.get("content-type", "")

    # Keep MJPEG streaming supported as a passthrough, but Vercel's function duration
    # means it is not an unlimited stream. The browser integration uses snapshots instead.
    if media_type.startswith("multipart/x-mixed-replace"):
        async def stream_body():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()
        return StreamingResponse(stream_body(), status_code=upstream.status_code, headers=response_headers)

    try:
        data = await upstream.aread()
        return Response(content=data, status_code=upstream.status_code, headers=response_headers)
    finally:
        await upstream.aclose()
        await client.aclose()


@app.api_route("/", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_root(request: Request):
    return await _forward("", request)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_all(path: str, request: Request):
    return await _forward(path, request)
