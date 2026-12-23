#!/usr/bin/env python3
"""
Transparent NPU proxy for EmbeddingGemma-2 llama-server on Snapdragon 8 Gen 3.
- Listens on 0.0.0.0:18080, forwards to 127.0.0.1:18081
- Serializes NPU requests (lock) for -np 1 HTP0 stability
- Monitors MemAvailable (< MEM_THRESHOLD_MB) & backend failures -> auto-restarts
  embeddinggemma2-llama.service (~2s) and transparently retries the request
- Automatically tracks backend's dynamic media_marker across restarts:
  * Rewrites "<__media__>" or stale "<__media_...__>" to the live marker
  * Accepts OpenAI-style multimodal content lists (image_url / text)
  * Accepts shorthand {"images": [b64, ...], "text": "..."}
- Exposes OpenAPI 3.0.3 spec (/openapi.json) and Swagger UI (/docs)
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN_HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "18080"))
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:18081")
BACKEND_SVC = os.environ.get("BACKEND_SVC", "embeddinggemma2-llama.service")
MEM_THRESHOLD_MB = int(os.environ.get("MEM_THRESHOLD_MB", "2000"))
REQ_TIMEOUT_S = int(os.environ.get("REQ_TIMEOUT_S", "120"))

MARKER_RE = re.compile(r"<__media(?:_[A-Za-z0-9]+)?__>")
DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)

npu_lock = threading.Lock()
state = {
    "marker": None,
    "requests": 0,
    "restarts": 0,
    "last_restart_ts": None,
    "last_restart_reason": None,
}

OPENAPI_SPEC = {
    "openapi": "3.0.3",
    "info": {
        "title": "EmbeddingGemma-2 NPU Multimodal Embedding Proxy",
        "version": "1.0.0",
        "description": (
            "Snapdragon 8 Gen 3 (Hexagon HTP0) transparent proxy for `google/embeddinggemma-2` (Q8_0, 768-dim L2-normalized vectors, MRL 768/512/256/128).\n\n"
            "Key features:\n"
            "- Automatic memory guard (`MemAvailable < 2000 MB`) & transparent backend auto-restart + request retry\n"
            "- Automatic dynamic `media_marker` tracking (clients can always use `<__media__>`, OpenAI `image_url`, or `images` shorthand)\n"
            "- Serialized NPU request queue for `-np 1` stability\n"
            "- Supports text, single image, and multi-frame video (up to ~16-20 frames per call at `140` max tokens/frame; JPEG/PNG recommended)"
        ),
    },
    "paths": {
        "/v1/embeddings": {
            "post": {
                "summary": "Generate text, image, or multi-frame video embeddings (768-dim)",
                "description": (
                    "Supports 4 input formats:\n"
                    "1. **Plain text**: `{\"input\": \"security camera footage\"}`\n"
                    "2. **Video/Image shorthand**: `{\"images\": [\"<b64_jpg_1>\", \"<b64_jpg_2>\"], \"text\": \"optional\"}`\n"
                    "3. **OpenAI multimodal list**: `{\"input\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,...\"}}, {\"type\": \"text\", \"text\": \"optional\"}]}`\n"
                    "4. **llama.cpp native**: `{\"input\": {\"prompt_string\": \"<__media__><__media__>\", \"multimodal_data\": [\"<b64_1>\", \"<b64_2>\"]}}`"
                ),
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "oneOf": [
                                    {"$ref": "#/components/schemas/TextEmbeddingRequest"},
                                    {"$ref": "#/components/schemas/ImagesShorthandRequest"},
                                    {"$ref": "#/components/schemas/OpenAIMultimodalRequest"},
                                    {"$ref": "#/components/schemas/LlamaNativeMultimodalRequest"},
                                ]
                            },
                            "examples": {
                                "text": {
                                    "summary": "Text query embedding",
                                    "value": {"input": "security camera CCTV surveillance footage"},
                                },
                                "video_shorthand": {
                                    "summary": "Multi-frame video / image shorthand",
                                    "value": {
                                        "images": ["<base64_jpeg_frame1>", "<base64_jpeg_frame2>"],
                                        "text": "",
                                    },
                                },
                                "openai_image_url": {
                                    "summary": "OpenAI-style multimodal image_url",
                                    "value": {
                                        "input": [
                                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<base64_jpeg>"}},
                                            {"type": "text", "text": "street camera at night"},
                                        ]
                                    },
                                },
                                "llama_native": {
                                    "summary": "llama.cpp native prompt_string + multimodal_data",
                                    "value": {
                                        "input": {
                                            "prompt_string": "<__media__>",
                                            "multimodal_data": ["<base64_jpeg>"],
                                        }
                                    },
                                },
                            },
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": "768-dimensional L2-normalized embedding vector(s)",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/EmbeddingResponse"}
                            }
                        },
                    },
                    "400": {"description": "Invalid request payload"},
                    "502": {"description": "Backend failed after automatic restart retry"},
                },
            }
        },
        "/health": {
            "get": {
                "summary": "Health check with memory & restart stats",
                "responses": {
                    "200": {
                        "description": "Healthy",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "status": {"type": "string", "example": "ok"},
                                        "backend": {"type": "string", "example": "ok"},
                                        "mem_available_mb": {"type": "integer", "example": 5140},
                                        "mem_threshold_mb": {"type": "integer", "example": 2000},
                                        "requests": {"type": "integer", "example": 42},
                                        "restarts": {"type": "integer", "example": 0},
                                    },
                                }
                            }
                        },
                    },
                    "503": {"description": "Backend degraded"},
                },
            }
        },
        "/proxy/stats": {
            "get": {
                "summary": "Detailed proxy statistics & current backend media_marker",
                "responses": {
                    "200": {
                        "description": "Proxy runtime statistics",
                        "content": {"application/json": {"schema": {"type": "object"}}},
                    }
                },
            }
        },
        "/proxy/restart": {
            "post": {
                "summary": "Manually restart the underlying HTP0 llama-server backend",
                "responses": {
                    "200": {
                        "description": "Backend restarted",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "restarted": {"type": "boolean"},
                                        "marker": {"type": "string"},
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/v1/models": {
            "get": {
                "summary": "List loaded model metadata (proxied from llama-server)",
                "responses": {"200": {"description": "OpenAI-compatible models list"}},
            }
        },
        "/props": {
            "get": {
                "summary": "Server properties and modalities (proxied from llama-server)",
                "responses": {"200": {"description": "llama-server properties"}},
            }
        },
    },
    "components": {
        "schemas": {
            "TextEmbeddingRequest": {
                "type": "object",
                "required": ["input"],
                "properties": {
                    "model": {"type": "string", "example": "embeddinggemma-2"},
                    "input": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ]
                    },
                },
            },
            "ImagesShorthandRequest": {
                "type": "object",
                "required": ["images"],
                "properties": {
                    "images": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Base64-encoded JPEG/PNG frames (raw base64 or data URI)",
                    },
                    "text": {"type": "string", "description": "Optional accompanying text"},
                },
            },
            "OpenAIMultimodalRequest": {
                "type": "object",
                "required": ["input"],
                "properties": {
                    "input": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": ["text", "image_url", "input_image", "input_audio"]},
                                "text": {"type": "string"},
                                "image_url": {
                                    "type": "object",
                                    "properties": {"url": {"type": "string"}},
                                },
                            },
                        },
                    }
                },
            },
            "LlamaNativeMultimodalRequest": {
                "type": "object",
                "required": ["input"],
                "properties": {
                    "input": {
                        "type": "object",
                        "required": ["prompt_string", "multimodal_data"],
                        "properties": {
                            "prompt_string": {"type": "string", "example": "<__media__>"},
                            "multimodal_data": {"type": "array", "items": {"type": "string"}},
                        },
                    }
                },
            },
            "EmbeddingResponse": {
                "type": "object",
                "properties": {
                    "object": {"type": "string", "example": "list"},
                    "model": {"type": "string"},
                    "data": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "object": {"type": "string", "example": "embedding"},
                                "index": {"type": "integer", "example": 0},
                                "embedding": {"type": "array", "items": {"type": "number"}},
                            },
                        },
                    },
                    "usage": {
                        "type": "object",
                        "properties": {
                            "prompt_tokens": {"type": "integer"},
                            "total_tokens": {"type": "integer"},
                        },
                    },
                },
            },
        }
    },
}

DOCS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>EmbeddingGemma-2 NPU Proxy — OpenAPI Docs</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
  <style>body { margin: 0; background: #fafafa; }</style>
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    window.onload = function() {
      if (window.SwaggerUIBundle) {
        SwaggerUIBundle({
          url: '/openapi.json',
          dom_id: '#swagger-ui',
          presets: [SwaggerUIBundle.presets.apis],
          layout: 'BaseLayout'
        });
      } else {
        document.getElementById('swagger-ui').innerHTML =
          '<pre style="padding:24px">Swagger UI CDN unreachable; view raw OpenAPI JSON at <a href="/openapi.json">/openapi.json</a></pre>';
      }
    };
  </script>
</body>
</html>
"""


def get_mem_available_mb() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 9999


def backend_health(timeout=2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{BACKEND_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def refresh_marker(timeout=5.0) -> str:
    with urllib.request.urlopen(f"{BACKEND_URL}/props", timeout=timeout) as r:
        props = json.loads(r.read().decode("utf-8"))
    marker = props.get("media_marker") or "<__media__>"
    state["marker"] = marker
    return marker


def restart_backend(reason: str) -> bool:
    print(f"[proxy] restarting {BACKEND_SVC}: {reason}", flush=True)
    state["restarts"] += 1
    state["last_restart_ts"] = time.time()
    state["last_restart_reason"] = reason
    state["marker"] = None
    try:
        subprocess.run(["systemctl", "restart", BACKEND_SVC], check=False, timeout=20)
    except Exception as e:
        print(f"[proxy] systemctl restart error: {e}", flush=True)
    for _ in range(30):
        if backend_health(timeout=1.5):
            try:
                m = refresh_marker(timeout=3.0)
                print(f"[proxy] backend ready, new marker={m}, mem={get_mem_available_mb()}MB", flush=True)
                return True
            except Exception:
                pass
        time.sleep(0.5)
    print("[proxy] backend failed to recover within 15s", flush=True)
    return False


def ensure_backend_ready():
    mem_mb = get_mem_available_mb()
    if mem_mb < MEM_THRESHOLD_MB:
        restart_backend(f"MemAvailable={mem_mb}MB < {MEM_THRESHOLD_MB}MB")
        return
    if not backend_health(timeout=2.0):
        restart_backend("backend health check failed")
        return
    if not state["marker"]:
        try:
            refresh_marker(timeout=3.0)
        except Exception:
            restart_backend("failed to fetch /props media_marker")


def strip_data_uri(s: str) -> str:
    return DATA_URI_RE.sub("", s.strip())


def normalize_mm_item(item, marker: str):
    if isinstance(item, str):
        return MARKER_RE.sub(marker, item)
    if isinstance(item, dict):
        if "prompt_string" in item:
            out = dict(item)
            out["prompt_string"] = MARKER_RE.sub(marker, str(out["prompt_string"]))
            if "multimodal_data" in out and isinstance(out["multimodal_data"], list):
                out["multimodal_data"] = [strip_data_uri(x) for x in out["multimodal_data"]]
            return out
        return item
    if isinstance(item, list) and item and isinstance(item[0], dict) and "type" in item[0]:
        parts = []
        mm_data = []
        for elem in item:
            etype = elem.get("type")
            if etype == "text":
                parts.append(str(elem.get("text", "")))
            elif etype in ("image_url", "input_image"):
                url = elem.get("image_url", {})
                if isinstance(url, dict):
                    url = url.get("url", "")
                mm_data.append(strip_data_uri(str(url)))
                parts.append(marker)
            elif etype == "input_audio":
                audio = elem.get("input_audio", {})
                if isinstance(audio, dict) and "data" in audio:
                    mm_data.append(strip_data_uri(str(audio["data"])))
                    parts.append(marker)
        if mm_data:
            return {"prompt_string": "".join(parts), "multimodal_data": mm_data}
        return "".join(parts)
    return item


def rewrite_embedding_payload(raw_body: bytes, marker: str) -> bytes:
    try:
        data = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body
    if not isinstance(data, dict):
        return raw_body

    if "images" in data and isinstance(data["images"], list) and "input" not in data and "content" not in data:
        imgs = [strip_data_uri(x) for x in data.pop("images")]
        txt = str(data.pop("text", ""))
        data["input"] = {
            "prompt_string": (marker * len(imgs)) + txt,
            "multimodal_data": imgs,
        }

    for key in ("input", "content"):
        if key in data:
            val = data[key]
            if isinstance(val, list) and val and not (isinstance(val[0], dict) and "type" in val[0]) and not isinstance(val[0], int):
                data[key] = [normalize_mm_item(x, marker) for x in val]
            else:
                data[key] = normalize_mm_item(val, marker)

    return json.dumps(data).encode("utf-8")


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_bytes(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict):
        self._send_bytes(code, "application/json", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _forward_raw(self, method: str, path: str, body, headers: dict):
        req = urllib.request.Request(f"{BACKEND_URL}{path}", data=body, method=method)
        for k, v in headers.items():
            kl = k.lower()
            if kl in ("host", "content-length", "connection", "transfer-encoding"):
                continue
            req.add_header(k, v)
        if body is not None:
            req.add_header("Content-Length", str(len(body)))
        with urllib.request.urlopen(req, timeout=REQ_TIMEOUT_S) as resp:
            return resp.status, resp.headers.get("Content-Type", "application/json"), resp.read()

    def _handle(self, method: str):
        path_only = self.path.split("?")[0]

        if method == "GET" and path_only == "/openapi.json":
            self._send_json(200, OPENAPI_SPEC)
            return

        if method == "GET" and path_only in ("/docs", "/docs/"):
            self._send_bytes(200, "text/html; charset=utf-8", DOCS_HTML.encode("utf-8"))
            return

        if path_only == "/health":
            ok = backend_health(timeout=2.0)
            self._send_json(200 if ok else 503, {
                "status": "ok" if ok else "degraded",
                "backend": "ok" if ok else "down",
                "mem_available_mb": get_mem_available_mb(),
                "mem_threshold_mb": MEM_THRESHOLD_MB,
                "requests": state["requests"],
                "restarts": state["restarts"],
            })
            return

        if path_only == "/proxy/stats":
            self._send_json(200, {
                **state,
                "mem_available_mb": get_mem_available_mb(),
                "mem_threshold_mb": MEM_THRESHOLD_MB,
            })
            return

        if path_only == "/proxy/restart" and method == "POST":
            with npu_lock:
                ok = restart_backend("manual /proxy/restart")
            self._send_json(200 if ok else 500, {"restarted": ok, "marker": state["marker"]})
            return

        clen = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(clen) if clen > 0 else None
        is_embed = method == "POST" and path_only in ("/v1/embeddings", "/embedding", "/embeddings")

        with npu_lock:
            state["requests"] += 1
            ensure_backend_ready()
            last_err = None
            for attempt in range(2):
                marker = state["marker"] or "<__media__>"
                send_body = rewrite_embedding_payload(raw_body, marker) if (is_embed and raw_body) else raw_body
                try:
                    code, ctype, resp_body = self._forward_raw(method, self.path, send_body, dict(self.headers))
                    self._send_bytes(code, ctype, resp_body)
                    return
                except urllib.error.HTTPError as e:
                    err_body = e.read()
                    if e.code >= 500 and attempt == 0:
                        last_err = f"HTTP {e.code}: {err_body[:200]!r}"
                        restart_backend(f"backend 5xx on {self.path}: {e.code}")
                        continue
                    self._send_bytes(e.code, e.headers.get("Content-Type", "application/json"), err_body)
                    return
                except Exception as e:
                    last_err = str(e)
                    if attempt == 0:
                        restart_backend(f"backend error on {self.path}: {e}")
                        continue
            self._send_json(502, {"error": {"message": f"proxy backend failure: {last_err}", "type": "proxy_error"}})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


if __name__ == "__main__":
    print(f"[proxy] starting on {LISTEN_HOST}:{LISTEN_PORT} -> {BACKEND_URL} (mem guard < {MEM_THRESHOLD_MB}MB)", flush=True)
    with npu_lock:
        ensure_backend_ready()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    srv.serve_forever()
