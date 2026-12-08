"""Generate grafana/dashboards/paperlens.json (run after editing the panels below).

    python3 infra/local/monitoring/build_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "grafana" / "dashboards" / "paperlens.json"
DS = {"type": "prometheus", "uid": "prometheus"}
RATE = "$__rate_interval"


def q(expr: str, legend: str = "") -> dict:
    return {"expr": expr, "legendFormat": legend, "datasource": DS}


def p95(metric: str, by: str = "") -> str:
    group = f"le{', ' + by if by else ''}"
    return f"histogram_quantile(0.95, sum by ({group}) (rate({metric}_bucket[{RATE}])))"


def p50(metric: str, by: str = "") -> str:
    return p95(metric, by).replace("0.95", "0.5", 1)


class Board:
    def __init__(self) -> None:
        self.panels: list[dict] = []
        self.y = 0
        self.x = 0
        self.row_h = 0

    def row(self, title: str) -> None:
        self._newline()
        self.panels.append({"type": "row", "title": title, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1},
                            "id": len(self.panels) + 1, "panels": []})
        self.y += 1

    def _newline(self) -> None:
        if self.x:
            self.y += self.row_h
            self.x, self.row_h = 0, 0

    def panel(self, title: str, targets: list[dict], *, unit: str = "short", w: int = 8,
              h: int = 7, kind: str = "timeseries", desc: str = "", thresholds=None,
              max_: float | None = None) -> None:
        if self.x + w > 24:
            self._newline()
        defaults: dict = {"unit": unit}
        if max_ is not None:
            defaults["max"] = max_
            defaults["min"] = 0
        if thresholds:
            defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
        if kind == "timeseries":
            defaults["custom"] = {"lineWidth": 2, "fillOpacity": 10, "showPoints": "never"}
        self.panels.append({
            "type": kind, "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": self.x, "y": self.y, "w": w, "h": h},
            "id": len(self.panels) + 1, "targets": targets,
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi"}} if kind == "timeseries" else
                       {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value"},
        })
        self.x += w
        self.row_h = max(self.row_h, h)


b = Board()
GREEN_RED = [{"color": "green", "value": None}, {"color": "orange", "value": 0.7},
             {"color": "red", "value": 0.9}]

b.row("Overview")
b.panel("Questions answered (15m)", [q("sum(increase(paperlens_qa_answers_total[15m]))")],
        kind="stat", w=4, h=4)
b.panel("LLM call p95 (15m)",
        [q('histogram_quantile(0.95, sum by (le) (rate(paperlens_llm_latency_seconds_bucket[15m])))')],
        unit="s", kind="stat", w=4, h=4)
b.panel("LLM fallbacks (15m)",
        [q("sum(increase(paperlens_qa_llm_fallbacks_total[15m]))")], kind="stat", w=4, h=4,
        desc="Answers that fell back to extractive mode because the LLM call failed",
        thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}])
b.panel("5xx (15m)", [q("sum(increase(paperlens_errors5xx_total[15m]))")], kind="stat", w=4, h=4,
        thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}])
b.panel("KV cache used", [q("max(vllm:kv_cache_usage_perc)")], unit="percentunit", kind="gauge",
        w=4, h=4, max_=1, thresholds=GREEN_RED)
b.panel("GPU memory used", [q("max(nvidia_smi_memory_used_bytes / nvidia_smi_memory_total_bytes)")],
        unit="percentunit", kind="gauge", w=4, h=4, max_=1, thresholds=GREEN_RED)

b.row("API (FastAPI backend)")
b.panel("Requests / s by route",
        [q(f"sum by (route) (rate(paperlens_requests_total[{RATE}]))", "{{route}}")], unit="reqps")
b.panel("Request latency by route (p95)",
        [q(p95("paperlens_request_latency_seconds", "route"), "{{route}}")], unit="s")
b.panel("Errors / s", [q(f"sum(rate(paperlens_errors5xx_total[{RATE}]))", "5xx"),
                       q(f"sum(rate(paperlens_errors4xx_total[{RATE}]))", "4xx")], unit="reqps")
b.panel("Retrieval latency", [q(p50("paperlens_retrieval_latency_seconds"), "p50"),
                              q(p95("paperlens_retrieval_latency_seconds"), "p95")], unit="s")
b.panel("Evidence tokens per retrieval",
        [q(f"sum(rate(paperlens_evidence_tokens_total[{RATE}])) / "
           f"sum(rate(paperlens_retrieval_latency_seconds_count[{RATE}]))", "mean")],
        desc="Prompt size driver: prefill time grows with it")
b.panel("QA answers by mode / confidence",
        [q(f"sum by (mode, confidence) (rate(paperlens_qa_answers_total[{RATE}]))",
           "{{mode}} / {{confidence}}")], unit="reqps")

b.row("LLM serving (vLLM)")
b.panel("Time to first token", [q(p50("vllm:time_to_first_token_seconds"), "p50"),
                                q(p95("vllm:time_to_first_token_seconds"), "p95")], unit="s")
b.panel("End-to-end request latency", [q(p50("vllm:e2e_request_latency_seconds"), "p50"),
                                       q(p95("vllm:e2e_request_latency_seconds"), "p95")], unit="s")
b.panel("Queue time (waiting for a slot)", [q(p50("vllm:request_queue_time_seconds"), "p50"),
                                            q(p95("vllm:request_queue_time_seconds"), "p95")],
        unit="s")
b.panel("Requests running / waiting", [q("sum(vllm:num_requests_running)", "running"),
                                       q("sum(vllm:num_requests_waiting)", "waiting")])
b.panel("KV cache usage", [q("max(vllm:kv_cache_usage_perc)", "used")], unit="percentunit",
        max_=1)
b.panel("Token throughput", [q(f"sum(rate(vllm:prompt_tokens_total[{RATE}]))", "prompt (prefill)"),
                             q(f"sum(rate(vllm:generation_tokens_total[{RATE}]))", "generated (decode)")],
        unit="short", desc="tokens per second")
b.panel("Finished requests by reason",
        [q(f"sum by (finished_reason) (rate(vllm:request_success_total[{RATE}]))",
           "{{finished_reason}}")], unit="reqps",
        desc="'length' means the max_tokens cap was hit: a runaway generation")
b.panel("Inter-token latency (decode)", [q(p50("vllm:inter_token_latency_seconds"), "p50"),
                                         q(p95("vllm:inter_token_latency_seconds"), "p95")],
        unit="s")
b.panel("Prefix cache hit rate",
        [q(f"sum(rate(vllm:prefix_cache_hits_total[{RATE}])) / "
           f"sum(rate(vllm:prefix_cache_queries_total[{RATE}]))", "hit rate")],
        unit="percentunit", max_=1)

b.row("Embeddings (ONNX Runtime, CPU)")
b.panel("Embedding requests / s", [q(f"sum by (status) (rate(embed_requests_total[{RATE}]))",
                                     "{{status}}")], unit="reqps")
b.panel("Embedding latency", [q(p50("embed_request_seconds"), "p50"),
                              q(p95("embed_request_seconds"), "p95")], unit="s")
b.panel("Texts embedded / s", [q(f"sum(rate(embed_inputs_total[{RATE}]))", "texts"),
                               q(f"sum(rate(embed_truncated_total[{RATE}]))", "truncated")])

b.row("GPU")
b.panel("GPU memory", [q("nvidia_smi_memory_used_bytes", "used"),
                       q("nvidia_smi_memory_total_bytes", "total")], unit="bytes")
b.panel("GPU utilization", [q("nvidia_smi_utilization_gpu_ratio", "util")], unit="percentunit",
        max_=1)
b.panel("Power and temperature", [q("nvidia_smi_power_draw_watts", "power W"),
                                  q("nvidia_smi_temperature_gpu", "temp °C")])

dashboard = {
    "uid": "paperlens", "title": "PaperLens", "tags": ["paperlens"], "timezone": "browser",
    "schemaVersion": 39, "version": 1, "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"}, "panels": b.panels,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dashboard, indent=2) + "\n")
print(f"wrote {OUT} ({len(b.panels)} panels)")
