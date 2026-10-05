from regal.node.vllm_metrics import parse_prometheus, snapshot_from

SAMPLE = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 640.0
vllm:prompt_tokens_total{engine="0",model_name="m"} 1200.0
vllm:prompt_tokens_total{engine="1",model_name="m"} 300.0
python_gc_objects_collected_total{generation="0"} 12.0
"""


def test_parse_and_snapshot():
    metrics = parse_prometheus(SAMPLE)
    assert metrics["vllm:prompt_tokens_total"] == 1500.0  # summed over engines
    snap = snapshot_from(metrics)
    assert (snap.running, snap.waiting, snap.kv_cache_usage) == (3.0, 1.0, 0.25)
    assert (snap.prefix_queries, snap.prefix_hits) == (1000.0, 640.0)
    assert snap.generation_tokens is None


def test_legacy_metric_names():
    snap = snapshot_from(parse_prometheus("vllm:gpu_cache_usage_perc 0.5\n"))
    assert snap.kv_cache_usage == 0.5
