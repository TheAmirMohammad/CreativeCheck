from prometheus_client import Counter, Gauge, Histogram

REQ_LATENCY = Histogram(
    "cc_check_latency_seconds", "End-to-end latency of POST /v1/check",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)  # fmt: skip
VERDICTS = Counter("cc_verdicts_total", "Verdicts issued", ["decision", "source"])
REJECTED_INPUT = Counter("cc_rejected_input_total", "Inputs rejected before analysis", ["code"])
QUEUE_DEPTH = Gauge("cc_queue_depth", "Items waiting in the batch queue")
INFER_BATCH = Histogram(
    "cc_inference_batch_size", "Images per ONNX Runtime call", buckets=(1, 2, 4, 8, 16, 32, 64)
)
INFER_LATENCY = Histogram(
    "cc_inference_seconds", "ONNX Runtime call latency", buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25)
)  # fmt: skip
WEBHOOKS = Counter("cc_webhook_total", "Webhook deliveries", ["outcome"])
