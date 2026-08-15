import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from creativecheck import checks
from creativecheck.pipeline import Analyzer
from creativecheck.queue import WorkQueue
from creativecheck.synth import blurred, make_creative
from creativecheck.worker import process
from tests.conftest import png

H = {"x-admin-token": "tok"}


def check(client, im, **form):
    return client.post("/v1/check", files={"file": ("a.png", png(im))}, data=form)


def test_healthz_and_metrics(client):
    assert client.get("/healthz").json()["status"] == "ok"
    check(client, make_creative(1, False))
    m = client.get("/metrics").text
    assert "cc_verdicts_total" in m and "cc_queue_depth" in m and "cc_check_latency_seconds_bucket" in m


def test_verdict_records_versions_and_is_retrievable(client):
    r = check(client, make_creative(2, False)).json()
    assert r["model_version"].startswith("creativecheck-v1+") and r["policy_version"] >= 1
    got = client.get(f"/v1/verdicts/{r['id']}").json()
    assert got["model_version"] == r["model_version"] and got["policy_id"] == "default"


def test_policy_change_changes_verdict_without_restart(client):
    im = make_creative(21, False)  # 300x250 clean
    assert check(client, im, policy_id="default").json()["decision"] == "approve"
    cfg = client.get("/v1/policies/default").json()["config"]
    cfg["defaults"]["min_width"] = 1000  # demand bigger creatives
    cfg["defaults"]["duplicate_action"] = "off"
    r = client.put("/v1/policies/default", json=cfg, headers=H)
    assert r.status_code == 200 and r.json()["version"] == 2
    v = check(client, im, policy_id="default").json()
    assert v["decision"] == "reject" and v["policy_version"] == 2
    assert v["reasons"][0]["code"] == "low_resolution"


def test_policy_put_needs_token_and_validates(client):
    assert client.put("/v1/policies/x", json={}).status_code == 401
    bad = {"defaults": {"unsafe_review": 0.9, "unsafe_reject": 0.1}}
    assert client.put("/v1/policies/x", json=bad, headers=H).status_code == 422
    assert client.put("/v1/policies/x", json={"defaults": {"nope": 1}}, headers=H).status_code == 422


def test_placement_aspect_and_advertiser_override(client):
    cfg = {"defaults": {"duplicate_action": "off"},
           "placements": {"banner": {"aspect_ratio": 1.2, "aspect_action": "reject"}},
           "advertisers": {"lenient": {"aspect_action": "off"}}}  # fmt: skip
    client.put("/v1/policies/p", json=cfg, headers=H)
    wide = make_creative(30, False, 400, 100)
    assert check(client, wide, policy_id="p", placement="banner").json()["decision"] == "reject"
    ok = check(client, wide, policy_id="p", placement="banner", advertiser_id="lenient").json()
    assert ok["decision"] == "approve"
    assert check(client, wide, policy_id="p", placement="nope").status_code == 422
    assert check(client, wide, policy_id="missing").status_code == 404


def test_flagged_image_gets_non_approve_and_kids_is_stricter(client):
    im = make_creative(31, True)
    d = check(client, im, policy_id="default").json()
    k = check(client, make_creative(32, True), policy_id="kids").json()
    assert d["scores"]["unsafe_score"] > 0.5 and d["decision"] in ("review", "reject")
    assert k["decision"] in ("review", "reject")


def test_blur_rule(client):
    cfg = {"defaults": {"unsafe_review": 1.0, "unsafe_reject": 1.0, "blur_min": 5.0,
                        "blur_action": "reject", "duplicate_action": "off"}}  # model off: isolate the blur rule
    client.put("/v1/policies/b", json=cfg, headers=H)
    sharp = make_creative(40, False, text=True)
    assert check(client, sharp, policy_id="b").json()["decision"] == "approve"
    r = check(client, blurred(sharp, 4), policy_id="b").json()
    assert "blurry" in [x["code"] for x in r["reasons"]]


def test_duplicate_detection(client):
    im = make_creative(50, False)
    first = check(client, im, policy_id="default").json()
    second = check(client, im.resize((600, 500)), policy_id="default").json()
    assert "near_duplicate" in [x["code"] for x in second["reasons"]]
    assert second["decision"] == "review" and first["id"] in second["reasons"][0]["detail"]


def test_claims_check_reports_skip_without_ocr(client):
    cfg = {"defaults": {"banned_phrases": ["guaranteed cure"], "duplicate_action": "off"}}
    client.put("/v1/policies/c", json=cfg, headers=H)
    r = check(client, make_creative(60, False), policy_id="c").json()
    assert r["checks_skipped"] == ["claims_ocr"]


def test_claims_check_with_fake_ocr(client):
    class Fake:
        def read(self, rgb):
            return "Buy now: GUARANTEED CURE inside"

    client.app.state.an.ocr = Fake()
    cfg = {"defaults": {"banned_phrases": ["guaranteed cure"], "duplicate_action": "off"}}
    client.put("/v1/policies/c", json=cfg, headers=H)
    r = check(client, make_creative(61, False), policy_id="c").json()
    assert r["decision"] == "reject" and r["reasons"][0]["code"] == "disallowed_claim"


def test_review_loop(client):
    cfg = {"defaults": {"min_width": 1000, "resolution_action": "review", "duplicate_action": "off"}}
    client.put("/v1/policies/r", json=cfg, headers=H)
    v = check(client, make_creative(70, False), policy_id="r").json()
    assert v["decision"] == "review"
    assert v["id"] in [p["id"] for p in client.get("/v1/reviews/pending").json()]
    body = {"decision": "approve", "reviewer": "ann", "note": "fine"}
    assert client.post(f"/v1/reviews/{v['id']}", json=body).status_code == 401
    assert client.post(f"/v1/reviews/{v['id']}", json=body, headers=H).status_code == 201
    assert client.post(f"/v1/reviews/{v['id']}", json=body, headers=H).status_code == 409
    assert v["id"] not in [p["id"] for p in client.get("/v1/reviews/pending").json()]
    exp = client.get("/v1/reviews/export", headers=H).json()
    assert exp[0]["label"] == "approve" and "unsafe_score" in exp[0]["scores"]
    open_cfg = {"defaults": {"unsafe_review": 1.0, "unsafe_reject": 1.0, "duplicate_action": "off"}}
    client.put("/v1/policies/open", json=open_cfg, headers=H)
    ok = check(client, make_creative(71, False), policy_id="open").json()
    assert ok["decision"] == "approve"
    assert client.post(f"/v1/reviews/{ok['id']}", json=body, headers=H).status_code == 409
    assert client.post("/v1/reviews/nope", json=body, headers=H).status_code == 404


def run_worker_once(client, settings, redis_fake):
    an: Analyzer = client.app.state.an
    q = WorkQueue(redis_fake, settings.worker_id)
    while True:
        taken = q.take(settings.batch_size, settings.batch_wait_ms, block_s=0.1)
        if not taken:
            return
        process(an, q, settings, taken)


def test_batch_flow_with_webhook_and_malformed_item(client, settings, redis_fake):
    got = []

    class Hook(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.headers["x-creativecheck-signature"], self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    files = [("files", (f"{i}.png", png(make_creative(100 + i, i % 2 == 1)))) for i in range(5)]
    files.append(("files", ("bad.png", b"garbage")))
    r = client.post("/v1/batches", files=files, data={"webhook_url": f"http://127.0.0.1:{srv.server_port}/h"})
    assert r.status_code == 202
    bid = r.json()["batch_id"]
    assert client.get(f"/v1/batches/{bid}").json()["status"] == "processing"
    assert client.app.state.q.depth() == 6
    run_worker_once(client, settings, redis_fake)
    b = client.get(f"/v1/batches/{bid}").json()
    assert b["status"] == "complete" and b["done"] == 6
    assert [i["status"] for i in b["items"]].count("error") == 1
    assert all("model_version" in i for i in b["items"] if i["status"] == "done")
    time.sleep(0.2)
    assert len(got) == 1  # exactly one webhook
    sig, body = got[0]
    from creativecheck.webhook import sign

    assert sig == sign(settings.webhook_secret, body) and json.loads(body)["id"] == bid
    assert client.get(f"/v1/batches/{bid}").json()["webhook_status"] == "delivered"
    srv.shutdown()


def test_batch_limits_and_ssrf(client):
    one = ("files", ("a.png", png(make_creative(1, False))))
    assert client.post("/v1/batches", files=[one], data={"policy_id": "zzz"}).status_code == 404
    assert client.post("/v1/batches", files=[one], data={"webhook_url": "ftp://x"}).status_code == 422
    client.app.state.an.s.allow_private_webhooks = False
    r = client.post("/v1/batches", files=[one], data={"webhook_url": "http://127.0.0.1:9/h"})
    assert r.status_code == 422 and "private" in r.json()["detail"]
    assert client.get("/v1/batches/nope").status_code == 404


def test_queue_recovers_unacked_items(redis_fake):
    q = WorkQueue(redis_fake, "wX")
    q.put("a", b"1")
    q.put("b", b"2")
    assert [i for i, _ in q.take(1, 1, 0.1)] == ["a"]  # crash before ack
    q2 = WorkQueue(redis_fake, "wX")
    assert q2.recover() == 1 and q2.depth() == 2
    ids = [i for i, _ in q2.take(10, 5, 0.1)]
    assert sorted(ids) == ["a", "b"]  # micro-batch of 2 in one take


def test_ocr_off_returns_none():
    assert checks.make_ocr("off") is None
