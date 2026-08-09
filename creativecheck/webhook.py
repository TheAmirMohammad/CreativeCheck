import hashlib
import hmac
import ipaddress
import json
import socket
import time
from urllib.parse import urlparse

import httpx

from creativecheck import metrics


def check_url(url: str, allow_private: bool) -> None:
    """Reject non-http(s) and (unless allowed) private/loopback targets: webhooks are an SSRF vector.
    ponytail: resolves once at check time; DNS rebinding between check and send is not handled."""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("webhook_url must be http(s)")
    if allow_private:
        return
    for info in socket.getaddrinfo(u.hostname, u.port or 80, proto=socket.IPPROTO_TCP):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("webhook_url resolves to a private address")


def sign(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def deliver(url: str, payload: dict, secret: str, allow_private: bool, tries: int = 3) -> str:
    body = json.dumps(payload, sort_keys=True).encode()
    for n in range(tries):
        try:
            check_url(url, allow_private)
            r = httpx.post(url, content=body, timeout=5, follow_redirects=False,
                           headers={"content-type": "application/json", "x-creativecheck-signature": sign(secret, body)})  # fmt: skip
            if r.status_code < 300:
                metrics.WEBHOOKS.labels("ok").inc()
                return "delivered"
        except (httpx.HTTPError, ValueError, OSError):
            pass
        time.sleep(0.2 * 2**n)
    metrics.WEBHOOKS.labels("failed").inc()
    return "failed"
