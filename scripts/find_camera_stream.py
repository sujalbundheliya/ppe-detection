"""Ask an ONVIF camera for its RTSP stream URLs and check that each one opens.

The password is typed at a prompt (not shown, not saved) and masked in all output.

    python scripts/find_camera_stream.py 192.168.1.89 --port 8888 --user admin
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import getpass
import hashlib
import os
import re
import sys
import urllib.parse
import urllib.request

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2  # noqa: E402  (after setting the FFmpeg options)


def soap(url: str, body: str, user: str, pwd: str) -> str:
    nonce = os.urandom(16)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + pwd.encode()).digest()).decode()
    env = f"""<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
 xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema">
<s:Header><Security s:mustUnderstand="1" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">
<UsernameToken><Username>{user}</Username>
<Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password>
<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">{base64.b64encode(nonce).decode()}</Nonce>
<Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created>
</UsernameToken></Security></s:Header><s:Body>{body}</s:Body></s:Envelope>"""
    req = urllib.request.Request(url, data=env.encode(), headers={"Content-Type": "application/soap+xml"})
    try:
        return urllib.request.urlopen(req, timeout=8).read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        reason = re.search(r"<[^>]*Text[^>]*>([^<]+)<", text)
        raise SystemExit(f"Camera refused the request (HTTP {e.code}): {reason.group(1) if reason else 'check user/password'}")


def mask(url: str) -> str:
    return re.sub(r"(//)[^/@]+@", r"\1***@", url)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ip")
    ap.add_argument("--port", type=int, default=8888, help="ONVIF port")
    ap.add_argument("--user", default="admin")
    a = ap.parse_args()
    pwd = os.environ.get("CAM_PASS") or getpass.getpass(f"Camera password for {a.user}: ")
    svc = f"http://{a.ip}:{a.port}/onvif/device_service"

    profiles = soap(svc, "<trt:GetProfiles/>", a.user, pwd)
    tokens = re.findall(r'Profiles[^>]*token="([^"]+)"', profiles)
    if not tokens:
        raise SystemExit("No media profiles returned. Is the ONVIF port right?")
    print(f"Found {len(tokens)} stream profile(s): {', '.join(tokens)}\n")

    for tok in tokens:
        resp = soap(svc, f"""<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>
<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup>
<trt:ProfileToken>{tok}</trt:ProfileToken></trt:GetStreamUri>""", a.user, pwd)
        m = re.search(r"<[^>]*Uri>([^<]+)<", resp)
        if not m:
            print(f"[{tok}] no URI returned")
            continue
        uri = m.group(1).replace("&amp;", "&")
        p = urllib.parse.urlsplit(uri)
        cred = f"{urllib.parse.quote(a.user, safe='')}:{urllib.parse.quote(pwd, safe='')}@"
        # Some firmware reports a wrong/internal IP (e.g. 192.168.88.1), so always use the one we reached.
        port = p.port or 554
        full = urllib.parse.urlunsplit((p.scheme, f"{cred}{a.ip}:{port}", p.path, p.query, ""))
        cap = cv2.VideoCapture(
            full, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000]
        )
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok:
            h, w = frame.shape[:2]
            print(f"[{tok}] OK   {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps  {mask(full)}")
        else:
            print(f"[{tok}] FAIL could not read a frame  {mask(full)}")
        cap.release()


if __name__ == "__main__":
    sys.exit(main())
