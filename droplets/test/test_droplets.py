#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
"""Drive the real droplets server against a scripted stand-in model.

Usage: python3 test/test_droplets.py [path/to/droplets]
Needs Xvfb. Uses only the Python standard library.
"""
import base64, http.client, json, os, re, struct, subprocess, sys, tempfile, threading, time, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "droplets"))
script, seen, delay = [], [], [0.0]


class Model(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        time.sleep(delay[0])
        reply = script.pop(0) if script else "done Nothing left."
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try: self.wfile.write(body)
        except OSError: pass


def start(run, port, mport, *extra):
    os.mkdir(run, 0o700)
    p = subprocess.Popen([BIN, "--port", str(port), "--model-port", str(mport), "--run", run,
                          "--web", os.path.join(HERE, "web"), *extra], stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    m = re.search(r"#([0-9a-f]{32})", line)
    assert m, "server did not start: " + line
    return p, m.group(1)


class Api:
    def __init__(self, port, key): self.port, self.key = port, key

    def raw(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"X-Key": self.key}
        h.update(headers or {})
        c.request(method, path, body=body, headers={k: v for k, v in h.items() if v is not None})
        r = c.getresponse()
        out = (r.status, r.read())
        c.close()
        return out

    def post(self, name, d=0, body="", q=""):
        s, b = self.raw("POST", f"/api/{name}?d={d}{q}", body)
        return s, json.loads(b)

    def state(self, d=0): return json.loads(self.raw("GET", "/api/state")[1])["droplets"][d]

    def until(self, want, d=0, secs=15):
        end = time.time() + secs
        while time.time() < end:
            st = self.state(d)
            if st["state"] == want: return st
            time.sleep(0.05)
        raise AssertionError(f"wanted {want}, have {st}")


def png_size(b):
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    i, data = 8, b""
    while i < len(b):
        n, t = struct.unpack(">I4s", b[i:i + 8])
        assert zlib.crc32(b[i + 4:i + 8 + n]) == struct.unpack(">I", b[i + 8 + n:i + 12 + n])[0], "bad CRC"
        if t == b"IDAT": data += b[i + 8:i + 8 + n]
        i += 12 + n
    assert len(zlib.decompress(data)) == h * (w * 3 + 1)
    return w, h


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name, flush=True)
    if not cond: raise SystemExit(1)


def run(tmp, mport, procs):
    mark = os.path.join(tmp, "opened")
    apps = os.path.join(tmp, "apps")
    with open(apps, "w") as f: f.write(f"one=exec sleep 600\ntwo=touch {mark}; exec sleep 600\n")
    p, key = start(os.path.join(tmp, "a"), 18761, mport, "--apps", apps)
    procs.append(p)
    a = Api(18761, key)

    check("page is served", a.raw("GET", "/")[0] == 200)
    check("no path escape", a.raw("GET", "/../build.sh")[0] == 404)
    check("missing key refused", a.raw("GET", "/api/state", headers={"X-Key": ""})[0] == 401)
    check("wrong key refused", a.raw("POST", "/api/goal?d=0", "x", {"X-Key": "0" * 32})[0] == 401)
    check("foreign host refused", a.raw("GET", "/api/state", headers={"Host": "evil.example"})[0] == 403)
    check("foreign origin refused", a.raw("POST", "/api/stop?d=0", "", {"Origin": "http://evil.example"})[0] == 403)
    check("key file is private", os.stat(os.path.join(tmp, "a", "key")).st_mode & 0o077 == 0)
    check("full frame", png_size(a.raw("GET", "/api/frame?d=0")[1]) == (1024, 640))
    check("quarter frame", png_size(a.raw("GET", "/api/frame?d=0&s=4")[1]) == (256, 160))

    check("hand input works", all(a.post("hand", 0, s)[0] == 200 for s in
          ["click 500 500", "keys  Hi!", "key ctrl+a", "key left", "scroll down 10 10"]))
    check("unknown app refused", a.post("hand", 0, "open sh")[0] == 400)
    check("unknown step refused", a.post("hand", 0, "exec ls")[0] == 400)

    script[:] = ["Sure, here you go:\n```\nclick 250 750 | the box\ntype hello \"you\" |\n```", "done All set."]
    a.post("goal", 0, "say hello")
    st = a.until("done")
    check("plan runs and finishes", st["message"] == "All set." and (st["x"], st["y"]) == (250, 750))
    parts = seen[0]["messages"][1]["content"]
    check("model sees a half-size frame", png_size(base64.b64decode(parts[0]["image_url"]["url"].split(",")[1])) == (512, 320))
    check("model sees earlier steps", 'type hello "you"\n' in seen[1]["messages"][1]["content"][1]["text"])

    check("named droplet gets the task", a.post("goal", 0, "Red, wave")[1]["id"] == 1 and a.state(1)["goal"] == "wave")
    check("part of a word is no name", a.post("goal", 0, "open the shared folder")[1]["id"] == 0)
    a.until("done", 0); a.until("done", 1)

    script[:] = ["click 100 100 | Delete all\ndone Gone."]
    a.post("goal", 0, "tidy up")
    st = a.until("asking")
    check("risky step waits", st["log"] == "")
    a.post("allow")
    check("yes lets it through", "click 100 100" in a.until("done")["log"])
    check("second yes refused", a.post("allow")[0] == 409)

    script[:] = ["click 100 100\ndone"]
    a.post("goal", 0, "Delete everything")
    a.until("asking")
    a.post("stop")
    check("risky goal waits even unlabeled, and no means no", "click" not in a.state()["log"])

    a.post("care", q="&on=1")
    script[:] = ["click 1 1 | a\nclick 2 2 | b\ndone ok"]
    a.post("goal", 0, "two clicks")
    a.until("asking"); a.post("allow")
    check("careful mode asks every step", "click 2 2" in a.until("asking")["message"])
    a.post("stop"); a.post("care", q="&on=0")

    delay[0] = 1.5
    a.post("goal", 0, "slow one")
    a.until("thinking")
    a.post("hand", 0, "click 5 5")
    check("touching the screen takes over", a.state()["state"] == "held")
    delay[0] = 0
    a.post("resume")
    check("carry on finishes", a.until("done")["message"] == "Nothing left.")

    script[:] = ["open two", "done Opened."]
    a.post("goal", 0, "open two")
    a.until("done")
    check("listed app opens", os.path.exists(mark))

    script[:] = ["blah"] * 3
    a.post("goal", 0, "confuse")
    check("nonsense ends in failure", a.until("failed")["message"] == "blah")

    for msgs in ([{"role": "user", "content": "hi"}], [{"content": "hi", "role": "user"}],
                 [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]):
        script[:] = ["done Hello back."]
        s, b = a.raw("POST", "/v1/chat/completions", json.dumps({"model": "droplets", "messages": msgs}),
                     {"X-Key": None, "Authorization": "Bearer " + key})
        check("chat entrance answers", s == 200 and json.loads(b)["choices"][0]["message"]["content"] == "green: Hello back."
              and a.state()["goal"] == "hi")
    s, b = a.raw("POST", "/v1/chat/completions", json.dumps({"stream": True, "messages": [{"role": "user", "content": "hi"}]}))
    check("chat entrance streams", b.startswith(b"data: ") and b.rstrip().endswith(b"[DONE]"))

    p2, key2 = start(os.path.join(tmp, "b"), 18762, mport, "--screens", "1", "--peer", f"attic:18761:{key}")
    procs.append(p2)
    b2 = Api(18762, key2)
    check("peer is listed", b2.state(1)["name"] == "attic" and b2.state(1)["apps"] == "one, two")
    check("peer frame", png_size(b2.raw("GET", "/api/frame?d=1&s=2")[1]) == (512, 320))
    script[:] = ["click 300 400 | far away", "done Reached."]
    b2.post("goal", 0, "attic, click over there")
    b2.until("done", 1)
    check("peer obeys", (a.state()["x"], a.state()["y"]) == (300, 400))
    p.terminate(); p.wait(10)
    b2.post("goal", 1, "anyone home")
    check("lost peer is reported", "could not see" in b2.until("failed", 1)["message"])


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    procs = []
    with tempfile.TemporaryDirectory(prefix="dropt-", dir="/tmp") as tmp:
        try: run(tmp, srv.server_address[1], procs)
        finally:
            for p in procs:
                if p.poll() is None: p.terminate(); p.wait(10)
        left = subprocess.run(["pgrep", "-f", tmp], capture_output=True, text=True).stdout.split()
        check("shutdown leaves no screens behind", not left)
    print("PASS")


main()
