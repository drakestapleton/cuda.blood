#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
"""Drive the Mac bar against a scripted stand-in for the Spark half.

Usage: python3 test/test_bar.py [path/to/bar]
Runs on a Mac. The windows stay invisible and only the built-in practice window is touched.
"""
import os, subprocess, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "out", "bar"))
KEY = "ab" * 16
script, seen, passed = [], [], [0]


class Brain(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        name = self.path.split("/")[-1]
        code = 200
        if self.headers.get("X-Key") != KEY: code, out = 401, "Wrong key."
        elif name == "hello": out = "voice"
        elif name == "stop": out = "ok\n"; seen.append((name, ""))
        else:
            seen.append((name, body.decode("latin-1")))
            out = script.pop(0) if script else "fail\nscript ran out"
            if isinstance(out, tuple): code, out = out
        data = out.encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def check(what, got, want):
    if got != want:
        print(f"FAIL {what}: got {got!r}, wanted {want!r}\n{seen}"); sys.exit(1)
    passed[0] += 1


def run(answers, *args, key=KEY):
    script[:] = answers; seen.clear()
    r = subprocess.run([BIN, "--key", key, "--port", str(srv.server_address[1]), "--hidden", "--quiet", *args],
                       capture_output=True, text=True, timeout=40)
    return r.returncode, r.stdout


def names(): return [n for n, _ in seen]


srv = ThreadingHTTPServer(("127.0.0.1", 0), Brain)
threading.Thread(target=srv.serve_forever, daemon=True).start()

check("wrong key", run([], "--do", "x", key="cd" * 16)[0], 1)

steps = "press 2 | Turn on lamp\ntype 3 | caf\u00e9 time\npress 4 | Save note\n"
rc, out = run(["see\n", "act\n" + steps, "see\n", "done\nAll set."], "--do", "Light it")
check("task ends", rc, 0)
check("order", names(), ["goal", "see", "did", "see"])
check("goal sent", seen[0][1], "Light it")
check("controls listed", seen[1][1].split("\n")[1:7],
      ["1 text Lamp is off", "2 button Turn on lamp", "3 field Note | (empty)", "4 button Save note",
       "5 button Delete note", "6 text No saved note"])
check("steps reported", seen[2][1].encode("latin-1").decode(), steps)
after = seen[3][1].encode("latin-1").decode()
check("controls changed", ("1 text Lamp is on" in after, "6 text Saved: caf\u00e9 time" in after), (True, True))
check("final words", "status: All set." in out, True)

rc, out = run(["see\n", "act\npress 99 | Nothing\npress 2 | Turn on lamp\n", "done\nok"], "--do", "x")
check("bad step stops the batch", seen[2][1], "(that step did not work)\n")
run(["see\n", "act\nopen Calculator\n", "done\nok"], "--do", "x")
check("practice opens no apps", seen[2][1], "(that step did not work)\n")

rc, out = run(["see\n", "ask\npress 5 | Delete note"], "--do", "x")
check("waits for yes", (rc, "end 5" in out, "Delete note" in out.split("status:")[-1]), (1, True, True))
rc, out = run(["see\n", "ask\npress 5 | Delete note", "act\npress 5 | Delete note\n", "done\nGone."], "--do", "x", "--yes")
check("yes button", (rc, names()), (0, ["goal", "see", "allow", "did"]))

rc, out = run(["see\n", "act\npress 2 | a\npress 2 | b\n", "see\n", "done\nok"], "--do", "x", "--hold-after", "1")
check("takeover then carry on", (rc, names()), (0, ["goal", "see", "resume", "see"]))
check("only one step ran", "1 text Lamp is on" in seen[3][1], True)

rc, out = run(["see\n", "look\n"], "--do", "x")
check("no screenshot in practice", (rc, "end 8" in out), (1, True))
rc, out = run(["see\n", "dance\n"], "--do", "x")
check("unknown answer", rc, 1)
rc, out = run([], "--do", "Stop.")
check("spoken stop", (names(), "status: Stopped." in out), (["stop"], True))

with tempfile.NamedTemporaryFile(suffix=".wav") as w:
    w.write(b"RIFF" + b"0" * 3000); w.flush()
    rc, out = run(["Light the lamp", "see\n", "done\nok"], "--wav", w.name)
    check("voice path", (rc, names(), len(seen[0][1]), seen[1][1]), (0, ["hear", "goal", "see"], 3004, "Light the lamp"))
    rc, out = run([(422, "I did not hear anything.")], "--wav", w.name)
    check("voice error shown", "status: I did not hear anything." in out, True)

with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "bar.png")
    run(["done\nok"], "--do", "x", "--snap", f)
    check("picture of the bar", open(f, "rb").read(4), b"\x89PNG")
print(f"PASS {passed[0]} checks")
