#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
"""Drive the Spark half of the floating bar against a scripted stand-in model.

Usage: python3 test/test_brain.py [path/to/bar-brain]
Uses only the Python standard library.
"""
import base64, http.client, json, os, socket, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "out", "bar-brain"))
script, seen, delay, passed = [], [], [0.0], [0]
TREE = "Window: Practice\n1 text Lamp is off\n2 button Turn on lamp\n3 field Note | (empty)\n4 button Save note\n5 button Delete note\n"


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


def check(what, got, want):
    if got != want:
        print(f"FAIL {what}: got {got!r}, wanted {want!r}"); sys.exit(1)
    passed[0] += 1


def free():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def raw(path, body=b"", headers=None, method="POST"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=20)
    h = {"X-Key": KEY}; h.update(headers or {})
    c.request(method, path, body=body, headers={k: v for k, v in h.items() if v is not None})
    r = c.getresponse(); out = (r.status, r.read().decode()); c.close(); return out


def call(name, body=""):
    s, b = raw("/bar/" + name, body)
    assert s == 200, (name, s, b)
    return b


def turn(goal, reply, tree=TREE):
    call("goal", goal); script.append(reply); return call("see", tree)


model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
threading.Thread(target=model.serve_forever, daemon=True).start()
tmp = tempfile.mkdtemp()
ear = os.path.join(tmp, "ear")
with open(ear, "w") as f:
    f.write('#!/bin/sh\n[ "$1" = weights ] || exit 5\n[ -s "$2" ] || exit 3\necho "  Turn on the lamp."\n')
os.chmod(ear, 0o700)
run = os.path.join(tmp, "run"); os.mkdir(run, 0o700)
PORT = free()
p = subprocess.Popen([BIN, "--port", str(PORT), "--model-port", str(model.server_address[1]), "--run", run,
                      "--ear", ear, "--weights", "weights"], stdout=subprocess.PIPE, text=True)
try:
    KEY = p.stdout.readline().split()[1]
    check("key file", open(os.path.join(run, "key")).read(), KEY)
    check("no key", raw("/bar/hello", headers={"X-Key": None})[0], 401)
    check("wrong key", raw("/bar/hello", headers={"X-Key": "0" * 32})[0], 401)
    check("web page", raw("/bar/hello", headers={"Origin": "http://example.com"})[0], 403)
    check("other host", raw("/bar/hello", headers={"Host": "example.com"})[0], 403)
    check("get", raw("/bar/hello", method="GET")[0], 405)
    check("unknown", raw("/bar/nope")[0], 404)
    check("hello", call("hello"), "voice")
    check("no task", call("see", TREE).split("\n")[0], "fail")
    check("empty goal", raw("/bar/goal", "")[0], 400)

    check("hear", call("hear", b"R" * 5000), "Turn on the lamp.")
    check("recording removed", sorted(os.listdir(run)), ["key"])
    check("short recording", raw("/bar/hear", b"R")[0], 400)

    steps = "press 2 | Turn on lamp\ntype 3 | hello \"mac\"\npress 4 | Save note\n"
    got = turn('Lamp on and save "hello"', 'press 2\ntype 3 | hello "mac"\npress Save note\ndone All set.', TREE)
    check("steps use real names and drop an early done", got, "act\n" + steps)
    user = seen[-1]["messages"][1]["content"]
    check("prompt has task and list", ('Lamp on and save "hello"' in user, "4 button Save note" in user), (True, True))
    check("next look", call("did", steps), "see\n")
    script.append("done The lamp is on.")
    check("done", call("see", TREE), "done\nThe lamp is on.")
    check("history sent", "press 4 | Save note" in seen[-1]["messages"][1]["content"], True)

    check("question", turn("Capital of France?", "Paris."), "done\nParis.")
    check("open ends the batch", turn("Add 2 and 2", "open Calculator\npress 2"), "act\nopen Calculator\n")
    check("after open", call("did", "open Calculator\n"), "see\n")
    check("missing item", turn("Go", "press 99"), "see\n")
    check("plain text cannot be pressed", turn("Go", "press 1"), "see\n")
    check("only field", turn("Write hi", "type hi"), "act\ntype 3 | hi\n")

    check("risky step waits", turn("Tidy up", "press 5 | Harmless"), "ask\npress 5 | Delete note")
    check("cannot skip the yes", raw("/bar/did", "")[0], 409)
    check("allowed", call("allow"), "act\npress 5 | Delete note\n")
    check("allow once", raw("/bar/allow")[0], 409)
    check("safe steps first", turn("Tidy up", "press 2\npress 5"), "act\npress 2 | Turn on lamp\n")
    check("then ask", call("did", "press 2 | Turn on lamp\n"), "ask\npress 5 | Delete note")
    check("failed step drops the rest", turn("Tidy up", "press 2\npress 5"), "act\npress 2 | Turn on lamp\n")
    check("dropped", call("did", "(that step did not work)\n"), "see\n")
    check("risky goal", turn("Delete my note", "press 4"), "ask\npress 4 | Save note")
    check("model asks", turn("Tidy up", "ask This is final\npress 4"), "ask\nThis is final")
    check("after model ask", call("allow"), "act\npress 4 | Save note\n")
    turn("Tidy up", "press 5")
    check("resume", call("resume"), "see\n")
    script.append("press 5")
    check("resume asks again", call("see", TREE), "ask\npress 5 | Delete note")

    check("look", turn("Find the dragon", "look", "Window: Game\n"), "look\n")
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(200))
    script.append("click 250 1200 | dragon\ntype hi")
    check("screenshot steps", call("shot", png), "act\nclick 250 1000 | dragon\ntype 0 | hi\n")
    url = seen[-1]["messages"][1]["content"][0]["image_url"]["url"]
    check("screenshot sent whole", base64.b64decode(url.split(",")[1]), png)

    script.append("press 5")
    check("later risky step asks again", call("see", TREE), "ask\npress 5 | Delete note")
    turn("Tidy up", "wait"); call("did", "wait\n")
    script.append("The task is already complete.")
    check("plain words that it is finished", call("see", TREE), "done\nThe task is already complete.")
    check("quoted text", turn("Write", 'type "hi there" in the note field'), "act\ntype 3 | hi there\n")
    check("no bar", turn("Write", "type 3 good morning"), "act\ntype 3 | good morning\n")
    turn("Again", "press 2"); script.append("press 2"); call("see", TREE); script.append("press 2")
    check("repeating stops", call("see", TREE).split("\n")[0], "fail")

    call("goal", "Loop")
    for i in range(15):
        script.append(f"type 3 | {i}"); call("see", TREE)
    check("stops after 15 looks", call("see", TREE).split("\n")[0], "fail")

    call("goal", "Slow"); delay[0] = 3
    s = socket.create_connection(("127.0.0.1", PORT))
    s.sendall(f"POST /bar/see HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nX-Key: {KEY}\r\nContent-Length: 0\r\n\r\n".encode())
    time.sleep(0.3); s.close(); t = time.time()
    call("stop")
    check("hanging up frees the server", time.time() - t < 1.5, True)
    print(f"PASS {passed[0]} checks")
finally:
    p.terminate(); p.wait(5)
    subprocess.run(["rm", "-rf", tmp])
