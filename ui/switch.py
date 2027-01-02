#!/usr/bin/env python3
"""Starts and stops engines so the chat page can switch models.

One model is served at a time, always on the same port, because the models do not fit on the card together.
Switching therefore means: stop the engine that is running, start the next one, wait until it answers, and let
the page reload. The page talks straight to the engine as it always did - this process is never in the request
path and never sees a token.

It is a development tool for a machine with several packed models on it. The released package does not include
it, and the chat page works exactly as before when it is not running.

    python switch.py [--port 8210] [--engine-port 8212] [--models models.json]

Reads models.json next to this file. Start from models.example.json and put your own paths in it; models.json
is not committed, because it holds paths from your own disk.
"""

import argparse, json, os, re, socket, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

# the engine is reached over the loopback interface only, and so is this
HOST = "127.0.0.1"
# 1234 is spoken for on this machine and must not be used
FORBIDDEN_PORTS = {1234}


def card_free():
    """Free and total memory on the first card, as a phrase, or None when nvidia-smi is not there to ask.

    Reported when a model fails to load, because the commonest reason on a shared card is that another
    program had the memory. This does not predict: the figure is read after the failure, not before, and a
    model's own appetite is not something this tool knows."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
        free, total = (int(x) for x in out.stdout.strip().splitlines()[0].split(","))
        return f"{free:,} MiB of {total:,} were free on the card just then"
    except Exception:
        return None


def listening_pid(port):
    """The pid holding <port> on loopback, or None. Windows netstat, which is what this tool runs on."""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "TCP" and parts[3].upper() == "LISTENING":
            local = parts[1]
            if local.rsplit(":", 1)[-1] == str(port) and local.rsplit(":", 1)[0] in ("127.0.0.1", "0.0.0.0", "[::1]", "[::]"):
                try:
                    return int(parts[4])
                except ValueError:
                    return None
    return None


class Engines:
    """The one engine process this launcher owns, if any."""

    def __init__(self, port, models):
        self.port = port
        self.models = models
        self.current = None          # model id
        self.proc = None             # set only for an engine this run started
        self.pid = None              # the engine we own, however we came to own it
        self.lock = threading.RLock()
        self.last_error = None
        self.state_path = HERE / ".switch-state.json"
        self.adopt()

    # Closing the terminal kills this launcher and leaves the engine running. Without this, the next run sees
    # an engine it has no record of starting, refuses to touch it - rightly - and the user can never switch
    # again without hunting the process down by hand. So the pid of every engine started here is written down,
    # and a later run takes back a process only when it is the one in that file and it still holds the port.
    # Nothing else is ever adopted: an engine someone started in a terminal stays theirs.
    def adopt(self):
        try:
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if saved.get("port") != self.port:
            return
        pid, model = saved.get("pid"), saved.get("model")
        if not isinstance(pid, int) or listening_pid(self.port) != pid:
            return
        self.pid, self.current = pid, model
        print(f"[switch] took back the {model} engine this launcher started earlier (pid {pid})")

    def remember(self):
        try:
            if self.pid:
                self.state_path.write_text(json.dumps({"pid": self.pid, "model": self.current, "port": self.port}),
                                           encoding="utf-8")
            elif self.state_path.exists():
                self.state_path.unlink()
        except OSError:
            pass                     # remembering is a convenience; failing to must not stop a switch

    # -- looking --------------------------------------------------------------------------------------------

    def port_busy(self):
        with socket.socket() as s:
            s.settimeout(0.25)
            return s.connect_ex((HOST, self.port)) == 0

    def health(self, timeout=0.4):
        try:
            with urllib.request.urlopen(f"http://{HOST}:{self.port}/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def info(self):
        try:
            with urllib.request.urlopen(f"http://{HOST}:{self.port}/v1/info", timeout=0.6) as r:
                return json.load(r)
        except Exception:
            return None

    def mine(self):
        if self.proc is not None and self.proc.poll() is None:
            return True
        return self.pid is not None and listening_pid(self.port) == self.pid

    def state(self):
        """What is true right now, including an engine this launcher did not start."""
        with self.lock:
            up = self.health()
            foreign = up and not self.mine()
            out = {
                "port": self.port,
                "up": up,
                "running": self.current if (up and self.mine()) else None,
                "foreign": foreign,
                "last_error": self.last_error,
                "models": [],
            }
            if foreign:
                out["foreign_info"] = self.info()
            for m in self.models:
                out["models"].append({
                    "id": m["id"],
                    "label": m.get("label", m["id"]),
                    "note": m.get("note", ""),
                    "page": m.get("page", True),
                    "ready": Path(m["binary"]).is_file() and Path(m["weights"]).is_dir(),
                    "missing": [
                        kind for kind, ok in (
                            ("binary", Path(m["binary"]).is_file()),
                            ("weights", Path(m["weights"]).is_dir()),
                        ) if not ok
                    ],
                })
            return out

    # -- changing -------------------------------------------------------------------------------------------

    def stop(self):
        """Stop only what this launcher started."""
        with self.lock:
            if not self.mine():
                self.proc, self.current, self.pid = None, None, None
                self.remember()
                return True
            # the pid, not self.proc: an engine taken back from an earlier run has no handle here
            pid = self.proc.pid if (self.proc and self.proc.poll() is None) else self.pid
            # /T because the engine may have been started through a shell and the child is what listens
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            self.proc, self.current, self.pid = None, None, None
            self.remember()
            # the socket takes a moment to come free
            for _ in range(40):
                if not self.port_busy():
                    break
                time.sleep(0.25)
            return not self.port_busy()

    def start(self, model_id, wait=180, restore=True):
        with self.lock:
            previous = self.current if self.mine() else None
            ok, err = self._start(model_id, wait)
            # Most refusals happen before anything is stopped - no such model, a build with no page, a binary
            # that is not there - and the engine that was running is still running. Only put something back
            # when there is genuinely nothing there, or a healthy engine gets stopped and started for nothing.
            if ok or not restore or previous in (None, model_id) or self.health():
                return ok, err
            back, back_err = self._start(previous, wait)
            if back:
                return False, f"{err} {self.models_label(previous)} has been put back."
            return False, (f"{err} {self.models_label(previous)} could not be put back either: {back_err} "
                           f"Nothing is running now; start one from the launcher's own page.")

    def models_label(self, model_id):
        m = next((x for x in self.models if x["id"] == model_id), None)
        return (m or {}).get("label", model_id)

    def _start(self, model_id, wait=180):
        with self.lock:
            self.last_error = None
            m = next((x for x in self.models if x["id"] == model_id), None)
            if m is None:
                return False, f"no model called {model_id!r} in models.json"

            binary, weights = Path(m["binary"]), Path(m["weights"])
            if not m.get("page", True):
                return False, (f"{m.get('label', model_id)} is served by a build that does not carry the chat "
                               f"page, so switching to it would leave this page with nothing to load. Start it by "
                               f"hand and use the API directly until that server serves the page.")
            if not binary.is_file():
                return False, f"the binary for {m.get('label', model_id)} is not there: {binary.name}"
            if not weights.is_dir():
                return False, f"the weights for {m.get('label', model_id)} are not there: {weights.name}"

            if self.health() and not self.mine():
                return False, (f"something is already answering on port {self.port} and this launcher did not "
                               f"start it, so it will not be stopped from here")

            if not self.stop():
                return False, f"port {self.port} did not come free"

            env = dict(os.environ)
            env.update({k: str(v) for k, v in (m.get("env") or {}).items()})
            # not every server takes the same arguments: the Qwen4 one wants its quantisation tag positionally,
            # so a model may give its own template rather than take the usual <weights> <slots> <port>
            slots = str(m.get("slots", 8))
            template = m.get("args") or ["{weights}", "{slots}", "{port}"]
            fills = {"weights": str(weights), "slots": slots, "port": str(self.port)}
            cmd = [str(binary)] + [str(a).format(**fills) for a in template]
            log_path = HERE / f"engine-{model_id}.log"
            try:
                log = open(log_path, "w", encoding="utf-8", errors="replace")
            except OSError as e:
                return False, f"could not open {log_path.name}: {e}"
            try:
                self.proc = subprocess.Popen(
                    # the engine looks for ui/ relative to where it is run, so run it from the directory above
                    # this one: the page it serves is then the one beside this launcher, which is the one being
                    # worked on. A model may name its own cwd if its server wants a different place.
                    cmd, env=env, cwd=str(Path(m["cwd"]).expanduser() if m.get("cwd") else HERE.parent),
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as e:
                log.close()
                return False, f"could not start it: {e}"
            finally:
                log.close()                                # the child holds its own handle

            # a 9B takes a while to read off disk the first time; report the wait rather than hide it
            deadline = time.time() + wait
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    code = self.proc.returncode
                    self.proc = None
                    tail = ""
                    try:                                   # the reason is in the log, so quote it rather than
                        lines = log_path.read_text(         # telling the reader to go and look
                            encoding="utf-8", errors="replace").strip().splitlines()
                        if lines:
                            last = lines[-1].strip()
                            # the engine's own line, which may or may not end in punctuation of its own
                            tail = " Last line: " + last + ("" if last[-1:] in ".!?" else ".")
                    except OSError:
                        pass
                    card = card_free()
                    where = f" {card[0].upper()}{card[1:]}." if card else ""
                    return False, (f"{m.get('label', model_id)} stopped on its own while loading "
                                   f"(exit {code}).{tail}{where} The whole log is in {log_path.name}.")
                if self.health():
                    self.current, self.pid = model_id, self.proc.pid
                    self.remember()
                    return True, None
                time.sleep(0.4)
            self.stop()
            return False, f"{m.get('label', model_id)} did not answer within {wait} s"


def load_models(path):
    if not path.is_file():
        sys.exit(f"{path.name} is not there. Copy models.example.json to {path.name} and put your own paths in it.")
    try:
        models = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"{path.name} is not valid JSON: {e}")
    if not isinstance(models, list) or not models:
        sys.exit(f"{path.name} should be a list of models, and it is not empty.")
    seen = set()
    for m in models:
        for key in ("id", "binary", "weights"):
            if not isinstance(m.get(key), str) or not m[key]:
                sys.exit(f"every model in {path.name} needs a {key}; one does not have it.")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", m["id"]):
            sys.exit(f"model id {m['id']!r} should be lower case letters, digits and dashes.")
        if m["id"] in seen:
            sys.exit(f"two models in {path.name} are both called {m['id']!r}.")
        seen.add(m["id"])
        m["binary"] = os.path.expandvars(os.path.expanduser(m["binary"]))
        m["weights"] = os.path.expandvars(os.path.expanduser(m["weights"]))
    return models


PAGE = """<!doctype html><html lang=en><meta charset=utf-8><title>Slipstream models</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark}
body{font:15px/1.6 ui-sans-serif,system-ui,sans-serif;max-width:34rem;margin:0 auto;padding:3rem 1.2rem;
background:#0c1114;color:#e9edee}
h1{font-size:1.3rem;margin:0 0 .3rem}
p.sub{color:#8c9aa0;margin:0 0 1.6rem}
ul{list-style:none;padding:0;margin:0}
li{display:flex;gap:1rem;align-items:baseline;padding:.75rem .8rem;border:1px solid #1d272c;border-radius:.6rem;margin-bottom:.5rem}
.k{font-weight:600}
.h{display:block;color:#8c9aa0;font-size:.82rem}
.sp{margin-left:auto}
button{font:inherit;padding:.3rem .7rem;border:1px solid #1d272c;border-radius:.4rem;background:#121a1f;color:#e9edee;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
a{color:#19ad92}
.msg{margin-top:1rem;padding:.7rem .8rem;border-radius:.5rem;background:#121a1f;color:#8c9aa0;font-size:.88rem}
.msg.bad{color:#e2857d}
</style>
<h1>Slipstream models</h1>
<p class=sub>One engine runs at a time, on port %(port)d. Start one here, then open the chat - or just use the
model button in the chat's own header, which does the same thing.</p>
<ul id=list><li>Looking&#8230;</li></ul>
<p><a id=chat href="http://127.0.0.1:%(port)d/">Open the chat &#8594;</a></p>
<div class=msg id=msg hidden></div>
<script>
const port = %(port)d;
const msg = document.getElementById("msg");
function say(text, bad) { msg.hidden = !text; msg.textContent = text || ""; msg.classList.toggle("bad", !!bad); }

async function look() {
  const s = await (await fetch("/models", { cache: "no-store" })).json();
  document.getElementById("list").innerHTML = s.models.map((m) => {
    const on = m.id === s.running;
    const why = !m.page ? "this build serves no chat page" : !m.ready ? `no ${m.missing.join(" and ")} on disk` : m.note;
    return `<li><span><span class=k>${m.label}</span>${on ? " \u00b7 running" : ""}<span class=h>${why}</span></span>
      <span class=sp><button data-id="${m.id}" ${on || !m.page || !m.ready ? "disabled" : ""}>Start</button></span></li>`;
  }).join("");
  if (s.foreign) say("An engine is already answering on port " + port + " and this launcher did not start it, "
    + "so it will not be stopped from here. Stop it yourself first.");
  return s;
}

document.getElementById("list").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-id]");
  if (!b) return;
  for (const x of document.querySelectorAll("button[data-id]")) x.disabled = true;
  const began = Date.now();
  const tick = setInterval(() => say(`Starting ${b.dataset.id}, ${Math.round((Date.now() - began) / 1000)} s so far.`), 500);
  try {
    const r = await (await fetch("/start", { method: "POST", headers: { "Content-Type": "application/json" },
                                             body: JSON.stringify({ id: b.dataset.id }) })).json();
    clearInterval(tick);
    if (r.ok) { say(`Ready in ${Math.round((Date.now() - began) / 1000)} s. The chat is at 127.0.0.1:${port}.`); }
    else say(r.error, true);
  } catch (err) { clearInterval(tick); say("The launcher stopped answering.", true); }
  await look();
});

look();
</script>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "slipstream-switch"

    def log_message(self, fmt, *a):            # one line per switch, not one per poll
        if self.command == "POST":
            sys.stderr.write("%s %s\n" % (self.command, self.path))

    # the chat page is served by the engine, so it reaches this launcher from another port. Only loopback
    # origins are allowed, and this process holds nothing worth stealing in any case.
    def _cors(self):
        origin = self.headers.get("Origin", "")
        if re.fullmatch(r"https?://(127\.0\.0\.1|\[::1\]|localhost)(:\d+)?", origin or ""):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _send(self, code, body, ctype="application/json"):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            return self._send(200, PAGE % {"port": self.server.engines.port}, "text/html")
        if self.path.split("?")[0] == "/models":
            return self._send(200, json.dumps(self.server.engines.state()))
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, json.dumps({"error": "the body is not JSON"}))
        eng = self.server.engines

        if path == "/stop":
            ok = eng.stop()
            return self._send(200, json.dumps({"ok": ok, **eng.state()}))

        if path == "/start":
            want = body.get("id")
            if eng.current == want and eng.health() and eng.mine():
                return self._send(200, json.dumps({"ok": True, "already": True, **eng.state()}))
            ok, err = eng.start(want)
            eng.last_error = err
            return self._send(200 if ok else 409, json.dumps({"ok": ok, "error": err, **eng.state()}))

        self._send(404, json.dumps({"error": "not found"}))


def main():
    ap = argparse.ArgumentParser(description="start and stop Slipstream engines for the chat page")
    ap.add_argument("--port", type=int, default=8210, help="where this launcher listens (default 8210)")
    ap.add_argument("--engine-port", type=int, default=8212, help="where the engine is served (default 8212)")
    ap.add_argument("--models", default=str(HERE / "models.json"), help="the model table")
    ap.add_argument("--start", metavar="ID", help="start this model at once")
    a = ap.parse_args()

    for p, what in ((a.port, "--port"), (a.engine_port, "--engine-port")):
        if p in FORBIDDEN_PORTS:
            sys.exit(f"{what} {p} is spoken for on this machine; pick another.")
    if a.port == a.engine_port:
        sys.exit("the launcher and the engine cannot share a port.")

    engines = Engines(a.engine_port, load_models(Path(a.models)))
    srv = ThreadingHTTPServer((HOST, a.port), Handler)
    srv.engines = engines
    srv.daemon_threads = True

    print(f"[switch] listening on http://{HOST}:{a.port}/")
    print(f"[switch] engines are served at http://{HOST}:{a.engine_port}/ - open that for the chat")
    print(f"[switch] {len(engines.models)} models: " + ", ".join(m["id"] for m in engines.models))
    if engines.health() and not engines.mine():
        print(f"[switch] note: something is already answering on {a.engine_port} and this launcher did not start"
              f" it, so it will not be stopped from here.")

    if a.start:
        ok, err = engines.start(a.start)
        print(f"[switch] {a.start}: " + ("ready" if ok else f"did not start - {err}"))

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[switch] stopping the engine it started")
        engines.stop()


if __name__ == "__main__":
    main()
