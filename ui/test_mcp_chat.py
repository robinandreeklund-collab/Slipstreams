"""Browser smoke test with real MCP over loopback and deterministic engine frames."""
import http.client
import os
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

from mcp_demo import make_server

UI = Path(__file__).parent
CHROME = shutil.which("chromium") or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
DRIVER = r"""
;(async () => {
  function check(v, msg) { if (!v) throw Error(msg); }
  async function until(f, msg) {
    for(let i=0;i<(LIVE_ENGINE?6000:500);i++) {
      if(f()) return;
      await new Promise(resolve=>setTimeout(resolve,10));
    }
    throw Error(msg+" "+document.body.innerText.slice(-400));
  }
  await until(()=>engine.up && folderReady, "startup");
  $("mcp-url").value = "http://127.0.0.1:PORT/mcp";
  $("mcp-connect").click();
  await until(()=>mcp || !$("mcp-connect").disabled, "connect");
  check(mcp, $("mcp-status").textContent);
  const event = 'data: {"jsonrpc":"2.0","method":"notifications/progress"}\r\n\r\n' +
                'data: {"jsonrpc":"2.0","id":9,"result":{"ok":true}}\r\n\r\n';
  check((await rpcResult(new Response(event,{headers:{"Content-Type":"text/event-stream"}}),9)).ok,"SSE");
  const calls = collectCalls([], [0,1].map(index=>({index,id:"c"+index,function:{name:"mcp_lookup_stock",arguments:'{"sku":'}})));
  collectCalls(calls,[1,0].map(index=>({index,function:{arguments:'"A1'+index+'"}'}})));
  checkCalls(calls,toolSpecs());
  check(JSON.parse(calls[1].function.arguments).sku==="A11","indices");
  if (LIVE_ENGINE) {
    cfg.mistralEffort = "low";
    cfg.temp = 0;
    const task = send("Call mcp_lookup_stock once for SKU A17. Reply with only the stock quantity returned by the tool.");
    await until(()=>document.querySelector(".mcp-dialog"),"real tool call");
    const dialog = document.querySelector(".mcp-dialog");
    check(JSON.stringify(JSON.parse(dialog.querySelector("code").textContent))==='{"sku":"A17"}',"wrong arguments");
    dialog.querySelector(".ask-yes").click();
    await task;
    check(turns[2]?.content==="42" && turns[3]?.content.trim()==="42","unexpected live answer");
    return "ok";
  }
  for(const test of ["allow","refuse","abort","invalid","length","unknown","cut"]) {
    $("new-chat").click();
    if(test==="refuse") engine.info={family:"qwen4",context:8192};
    const task = send(test);
    if(["allow","refuse","abort"].includes(test)){
      await until(()=>document.querySelector(".mcp-dialog"),test);
      check(document.querySelector(".mcp-dialog code").textContent.includes("A17"),"arguments");
      if(test==="abort") abort.abort();
      else document.querySelector(".mcp-dialog "+(test==="allow"?".ask-yes":".ask-no")).click();
    }
    await task;
    if(test==="allow") check(turns[2]?.content==="42" && turns[3]?.content==="Stock 42",JSON.stringify(turns));
    if(test==="refuse") check(turns[2]?.content==="MCP call refused.","refusal");
    if(turns.length>1 && !["allow","refuse","abort"].includes(test)) check(!turns[1].tool_calls,test);
  }
  $("mcp-connect").click();
  check(!toolSpecs(),"disconnect");
  return "ok";
})().catch(error=>String(error)+" "+error.stack).then(result=>fetch("/report",{method:"POST",body:JSON.stringify(result)}));
"""


def frames(test, follow):
    def frame(delta, reason=None):
        return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]}) + "\n\n"

    if follow:
        data = frame({"content": "Stock 42"}) + frame({}, "stop")
    else:
        name = "unknown" if test == "unknown" else "mcp_lookup_stock"
        args = '{"sku":"A17"}'
        first = {"name": name, "arguments": args if test == "refuse" else ""}
        data = frame({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": first}]})
        if test != "refuse":
            for part in [args[:7], args[7:] if test != "invalid" else ""]:
                data += frame({"tool_calls": [{"index": 0, "function": {"arguments": part}}]})
        data += frame({}, "length" if test == "length" else "tool_calls")
    return (data + ("" if test == "cut" else "data: [DONE]\n\n")).encode()


class BrowserTest(unittest.TestCase):
    @unittest.skipUnless(Path(CHROME).is_file(), "Chrome or Chromium required")
    def test_chat(self):
        port = int(os.environ.get("SLIPSTREAM_TEST_MISTRAL_PORT", "0"))
        if port and (port == 1234 or not 1 <= port <= 65535):
            self.fail("Invalid local test port")
        requests, calls, reports = [], [], []
        done = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, body, mime="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    self.reply((UI / "index.html").read_bytes(), "text/html")
                elif path == "/app.css":
                    self.reply((UI / "app.css").read_bytes(), "text/css")
                elif path == "/app.js":
                    app = (UI / "app.js").read_text(encoding="utf8").replace("if (byHand || !sw.tried) swLook();", "")
                    driver = DRIVER.replace("PORT", str(demo.server_port)).replace("LIVE_ENGINE", json.dumps(bool(port)))
                    self.reply((app + driver).encode(), "text/javascript")
                elif path == "/v1/models":
                    self.reply(b'{"data":[{"id":"test"}]}')
                elif path == "/v1/info":
                    self.reply(b'{"family":"mistral5","context":8192}')
                else:
                    self.send_error(404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/report":
                    reports.append(body)
                    self.reply(b"{}")
                    done.set()
                elif self.path == "/v1/chat/completions":
                    requests.append(body)
                    if port:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=100)
                        try:
                            conn.request("POST", self.path, json.dumps(body), {"Content-Type": "application/json"})
                            response = conn.getresponse()
                            self.reply(response.read(), "text/event-stream")
                        finally:
                            conn.close()
                        return
                    messages = body["messages"]
                    prompt = next(m["content"] for m in messages if m["role"] == "user")
                    self.reply(frames(prompt, messages[-1]["role"] == "tool"), "text/event-stream")
                else:
                    self.send_error(404)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as web, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            url = f"http://127.0.0.1:{web.server_port}"
            with make_server(0, url) as demo:
                class CountCalls(demo.RequestHandlerClass):
                    def do_POST(self):
                        stream = self.rfile
                        payload = stream.read(int(self.headers["Content-Length"]))
                        msg = json.loads(payload)
                        if msg["method"] == "tools/call":
                            calls.append(msg["params"])
                        self.rfile = io.BytesIO(payload)
                        try:
                            super().do_POST()
                        finally:
                            self.rfile = stream

                demo.RequestHandlerClass = CountCalls
                for server in (web, demo):
                    threading.Thread(target=server.serve_forever, daemon=True).start()
                flags = ["--headless=new", "--disable-gpu", "--disable-background-networking", "--disable-sync",
                         "--disable-component-update", "--no-default-browser-check", "--no-first-run", "--disable-extensions",
                         "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--user-data-dir=" + profile]
                with subprocess.Popen([CHROME, *flags, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
                    try:
                        self.assertTrue(done.wait(120 if port else 18), f"timeout after {len(requests)} requests, {calls}")
                    finally:
                        proc.terminate()
                        web.shutdown()
                        demo.shutdown()
        self.assertEqual(reports, ["ok"])
        self.assertEqual(calls, [{"name": "lookup_stock", "arguments": {"sku": "A17"}}])
        self.assertEqual(len(requests), 2 if port else 9)
        call_id = requests[1]["messages"][-2]["tool_calls"][0]["id"]
        result = requests[1]["messages"][-1]
        self.assertEqual((result["role"], result["tool_call_id"], result["content"]), ("tool", call_id, "42"))
