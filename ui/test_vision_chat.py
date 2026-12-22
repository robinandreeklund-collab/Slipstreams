"""Exercise real local image attachments in the browser without running a model."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from test_mcp_chat import UI, CHROME

DRIVER = r"""
;(async () => {
  function check(v, message) { if (!v) throw Error(message); }
  async function until(f) {
    for (let i=0;i<500;i++) {
      if (f()) return;
      await new Promise(resolve=>setTimeout(resolve,10));
    }
    throw Error("startup timeout");
  }
  await until(()=>engine.up && folderReady);
  if (sessionStorage.getItem("vision-reload")) {
    check(turns[0].images.length===1 && turns[2].images.length===1,"restored image turn metadata");
    check(document.querySelectorAll(".sent-images img").length===2,"restored image previews");
    check(messages()[0].content[1].image_url.url.startsWith("data:image/png;base64,"),"PNG persisted");
    check(messages()[2].content[0].image_url.url.startsWith("data:image/webp;base64,"),"WebP persisted");
    engine.info.vision = false;
    await send("must not send");
    check(turns.length===4,"refuse history on text-only model");
    engine.info = {family:"mistral5",vision:true,context:8192};
    await send("followup");
    check(turns.length===6,"history sent to Mistral");
    $("new-chat").click();
    await saveChat();
    check(Object.keys(await idb.get("chatImages")).length===0,"new conversation clears saved images");
    check(JSON.parse(localStorage.getItem("slipstream.chat")).length===0,"new conversation clears history");
    return "ok";
  }
  check(visionReady(),"vision capability");
  const canvas = document.createElement("canvas");
  canvas.width=16; canvas.height=16;
  const ctx=canvas.getContext("2d"); ctx.fillStyle="#e62638"; ctx.fillRect(0,0,16,16);
  async function picture(type, name) {
    return new File([await new Promise(ok=>canvas.toBlob(ok,type))],name,{type});
  }
  const png=await picture("image/png","red.png");
  const jpg=await picture("image/jpeg","red.jpg");
  const webp=await picture("image/webp","red.webp");
  engine.info.vision = false;
  await addFiles([png]);
  check(!pending.length && el.hint.textContent.includes("does not advertise"),"refuse image on text-only model");
  engine.info.vision = "true";
  await addFiles([png]);
  check(!pending.length,"strict boolean capability");
  engine.info.vision = true;
  await addFiles([new File(["bad"],"wrong.png",{type:"image/png"})]);
  check(!pending.length,"invalid image refused");
  await addFiles([new File([new Uint8Array((4<<20)+1)],"huge.png",{type:"image/png"})]);
  check(!pending.length && el.hint.textContent.includes("4 MiB"),"size limit");
  check(imageLimitProblem([{size:4<<20},{size:4<<20},{size:4<<20},{size:1}]).includes("12 MiB"),"total limit");
  // Mixed image formats, image preview, and removal. Concurrent additions share the same limit.
  await Promise.all([addFiles([png,jpg]),addFiles([webp,png,png])]);
  check(pending.length===4 && el.files.querySelectorAll("img").length===4,"four previews");
  check(el.hint.textContent.includes("four images"),"count limit");
  while (pending.length>1) el.files.querySelector("[data-drop='1']").click();
  check(pending[0].url.startsWith("data:image/png;base64,"),"PNG encoding");
  const note = new File(["text from the document"],"note.txt",{type:"text/plain"});
  await addFiles([note]);
  check(ctxNow().uncountedImages,"image token estimate");
  await send("describe the image");
  check(turns[0].content.includes("text from the document"),"document preserved");
  check(document.querySelectorAll(".sent-images img").length===1,"sent preview");
  await addFiles([webp]);
  check(canSend(),"image-only composer");
  await send("");
  check(messages()[2].content.length===1 && messages()[2].content[0].type==="image_url","image-only request");
  const saved=JSON.parse(localStorage.getItem("slipstream.chat"));
  check(!saved[0].images[0].url && saved[0].content.includes("describe"),"text storage without base64");
  check(Object.keys(await idb.get("chatImages")).length===2,"image payload store");
  await addFiles([jpg,jpg,webp]);
  check(pending.length===2,"count includes history");
  sessionStorage.setItem("vision-reload","1");
  location.reload();
  await new Promise(()=>{});
})().catch(error=>String(error)+" "+error.stack).then(result=>fetch("/report",{method:"POST",body:JSON.stringify(result)}));
"""


class VisionBrowserTest(unittest.TestCase):
    @unittest.skipUnless(Path(CHROME).is_file(), "Chrome or Chromium required")
    def test_image_attachments(self):
        requests, reports = [], []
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
                    app = (UI / "app.js").read_text(encoding="utf-8").replace("if (byHand || !sw.tried) swLook();", "")
                    self.reply((app + DRIVER).encode(), "text/javascript")
                elif path == "/v1/models":
                    self.reply(b'{"data":[{"id":"test"}]}')
                elif path == "/v1/info":
                    self.reply(b'{"family":"qwen4","vision":true,"context":8192}')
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
                    self.reply(b'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":null}]}\n\n'
                               b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                               "text/event-stream")
                else:
                    self.send_error(404)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as web, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            threading.Thread(target=web.serve_forever, daemon=True).start()
            flags = ["--headless=new", "--disable-gpu", "--disable-background-networking", "--disable-sync",
                     "--disable-component-update", "--no-default-browser-check", "--no-first-run", "--disable-extensions",
                     "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--user-data-dir=" + profile]
            with subprocess.Popen([CHROME, *flags, f"http://127.0.0.1:{web.server_port}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
                try:
                    self.assertTrue(done.wait(25), f"timeout after {len(requests)} requests")
                finally:
                    proc.terminate()
                    web.shutdown()
        self.assertEqual(reports, ["ok"])
        self.assertEqual(len(requests), 3)
        first = requests[0]["messages"][0]["content"]
        self.assertEqual([part["type"] for part in first], ["text", "image_url"])
        self.assertIn("text from the document", first[0]["text"])
        self.assertTrue(first[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(requests[1]["messages"][0]["content"], first)
        self.assertTrue(requests[1]["messages"][2]["content"][0]["image_url"]["url"].startswith("data:image/webp;base64,"))
        self.assertEqual(requests[2]["messages"][:3], requests[1]["messages"][:3])
        self.assertEqual(requests[2]["reasoning_effort"], "high")
