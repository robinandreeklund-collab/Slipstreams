/* The recording player. The interface on this page is the engine's own (app.css and app.js, unchanged); this file
   stands where the engine would be. It answers the three requests the interface makes -- /v1/models, /v1/info
   and /v1/chat/completions -- from recording.json, and hands the recorded server-sent frames back at the times
   they were recorded. Nothing here generates text, and nothing leaves the page. */
(function () {
  "use strict";
  var realFetch = window.fetch.bind(window);

  /* A recording starts from an empty page, in the site's theme, with thinking shown as it was recorded. */
  try {
    var light = localStorage.getItem("slipstream-theme") === "light";
    localStorage.removeItem("slipstream.chat");
    localStorage.setItem("slipstream.cfg", JSON.stringify({ theme: light ? "light" : "dark", think: true, thinkOpen: false, base: "" }));
    document.documentElement.setAttribute("data-theme", light ? "light" : "dark");
  } catch (e) {}

  var rec = window.__REC
    ? Promise.resolve(window.__REC)
    : realFetch("recording.json?v=5").then(function (r) { if (!r.ok) throw new Error("no recording"); return r.json(); });

  function json(obj) {
    return new Response(JSON.stringify(obj), { status: 200, headers: { "Content-Type": "application/json" } });
  }
  function lastUser(body) {
    var m = (body && body.messages) || [];
    for (var i = m.length - 1; i >= 0; i--) if (m[i].role === "user") return m[i].content;
    return "";
  }
  function abortError() {
    try { return new DOMException("Aborted", "AbortError"); } catch (e) { var x = new Error("Aborted"); x.name = "AbortError"; return x; }
  }

  /* Frames go out when the playback clock passes the time each was recorded at. A timer cannot fire every
     0.6 ms, so a message channel turns the loop over as fast as the browser allows and each turn hands over
     what is due.

     The clock is the player's own, not the wall's. It starts on the first turn of the loop, and a turn that
     comes late -- the browser was painting, or the tab was not on screen -- moves it forward by at most STALL
     milliseconds. A pause therefore pushes the rest of the answer later; it never delivers a pile of frames at
     once. That matters because the interface times an answer from its first piece to its last: if the start is
     held up and the end is not, the span shrinks and the page reads a rate the engine never produced. Played
     this way the page can read the recorded rate or a lower one, and the check at the end says which. */
  var STALL = 12;
  function play(take, signal) {
    var enc = new TextEncoder(), frames = take.frames, i = 0, ch = new MessageChannel(), dead = false;
    var clock = 0, prev = null, first = -1, last = -1, wallFirst = 0, wallLast = 0;
    for (var k = 0; k < frames.length; k++) if (/"content":"./.test(frames[k][1])) { if (first < 0) first = k; last = k; }
    function check() {
      var note = document.getElementById("rec-check"); if (!note || first < 0 || last === first) return;
      var recorded = frames[last][0] - frames[first][0], played = wallLast - wallFirst, off = (played - recorded) / recorded;
      if (off < -0.01) {
        console.error("Slipstream replay ran " + (-off * 100).toFixed(1) + " % faster than the recording (" + played.toFixed(1) + " ms against " + recorded.toFixed(1) + "). The rate on the first line is too high.");
        note.textContent = "This replay ran faster than the recording, so the first line under the last answer is too high. Trust the engine's line.";
        note.className = "bad"; note.hidden = false;
      } else if (off > 0.01) {
        console.warn("Slipstream replay ran " + (off * 100).toFixed(1) + " % slower than the recording: the browser paused it.");
        note.textContent = "The browser paused this replay, so it ran " + (off * 100).toFixed(0) + " % slower than the recording. The engine's line is the recorded figure.";
        note.className = ""; note.hidden = false;
      } else note.hidden = true;
    }
    return new ReadableStream({
      start: function (ctl) {
        function stop() { dead = true; ch.port1.onmessage = null; try { ctl.error(abortError()); } catch (e) {} }
        if (signal) { if (signal.aborted) return stop(); signal.addEventListener("abort", stop); }
        ch.port1.onmessage = function () {
          if (dead) return;
          var now = performance.now();
          if (prev !== null) clock += Math.min(now - prev, STALL);
          prev = now;
          while (i < frames.length && frames[i][0] <= clock) {
            if (i === first) wallFirst = now;
            if (i === last) wallLast = now;
            ctl.enqueue(enc.encode(frames[i++][1] + "\n\n"));
          }
          if (i >= frames.length) { dead = true; ctl.close(); check(); return; }
          if (frames[i][0] - clock > 6) setTimeout(function () { ch.port2.postMessage(0); }, 1);
          else ch.port2.postMessage(0);
        };
        ch.port2.postMessage(0);
      },
      cancel: function () { dead = true; }
    });
  }

  window.fetch = function (input, init) {
    var url = typeof input === "string" ? input : (input && input.url) || "";
    var path = url.replace(/^https?:\/\/[^/]+/, "").split("?")[0];
    if (path === "/v1/models") return rec.then(function (r) { return json(r.models); });
    if (path === "/v1/info") return rec.then(function (r) { return json(r.info); });
    if (path === "/v1/chat/completions") {
      return rec.then(function (r) {
        var body = {}; try { body = JSON.parse(init.body); } catch (e) {}
        var q = lastUser(body), take = null;
        r.takes.forEach(function (t) { if (t.prompt === q) take = t; });
        if (!take) {
          return new Response(JSON.stringify({ error: { message: "This page is a recording and has no engine behind it. Only the recorded questions can be played." } }),
            { status: 400, headers: { "Content-Type": "application/json" } });
        }
        if (init && init.signal && init.signal.aborted) throw abortError();
        return new Response(play(take, init && init.signal), { status: 200, headers: { "Content-Type": "text/event-stream" } });
      });
    }
    return realFetch(input, init);
  };

  /* The recorded questions, as buttons. Pressing one puts the question through the interface's own form. */
  document.addEventListener("DOMContentLoaded", function () {
    var qs = document.getElementById("player-qs"), src = document.getElementById("rec-source");
    var input = document.getElementById("composer-input"), form = document.getElementById("composer");
    rec.then(function (r) {
      if (r.source) {
        src.textContent = r.source;
        if (r.stand_in) src.className = "bad";
      }
      r.takes.forEach(function (t) {
        var b = document.createElement("button");
        b.type = "button";
        b.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4.5v11l9-5.5z"/></svg>';
        var label = document.createElement("span"); label.textContent = t.prompt; b.appendChild(label); b.title = t.prompt;
        b.addEventListener("click", function () {
          if (document.body.dataset.live === "1") return;
          input.value = t.prompt;
          form.requestSubmit();
        });
        qs.appendChild(b);
      });
      new MutationObserver(function () {
        var busy = document.body.dataset.live === "1";
        qs.querySelectorAll("button").forEach(function (b) { b.disabled = busy; });
      }).observe(document.body, { attributes: true, attributeFilter: ["data-live"] });
    }, function () {
      src.textContent = "The recording did not load, so there is nothing to play.";
      src.className = "bad";
    });
  });
})();
