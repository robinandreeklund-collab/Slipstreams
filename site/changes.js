// What was merged to main last, read from GitHub by the visitor's browser when the section comes near. The page holds a saved
// list, which stays if GitHub does not answer. Commit messages are written into the page as text, never as markup.
(function () {
"use strict";
const list = document.getElementById("newsList"), state = document.getElementById("newsState"), more = document.getElementById("newsMore"); if (!list) return;
const API = "https://api.github.com/repos/robinandreeklund-collab/Slipstreams/commits?sha=main&per_page=40", KEY = "slipstream-news", FIRST = 6, MOST = 18;
const el = (n, c, t) => { const e = document.createElement(n); if (c) e.className = c; if (t) e.textContent = t; return e; };
const day = (d) => new Date(d).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

// "Area: what was done" and the first paragraph of the explanation, its lines joined.
const read = (c) => {
  const [head, ...rest] = c.commit.message.split("\n"), m = head.match(/^([A-Z][\w -]{1,28}): (.+)$/);
  let why = rest.join("\n").replace(/^(Co-Authored-By|Signed-off-by):.*$/gim, "").trim().split(/\n\s*\n/)[0].replace(/\s*\n\s*/g, " ");
  if (why.length > 340) { const cut = why.slice(0, 340), dot = cut.lastIndexOf(". "); why = dot > 120 ? cut.slice(0, dot + 1) : cut.replace(/\s+\S*$/, "") + " …"; }
  let what = m ? m[2] : head; what = what[0].toUpperCase() + what.slice(1);
  return { sha: c.sha.slice(0, 7), date: c.commit.committer.date, area: m ? m[1] : "Engine", what, why };
};
const row = (x, i) => {
  const li = el("li", "nw-item"); li.hidden = i >= FIRST;
  const top = el("p", "mono nw-meta"), a = el("a", "", x.sha), time = el("time", "", day(x.date)); time.dateTime = x.date;
  a.href = "https://github.com/robinandreeklund-collab/Slipstreams/commit/" + x.sha;
  top.append(el("span", "nw-area", x.area), time, a); li.append(top, el("h4", "nw-what", x.what)); if (x.why) li.append(el("p", "nw-why", x.why));
  return li;
};
const put = (xs) => { list.replaceChildren(...xs.map(row)); more.hidden = xs.length <= FIRST; state.textContent = "Read from GitHub just now"; state.setAttribute("data-live", ""); };

const load = async () => {
  try {
    let kept = null; try { kept = JSON.parse(sessionStorage.getItem(KEY)); } catch (e) {}
    if (kept && Date.now() - kept.at < 6e5) return put(kept.xs);
    const r = await fetch(API, { headers: { Accept: "application/vnd.github+json" }, credentials: "omit", referrerPolicy: "no-referrer" }); if (!r.ok) return;
    const xs = (await r.json()).filter((c) => !/^(Site|Merge)\b/.test(c.commit.message)).slice(0, MOST).map(read); if (!xs.length) return;
    put(xs); try { sessionStorage.setItem(KEY, JSON.stringify({ at: Date.now(), xs })); } catch (e) {}
  } catch (e) { /* the saved list stays */ }
};
more.addEventListener("click", () => { list.querySelectorAll("[hidden]").forEach((x) => { x.hidden = false; }); more.hidden = true; });
if (window.IntersectionObserver) { const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); load(); } }, { rootMargin: "800px" }); io.observe(list); } else load();
})();
