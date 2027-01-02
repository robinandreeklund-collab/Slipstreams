"""toolcalls.py <port> <out dir> [--avoid DIR] [--small N]: tool schemas, requests and calls, all written by the engine itself. The calls (held subjects
first, then the rest) are what ENGINE_IDLOG keeps; marks.json says which of its lines are which. --avoid: a folder of recorded requests (*-req.bin, an HTTP
request each) that nothing made here may resemble: a function of the same name, half the same parameters or six words in a row are struck."""
import argparse, sys, json, random, re, threading, queue, time, http.client, os, collections
ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("out"); ap.add_argument("--avoid", default=""); ap.add_argument("--small", type=int, default=0)
a = ap.parse_args(); port, O, T, small = a.port, a.out, a.avoid, a.small; random.seed(11); IDL = os.environ["IDLOG"]
SEC = """museum ticketing;beekeeping;ferry timetables;wine cellar;orchestra rehearsals;ski resort lifts;veterinary clinic;greenhouse climate;lost and found office;parking garage;seed bank;film archive;tide tables;library loans;bicycle repair shop;bakery orders;chess tournament;allotment gardens;lighthouse maintenance;blood bank;school canteen;archaeology finds;railway freight;elevator service;escape room booking;printing house;aquarium;wind farm;tailor's shop;mountain rescue;car wash;observatory telescope time;piano tuning;toy library;recycling centre;harbour berths;choir sheet music;fire drill planning;coffee roastery;translation agency;dental laboratory;snow ploughing;theatre props;horse stable;language exchange;podcast production;laundry service;fish farm;antique auction;pottery kiln;roof inspection;election polling stations;music festival stages;data centre racks;ballet school;cheese ageing;customs declarations;playground safety;postal sorting;genealogy records;sauna booking;weather balloons;moving company;optician;street lighting;vineyard harvest;board game cafe;water meter readings;conference badges;dog daycare;kite surfing school;bridge inspections;community radio;tea trading;hospital beds;drone surveys;language tests;bus lost property;climbing gym;stamp collecting;solar panels;court interpreters;shoe repair;zoo feeding;sewing patterns;airport gates;newspaper archive;camping sites;3D printing farm;firewood delivery;crossword puzzles;microscopy images;ice rink;tree felling permits;charity donations;robot vacuum fleet;origami tutorials;sound effects library;expense claims;password-free door locks""".split(";")
ANG = ["looking things up and filtering", "creating, changing and cancelling", "calculations, reports and statistics"]
HELD = set(random.Random(3).sample(SEC, 10))
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower()); seen, pars, grams = set(), [], set(); g8 = lambda s: {tuple(w[i:i + 6]) for w in [re.findall(r"\w+", s.lower())] for i in range(len(w) - 5)}
for f in os.listdir(T) if T else []:
    if not f.endswith("-req.bin"): continue
    b = open(T + "/" + f, "rb").read().partition(b"\r\n\r\n")[2]
    try: j = json.loads(b)
    except Exception: continue
    for t in j.get("tools") or []: t = t.get("function", t); seen.add(norm(t["name"])); seen.add(norm(t["name"].split(".")[-1])); pars.append(frozenset(norm(p) for p in (t.get("parameters") or {}).get("properties", {})))
    if j.get("tools"): [grams.update(g8(m["content"])) for m in j["messages"] if isinstance(m.get("content"), str) and m["role"] == "user"]
struck = collections.Counter()
def alike(t):
    if norm(t["name"]) in seen: struck["name"] += 1; return True
    p = frozenset(norm(x) for x in t["parameters"]["properties"])
    if len(p) > 1 and any(len(p & q) >= 2 and len(p & q) / len(p | q) >= 0.5 for q in pars): struck["parameters"] += 1; return True
    return False
def ask(msgs, tools=None, mt=1500, temp=0.0, think=None, seed=1):
    b = {"messages": msgs, "max_tokens": mt, "temperature": temp, "seed": seed}
    if tools: b["tools"] = tools; b["tool_choice"] = "auto"
    if think is not None: b["chat_template_kwargs"] = {"enable_thinking": think}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900); c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"}); r = json.loads(c.getresponse().read())
    return r["choices"][0]["message"]
def par(items, fn, n=16):
    q = queue.Queue(); [q.put(x) for x in enumerate(items)]; out = [None] * len(items); err = collections.Counter()
    def w():
        while True:
            try: i, x = q.get_nowait()
            except queue.Empty: return
            try: out[i] = fn(x)
            except Exception as e: err[type(e).__name__ + str(e)[:60]] += 1
    ts = [threading.Thread(target=w) for _ in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]
    if err: print("  errors", dict(err), flush=True)
    return out
def js(s):
    s = s[s.index("["):s.rindex("]") + 1]; return json.loads(s)
def lines(): return sum(1 for _ in open(IDL)) if os.path.exists(IDL) else 0
def schema(x):
    s, a, n = x
    r = ask([{"role": "user", "content": f"Invent a small programming interface for this business: {s}. Theme: {a}. Give 4 functions as a JSON array and nothing else. Each element: {{\"name\": ..., \"description\": ..., \"parameters\": {{\"type\": \"object\", \"properties\": {{...}}, \"required\": [...]}}}}. Vary them: names in snake_case, camelCase or dotted.style; between 1 and 7 parameters; types string, integer, number, boolean, array and nested object; some enums; some optional parameters with a default named in the description. Be specific to the business, with unusual names."}], temp=0.8, think=False, mt=3000, seed=n)["content"]
    L = []
    for t in js(r):
        if isinstance(t.get("parameters"), dict) and isinstance(t["parameters"].get("properties"), dict) and t["parameters"]["properties"] and not alike(t): L.append({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}})
    return s, L
def wishes(x):
    s, L, n = x
    r = ask([{"role": "user", "content": "These functions exist:\n" + json.dumps([t["function"] for t in L]) + "\n\nWrite 10 different messages a user could send that are answered by calling them, as a JSON array of strings and nothing else. Give concrete values for what is required. Messages 1-5: one function, one call. Messages 6-8: the same function called two to four times with different values, asked for in one message. Message 9: two different functions. Message 10: something related that none of the functions can do. Vary length and tone, from one short line to a paragraph. Never name a function."}], temp=0.8, think=False, mt=2500, seed=n)["content"]
    W = []
    for i, m in enumerate(js(r)):
        if not isinstance(m, str): continue
        if g8(m) & grams: struck["request"] += 1; continue
        W.append((s, L, i, m))
    return W
def call(x):
    s, L, i, m = x; R = random.Random(m); k = R.choice([1, 1, 1, 2, 3, 4]) if i < 8 else 4; T_ = L
    if i < 8 and k < len(L):
        words = set(re.findall(r"[a-z]{4,}", m.lower())); score = lambda t: -len(words & set(re.findall(r"[a-z]{4,}", json.dumps(t).lower()))); T_ = sorted(L, key=score)[:k]; R.shuffle(T_)
    a = ask([{"role": "user", "content": m}], tools=T_, mt=900); n = len(a.get("tool_calls") or [])
    if n and R.random() < 0.3:                              # the function answers, the model goes on
        ms = [{"role": "user", "content": m}, {"role": "assistant", "content": a.get("content") or "", "tool_calls": a["tool_calls"]}] + [{"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps({"status": "ok", "reference": R.randint(1000, 99999), "items": [{"label": w, "amount": R.randint(1, 90)} for w in R.sample(sorted(words if i < 8 and k < len(L) else {"first", "second", "third"}) or ["x"], 1)]})} for c in a["tool_calls"]]
        ask(ms, tools=T_, mt=500)
    return n
def fn(name, desc, **p): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in p.items()}, "required": list(p)}}}
KIT = [[fn("open_source_at", "Show a file of the project", where="path of the file"), fn("put_source", "Replace a file's whole text", where="path of the file", text="the new text"), fn("shell_line", "Run one line in the project's shell", line="what to run"), fn("hunt", "Look for a pattern in all files", needle="a regular expression"), fn("report_finished", "The work is complete", recap="what was changed")],
       [fn("viewDocument", "Read one document of the workspace", docPath="its path"), fn("swapText", "Replace a passage in a document", docPath="its path", before="the passage as it stands", after="the new passage"), fn("launchTests", "Run the test suite", selection="which tests, or all"), fn("treeOf", "List a folder", folder="its path")]]
def job(x):                                                  # a programmer at work: the engine plays the tools too
    n, task, kit, held = x; ms = [{"role": "system", "content": "You are a careful programmer who works in a small project with the tools given. Take one step at a time, and finish the work."}, {"role": "user", "content": task}]; c = 0
    for turn in range(5):
        a = ask(ms, tools=kit, mt=900); tc = a.get("tool_calls") or []
        if not tc: break
        ms.append({"role": "assistant", "content": a.get("content") or "", "tool_calls": tc}); c += len(tc)
        for t in tc:
            ms.append({"role": "tool", "tool_call_id": t.get("id", ""), "content": "@" + json.dumps(t["function"])})
        if sum(len(json.dumps(m)) for m in ms) > 9000: break
        for m in ms[-len(tc):]: m["content"] = OUT(task, m["content"][1:], n * 10 + turn)
    return c
def OUT(task, f, seed):
    return ask([{"role": "user", "content": f"You play the tools of a programmer's small Python project. The task at hand: {task}\nThe programmer called: {f}\nReply with exactly what that tool would print, at most 40 lines, nothing else."}], temp=0.7, think=False, mt=500, seed=seed)["content"]
t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:5.0f} s", *a, flush=True)
X = [(s, a, i * 3 + j) for i, s in enumerate(SEC) for j, a in enumerate(ANG)]
if small: X = [x for x in X if x[0] in HELD][:small] + [x for x in X if x[0] not in HELD][:small]
Y = [(s, L, n) for n, y in enumerate(par(X, schema)) if y for s, L in [y] if L]; say(len(X), "themes,", sum(len(L) for _, L, _ in Y), "functions kept; struck", dict(struck))
Z = [w for W in par(Y, wishes) if W for w in W]; say(len(Z), "requests; struck", dict(struck)); json.dump([Y, Z], open(O + "/made.json", "w"))
tasks = par(range(2 if small else 12), lambda n: js(ask([{"role": "user", "content": f"List 10 small programming jobs (batch {n}) on a small Python project: a bug to find, a feature to add, a refactoring, a missing test. Each one to three sentences that name files and the behaviour wanted. A JSON array of strings, nothing else."}], temp=0.9, think=False, mt=2000, seed=500 + n)["content"]))
tasks = [t for L in tasks if L for t in L if isinstance(t, str) and not g8(t) & grams]; J = [(n, t, KIT[n % 2], n % 10 == 0) for n, t in enumerate(tasks)]; say(len(J), "programming jobs"); M = {"before": lines()}
# held sectors with the first requests, then the rest. A job's played tools are logged too: they have no tools in their prompt and are left out by that.
r = par([z for z in Z if z[0] in HELD], call); M["hmid"] = lines(); par([j for j in J if j[3]], job); M["held"] = lines(); say("held:", M["held"] - M["before"], "lines; calls a reply", collections.Counter(r).most_common(6))
r = par([z for z in Z if z[0] not in HELD], call); say("train:", lines() - M["held"], "lines; calls a reply", collections.Counter(r).most_common(6)); M["gmid"] = lines(); r = par([j for j in J if not j[3]], job); M["train"] = lines(); say("with the jobs", M["train"] - M["held"], "lines; calls a job", collections.Counter(r).most_common(8)); json.dump(M, open(O + "/marks.json", "w"))
