"""What serve-m5 (and m5) say when they cannot start: a clear message and a plain exit, not a crash and not a hang.

  python -I tools/m5_start_checks.py <serve-m5.exe> <m5.exe> <packed dir> <empty work dir> [--card]

Without --card: the cases that end before the card is used (the tokenizer's file, the arguments, the port).
With --card: also those that need the card to be free: a pack that is missing, cut, of another kind or not finished, a
release that is not there, a context too large, little of the card's memory left. The packed directory is only read;
damaged copies (small files) go to the work directory, which must be empty or not there.

A case is GREEN when the program ends by itself with an exit status of 1 or 2 and its last line on stderr has the words
expected. It is RED when it crashes (a Windows exception as the exit status), hangs, starts, or says something else.
Two cases are the other way round: with room for no experts on the card the server starts, and must say so.
Exit status 1 if a case is RED.
"""
import ctypes, os, re, shutil, socket, subprocess, sys, time

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) != 4: sys.exit(__doc__)
SERVE, M5, PACK, WORK = (os.path.abspath(a) for a in args)
CARD = "--card" in sys.argv; PORT = "8219"
for p in (SERVE, M5, os.path.join(PACK, "tok.bin"), os.path.join(PACK, "m5.bin")):
    if not os.path.exists(p): sys.exit("missing: " + p)
if os.path.isdir(WORK) and os.listdir(WORK): sys.exit("the work directory is not empty: " + WORK)
os.makedirs(WORK, exist_ok=True)
red = 0


def case(name, cmd, want, env=None, limit=240, starts=False):
    """Runs cmd until it ends; `want` is a pattern for the last line on stderr. starts: it must listen, and `want` be on some line."""
    global red
    err = os.path.join(WORK, "err.txt"); t0 = time.time(); how = None
    with open(err, "wb") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=f, stdin=subprocess.DEVNULL, env=dict(os.environ, **(env or {})))
        while p.poll() is None:
            if time.time() - t0 > limit: how = "HANGS"; break
            if b"listening on" in open(err, "rb").read(): how = "STARTS"; break
            time.sleep(0.2)
        if how: p.kill(); p.wait()
    text = open(err, "rb").read().decode("utf-8", "replace").strip(); last = text.splitlines()[-1] if text else ""
    rc = p.returncode & 0xFFFFFFFF
    if starts:
        said = [x for x in text.splitlines() if re.search(want, x)]
        how = (None if said else "STARTS WITHOUT A WORD") if how == "STARTS" else how or "DOES NOT START"
        rc = 1; last = said[0] if said else last; want = ""
    if not how and rc >= 0xC0000000: how = "CRASHES (0x%08X)" % rc
    if not how and rc not in (1, 2): how = "exit status %d" % rc
    if not how and not re.search(want, last, re.I): how = "ANOTHER MESSAGE"
    red += bool(how)
    print("%s %-34s %5.1f s  %s%s" % ("RED  " if how else "GREEN", name, time.time() - t0, (how + ": ") if how else "", last[:200] or "(nothing said)"), flush=True)


def folder(name, tok=None, pack=None):
    """A packed directory of its own: tok.bin and m5.bin as bytes given, or tok.bin copied where tok is True."""
    d = os.path.join(WORK, name); os.makedirs(d)
    if tok is True: shutil.copyfile(os.path.join(PACK, "tok.bin"), os.path.join(d, "tok.bin"))
    elif tok is not None: open(os.path.join(d, "tok.bin"), "wb").write(tok)
    if pack is not None: open(os.path.join(d, "m5.bin"), "wb").write(pack)
    return d


def serve(d, *more): return [SERVE, d, PORT, *more]


tok = open(os.path.join(PACK, "tok.bin"), "rb").read()
case("no packed directory", serve(os.path.join(WORK, "nowhere")), r"cannot load .*tok\.bin")
case("tok.bin missing", serve(folder("t0")), r"cannot load .*tok\.bin")
case("tok.bin empty", serve(folder("t1", b"")), r"cannot load .*tok\.bin")
case("tok.bin another kind of file", serve(folder("t2", b"ABCD" + tok[4:4096])), r"cannot load .*tok\.bin")
for i, part in enumerate((0.001, 0.5, 0.999)):
    case("tok.bin cut at %g %%" % (100 * part), serve(folder("c%d" % i, tok[:int(len(tok) * part)])), r"cannot load .*tok\.bin")
at = 8 if tok[4] == 1 else 12                          # the count of ids, after the mark, the version and (in version 2) the flags
for i, n in enumerate((0xFFFFFFFF, int.from_bytes(tok[at:at + 4], "little") + 1)):
    case("tok.bin with a false length (%d)" % n, serve(folder("l%d" % i, tok[:at] + n.to_bytes(4, "little") + tok[at + 4:])), r"cannot load .*tok\.bin")
case("an argument not known", serve(PACK, "--no-such-flag"), r"unknown argument")
case("a port that is refused", [SERVE, PACK, "1234"], r"refusing port")

if CARD:
    with open(os.path.join(PACK, "m5.bin"), "rb") as f: head = f.read(1 << 20)
    case("m5.bin missing", serve(folder("p0", True)), r"cannot open .*m5\.bin")
    case("m5.bin empty", serve(folder("p1", True, b"")), r"m5\.bin")
    case("m5.bin cut", serve(folder("p2", True, head)), r"m5\.bin is \d+ bytes, its header says \d+")
    case("m5.bin another kind of file", serve(folder("p3", True, b"X" * 8 + head[8:])), r"is not a version 1 pack")
    case("m5.bin not finished", serve(folder("p4", True, head[:16] + b"\0\0\0\0" + head[20:])), r"is not complete")
    nothing = os.path.join(WORK, "no-release"); os.makedirs(nothing)
    ids = os.path.join(WORK, "ids.txt"); open(ids, "w").write("1,1278,6424")
    case("the release is not there", [M5, PACK, "--ids", "@" + ids, "--greedy", "1", "--lock-experts", "--release", nothing], r"cannot open .*routed experts")
    case("a context too large", serve(PACK), r"memory|context", {"ENGINE_CTX": "4000000"})
    s = socket.socket(); s.bind(("127.0.0.1", int(PORT))); s.listen(1)
    case("the port is taken", serve(PACK), r"cannot listen")
    s.close()
    # little memory: this process holds all of the card but 6 GB (the model and no experts), then all but 3. That is less than
    # the model, but Windows moves the other program's memory to the host and the model gets its place: it starts, and says so
    cu = ctypes.WinDLL("nvcuda.dll"); ctx = ctypes.c_void_p(); free = ctypes.c_size_t(); total = ctypes.c_size_t(); held = []
    def ok(r, what):
        if r: sys.exit("the card's memory cannot be held for the last cases: %s gives %d" % (what, r))
    ok(cu.cuInit(0), "cuInit"); ok(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0), "cuCtxCreate")
    ok(cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
    def hold(leave):
        while free.value - (len(held) << 30) > (leave + 1) << 30:
            a = ctypes.c_uint64()
            if cu.cuMemAlloc_v2(ctypes.byref(a), ctypes.c_size_t(1 << 30)): break
            held.append(a)
        print("      (%d GB of the card held, about %.1f GB left)" % (len(held), free.value / 2**30 - len(held)), flush=True)
    hold(6); case("room for the model, no experts", serve(PACK), r"NO EXPERT HAS A PLACE", starts=True)
    hold(3); case("less room than the model", serve(PACK), r"NO EXPERT HAS A PLACE", starts=True)
    cu.cuCtxDestroy_v2(ctx)
print("START CHECKS:", "GREEN" if not red else "%d RED" % red); sys.exit(1 if red else 0)
