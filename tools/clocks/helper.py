"""Sets the card's core and memory clock offsets for tune.py. Run it as administrator; it does nothing else.

    python -I tools/clocks/helper.py

It reads state/want.json, which tune.py renews every few seconds, and refuses anything outside CORE and MEM. Both offsets
go back to 0 when that file is older than 45 s, when it cannot be read, and on Ctrl-C. Voltage and power are never touched.
"""
import ctypes as C, json, os, sys, time

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state")
CORE, MEM = (0, 300), (0, 3000)          # MHz of offset: the only values this program will set
STALE = 45                               # seconds without a new request before both go back to 0


class Offset(C.Structure):               # nvmlClockOffset_v1_t
    _fields_ = [(x, C.c_uint) for x in ("version", "type", "pstate")] + [(x, C.c_int) for x in ("mhz", "low", "high")]


def library():
    return C.WinDLL(os.path.join(os.environ["SystemRoot"], "System32", "nvml.dll")) if os.name == "nt" else C.CDLL("libnvidia-ml.so.1")


def put(nv, core, mem):
    """Both offsets in every performance state the card has; returns what the driver refused."""
    if nv.nvmlInit_v2(): return ["NVML does not start"]
    card = C.c_void_p()                  # taken anew each time: a handle does not outlive a driver reset
    if nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(card)): return ["no card"]
    bad, seen = [], 0
    for name, kind, mhz in (("core", 0, core), ("memory", 2, mem)):
        for p in (0, 1, 2):
            o = Offset(C.sizeof(Offset) | 1 << 24, kind, p)
            if nv.nvmlDeviceGetClockOffsets(card, C.byref(o)): continue
            seen += 1
            if o.mhz == mhz: continue
            o = Offset(C.sizeof(Offset) | 1 << 24, kind, p, mhz)
            r = nv.nvmlDeviceSetClockOffsets(card, C.byref(o))
            if r: bad.append(f"{name} P{p}: " + ("needs administrator" if r == 4 else f"NVML error {r}"))
    return bad if seen else ["the card takes no clock offsets"]


def swap(name, value):
    """Writes a whole file in one step. Windows refuses the swap while the other side reads, so it tries again."""
    path = os.path.join(STATE, name)
    for _ in range(50):
        try:
            with open(path + ".tmp", "w") as f: json.dump(value, f)
            os.replace(path + ".tmp", path); return
        except OSError: time.sleep(.02)


def read(name):
    path = os.path.join(STATE, name)
    for i in range(50):
        try:
            with open(path) as f: return json.load(f)
        except FileNotFoundError: return None
        except (OSError, ValueError):
            if i == 49: raise
            time.sleep(.02)


def wanted():
    w = read("want.json")
    if not w or time.time() - w["t"] > STALE: return 0, 0
    core, mem = int(w["core"]), int(w["mem"])
    if not (CORE[0] <= core <= CORE[1] and MEM[0] <= mem <= MEM[1]): raise ValueError(f"{core}, {mem} is outside the limits")
    return core, mem


def main():
    os.makedirs(STATE, exist_ok=True); nv = library(); last = None
    print(f"Clock helper: core {CORE[0]} to {CORE[1]}, memory {MEM[0]} to {MEM[1]} MHz of offset. Ctrl-C puts the card back.", flush=True)
    try:
        while True:
            try: w = wanted()
            except Exception as x: w = (0, 0); print("refused, back to 0:", x, flush=True)
            bad = put(nv, *w)
            if w != last or bad: print(time.strftime("%H:%M:%S"), "core %+d, memory %+d" % w, "; ".join(bad) or "ok", flush=True)
            last = w; swap("got.json", dict(core=w[0], mem=w[1], errors=bad, t=time.time())); time.sleep(1)
    except KeyboardInterrupt: pass
    finally: print("back to 0:", "; ".join(put(nv, 0, 0)) or "ok")


if __name__ == "__main__": sys.exit(main())
