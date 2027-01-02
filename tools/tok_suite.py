"""The tokenizer's tests in one go. Processor only, no GPU.

    python tools/tok_suite.py <model dir> <packed dir> [<model dir> <packed dir> ...]

Needs tiktoken (Qwen4) or tokenizers (Qwen3.5) in this Python, and the MSVC build tools. For every model:

  reference   the ids against the model's own tokenizer (tools/check_tok.py), long pieces that never split included
  order       the two ways of merging a piece against the plain rule
  time        pieces that never split, 100 kB and 1 MB
  threads     four texts at a time against each on its own
and for the code itself, so that it runs on AMD and Intel alike:
  plain build     compiled for any 64-bit x86 processor, and its machine code searched for newer instructions
  AVX2, AVX-512   the same source compiled for those, run where the processor has them: the same ids
"""
import ctypes, glob, os, re, shutil, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 3 or len(sys.argv) % 2 == 0:
    sys.exit(__doc__)
models = [(sys.argv[i], sys.argv[i + 1]) for i in range(1, len(sys.argv), 2)]


def processor():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip() + ", " + winreg.QueryValueEx(k, "VendorIdentifier")[0]
    return "unknown"


def has(feature):                                  # PF_AVX2_INSTRUCTIONS_AVAILABLE 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE 41
    return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(feature))


def environment():
    if shutil.which("cl"):
        return dict(os.environ)
    for v in glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"):
        out = subprocess.run(f'"{v}" >nul 2>&1 && set', shell=True, capture_output=True, text=True, errors="replace").stdout
        env = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
        if env:
            return env
    sys.exit("cl.exe not found: run vcvars64.bat first")


env, d, failed = environment(), tempfile.mkdtemp(prefix="tok_suite_"), []
cl = shutil.which("cl", path=env.get("PATH") or env.get("Path"))
dumpbin = shutil.which("dumpbin", path=env.get("PATH") or env.get("Path"))


def build(name, source, *flags):
    exe = os.path.join(d, name + ".exe")
    r = subprocess.run([cl, "/nologo", "/O2", "/EHsc", "/std:c++17", "/utf-8", *flags, os.path.join(here, source), "/Fe:" + exe, "/Fo:" + os.path.join(d, name + ".obj")],
                       env=env, capture_output=True, text=True, errors="replace")
    if r.returncode:
        sys.exit("build failed: " + name + "\n" + r.stdout + r.stderr)
    return exe


def step(name, ok, note=""):
    print(f"{'passed' if ok else 'FAILED':7} {name}{': ' + note if note else ''}", flush=True)
    if not ok:
        failed.append(name)


print("processor:", processor())
builds = [("plain", build("plain", "tok_suite.cpp"), True), ("AVX2", build("avx2", "tok_suite.cpp", "/arch:AVX2"), has(40)), ("AVX-512", build("avx512", "tok_suite.cpp", "/arch:AVX512"), has(41))]
driver = build("tok_test", "tok_test.cpp")

# Everything up to SSE2 is part of 64-bit x86. VEX and EVEX instructions begin with v; the rest are listed by name.
newer = re.compile(r"^(v[a-z]+\w*|p(shufb|alignr|hadd\w*|hsub\w*|abs[bwd]|sign[bwd]|mulhrsw|maddubsw|blend\w*|test|mulld|muldq|min[su][bdw]\w*|max[su][bdw]\w*|movsx\w+|movzx\w+|extr[bdq]|insr[bdq]|cmpeqq|cmpgtq|cmp[ei]str\w|ackusdw|opcnt|clmul\w*|ext|dep)|"
                   r"blend\w+|round[sp][sd]|dpp[sd]|insertps|extractps|movntdqa|crc32|aes\w+|sha\d\w+|lzcnt|tzcnt|andn|bextr|bls\w+|bzhi|mulx|rorx|sarx|shlx|shrx|movbe|lddqu|movddup|movs[hl]dup|h(add|sub)p[sd]|addsubp[sd])$")
baseline = {"pminsw", "pmaxsw", "pminub", "pmaxub"}


def found(name):
    asm = subprocess.run([dumpbin, "/nologo", "/disasm:nobytes", os.path.join(d, name + ".obj")], env=env, capture_output=True, text=True, errors="replace").stdout
    ops = [m.group(1) for m in re.finditer(r"^\s+[0-9A-F]{8,16}: (?:(?:rep|repne|lock) )?(\w+)", asm, re.M)]
    return len(ops), sorted({o for o in ops if newer.match(o) and o not in baseline})


count, ops = found("plain")
step("plain build runs on any 64-bit x86 processor", count > 1000 and not ops, f"{count} instructions, newer than SSE2: {', '.join(ops) or 'none'}")
step("the search does find newer instructions", bool(found("avx2")[1]), "tried on the AVX2 build")

for model, packed in models:
    print("\n" + packed)
    r = subprocess.run([sys.executable, os.path.join(here, "check_tok.py"), model, packed, driver], cwd=os.path.dirname(here), capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print("  " + (r.stdout + r.stderr).strip().replace("\n", "\n  "))
    step("reference", r.returncode == 0)
    sums = {}
    for name, exe, runs in builds:
        if not runs:
            print(f"skipped {name}: this processor does not have it")
            continue
        r = subprocess.run([exe, os.path.join(packed, "tok.bin")], capture_output=True, text=True, errors="replace")
        if name == "plain" or r.returncode:
            print(r.stdout.rstrip())
        step(f"order, time and threads, {name} build", r.returncode == 0)
        m = re.search(r"sum\s+(\w+)", r.stdout); sums[name] = m.group(1) if m else None
    step("the same ids from every build", len(set(sums.values())) == 1 and None not in sums.values(), ", ".join(sums))

shutil.rmtree(d, ignore_errors=True)
print("\n" + (f"{len(failed)} FAILED: " + "; ".join(failed) if failed else "all passed"))
sys.exit(bool(failed))
