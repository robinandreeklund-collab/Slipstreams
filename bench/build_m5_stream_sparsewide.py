"""Isolate sparse prefill scratch from MTP verifier and snapshot capacity."""
from pathlib import Path
from build_m5_stream_sparseprobe import src

a=src.index("        const size_t score_values = m5_score_elements(")
b=src.index("        qin = card<float>",a)
part=src[a:b]
if part.count("round_capacity()")!=13:
    raise ValueError(f"unmatched allocation block {part.count('round_capacity()')}")
src=src[:a]+part.replace("round_capacity()","probe_capacity")+src[b:]
a=src.index("    void attention_rows(")
b=src.index("        const int score_ctx =",src.index("    void attention_bb(",a))
part=src[a:b]
if part.count("round_capacity()")!=4:
    raise ValueError("unmatched attention guards")
src=src[:a]+part.replace("round_capacity()","probe_capacity")+src[b:]
src=src.replace("    int probe_width = 0;", """    static constexpr int probe_capacity = 32;
    static_assert(probe_capacity * iH <= BT && probe_capacity >= bMaxVR);
    int probe_width = 0;""")
a='strcmp(test,"0") && strcmp(test,"4")'
if src.count(a)!=1:
    raise ValueError("width parser")
src=src.replace(a,a+' && strcmp(test,"8") && strcmp(test,"16") && strcmp(test,"32")')
Path(".stream-lab/m5_sparsewide.cu").write_text(src,encoding="utf-8")
