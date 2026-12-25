"""Second independent source panel plus scored EOS gate in one executable."""
from pathlib import Path
from build_m5_stream_prefside import src
from build_m5_stream_costinputs import prompts as docs
from build_m5_stream_functional import prompts as tasks

a=src.index("    const std::vector<std::vector<int>> panel = ")
b=src.index(";",a)
if len(docs)!=16 or len(tasks)!=11 or src.count("seq<16;")!=1:
    raise ValueError("unmatched panels")
src=src[:a]+'''    const std::vector<std::vector<int>> panel = getenv("M5_PREF_SCORE")
        ? std::vector<std::vector<int>>{'''+",".join(tasks)+'''}
        : std::vector<std::vector<int>>{'''+",".join(docs)+"}"+src[b:]
src=src.replace("seq<16;","seq<(int)panel.size();")
Path(".stream-lab/m5_resident_prefcheck.cu").write_text(src,encoding="utf-8")
