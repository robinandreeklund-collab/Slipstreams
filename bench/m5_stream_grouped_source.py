"""Read the grouped CLI revision used by the original width experiments."""
import subprocess

def grouped_source():
    revision="5bcabfed8dbe7e4703cfd5de9cfe1c414b34e120"
    return subprocess.check_output(["git","show",revision+":engine/m5.cu"]).decode("utf-8").replace("\r\n","\n")
