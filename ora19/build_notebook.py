#!/usr/bin/env python3
"""Monta o .ipynb a partir de harness.py (fonte unica)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
harness = (HERE / "harness.py").read_text()

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": src.splitlines(True)}

cells = [
md("""# Ora 1.9bpw — testes de qualidade (Colab T4)

Modelo: `oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR`, pasta `exllamav3/` (6,94 GB),
via TabbyAPI (config.yml explicito: disable_auth, max_seq_len/cache 65536,
cache_mode Q8), instalacao validada antes do download. Smoke primeiro, do mais
barato ao mais caro (testes 12, 1, 6, 7) com early-stop; se 2+ falhas
inaceitaveis, parar. Cota e dinheiro: teto de sessao 75 min no harness, transcript
salvo a cada teste. Confira que a conta logada e a pessoal Pro antes de conectar.
Velocidade aqui nao mede o Bazzite; isto e qualidade/comportamento."""),
md("## (a) GPU, conta e Drive (opcional)"),
code('''import subprocess, os, time
os.environ.setdefault("ORA19_SESSION_START", str(time.time()))  # teto de 75 min conta daqui
print(subprocess.run(["nvidia-smi","--query-gpu=name,compute_cap,memory.total",
                      "--format=csv"], capture_output=True, text=True).stdout)
# Esperado: Tesla T4, compute_cap 7.5. Se vier outra GPU, o teste de qualidade
# continua valido, mas registre no relatorio.
MONTAR_DRIVE = True
if MONTAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    print("Drive montado; resultados espelhados a cada teste.")
else:
    print("Sem Drive: resultados so no zip final. Baixe antes de desligar.")
'''),
md("## (b) Instalar TabbyAPI no Python do Colab (sem venv/start.sh) e baixar so `exllamav3/*`"),
code('''import subprocess, os, sys, shutil, time
# Rota oficial do exemplo Colab do TabbyAPI: pip install .[cu12] no Python do
# Colab e python main.py. O start.sh/venv falhou em 2026-12-30 (exit 1 em 54 s;
# na 2a execucao o import no venv falhou sem stderr visivel). Sem venv: o extra
# cu12 traz torch+exllamav3 em wheels casados (pode trocar o torch do Colab).
def run(cmd, timeout_s=900):
    print("$", " ".join(cmd), flush=True)
    t0 = time.time(); tail = []
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail.append(line); tail = tail[-60:]
            if time.time() - t0 > timeout_s:
                proc.kill(); proc.wait()
                raise RuntimeError("timeout de %ds em: %s\\n%s" % (timeout_s, cmd[0], "".join(tail)))
    finally:
        if proc.poll() is None: proc.kill()
    rc = proc.wait()
    print("[rc=%d em %.0fs]" % (rc, time.time() - t0), flush=True)
    if rc != 0:
        raise RuntimeError("comando falhou rc=%d: %s\\n--- ultimas linhas ---\\n%s"
                           % (rc, " ".join(cmd), "".join(tail)))
print("python", sys.version)
try:
    import torch
    print("torch pre-instalado", torch.__version__, "cuda", torch.version.cuda,
          "disponivel", torch.cuda.is_available())
except Exception as e:
    print("torch pre-instalado ilegivel:", repr(e))
os.chdir("/content")
if not os.path.exists("tabbyAPI/pyproject.toml"):
    if os.path.exists("tabbyAPI"): shutil.rmtree("tabbyAPI")
    run(["git","clone","--depth","1","https://github.com/theroyallab/tabbyAPI"], 300)
os.chdir("/content/tabbyAPI")
if os.path.isdir("venv"):  # resto da tentativa com start.sh; nao usar
    shutil.rmtree("venv"); print("venv antigo removido")
run([sys.executable,"-m","pip","install","-U",".[cu12]","huggingface_hub"], 1200)
# Valida em subprocesso limpo (traceback inteiro na saida) ANTES do download.
run([sys.executable,"-c",
     "import torch, exllamav3; "
     "print('torch', torch.__version__, 'cuda', torch.version.cuda, "
     "'disponivel', torch.cuda.is_available(), 'exl3', exllamav3.__version__); "
     "assert torch.cuda.is_available(), 'CUDA indisponivel'; "
     "print('gpu', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); "
     "v = tuple(int(x) for x in exllamav3.__version__.split('+')[0].split('.')[:3]); "
     "assert v >= (1, 5, 4), f'exllamav3 {v} < 1.5.4'"], 600)
from huggingface_hub import snapshot_download
snapshot_download("oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR",
                  allow_patterns=["exllamav3/*"],
                  local_dir="/content/tabbyAPI/models/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR")
arquivos = os.listdir("/content/tabbyAPI/models/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/exllamav3")
print("download ok:", arquivos[:20])
for esperado in ("config.json", "tokenizer.json", "generation_config.json"):
    print(esperado, "presente" if esperado in arquivos else "AUSENTE - conferir antes do smoke")
print("chat_template:", [a for a in arquivos if "template" in a] or "nenhum arquivo de template listado")
'''),
md("## (c) Subir servidor (config.yml explicito, subprocesso, log, health-check fail-fast)"),
code('''import subprocess, os, sys, time, pathlib
os.chdir("/content/tabbyAPI")
pathlib.Path("config.yml").write_text("""network:
  host: 127.0.0.1
  port: 5000
  disable_auth: true
sampling:
  override_preset: null
memory:
  sysmem_recurrent_cache: 1024
model:
  model_name: Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/exllamav3
  max_seq_len: 65536
  cache_size: 65536
  cache_mode: Q8
  chunk_size: 1024
  max_batch_size: 1
  use_generation_config: true
  vision: false
""")
py = sys.executable  # mesmo Python do Colab onde a celula (b) instalou
log = open("/content/tabby.log","ab")
server = subprocess.Popen([py, "main.py"], stdin=subprocess.DEVNULL,
                          stdout=log, stderr=subprocess.STDOUT)
print("pid", server.pid, "| log em /content/tabby.log (tail se travar)")
'''),
code(harness + '''

import os
os.environ.setdefault("ORA19_STAMP", "ora19-" + time.strftime("%Y%m%d-%H%M%S"))
ids = health_check(timeout_s=600, proc=server)
print("servidor ok, modelos:", ids)
MODEL_NAME = ids[0]
'''),
md("## (d) Smoke — testes 12, 1, 6, 7, barato -> caro (early-stop em 2 inaceitaveis)"),
code("smoke = run_smoke()"),
md("## (e) Resto dos testes (so se o smoke passou no portao)"),
code('''bad = [r for r in smoke if r["classificacao"] == UNACCEPTABLE]
if len(bad) >= 2:
    print("SMOKE REPROVOU: nao rodar o resto sem decisao do Raphael.")
else:
    resto = run_rest()
'''),
md("## (f) Resumo, Drive e zip"),
code('''summary = summarize()
z = make_zip()
print("zip:", z)
try:
    from google.colab import files
    files.download(str(z))
except Exception as e:
    print("download automatico indisponivel:", e)
'''),
md("## (g) Desligar servidor (depois, desconectar e excluir o runtime)"),
code('''server.terminate()
try: server.wait(timeout=30)
except Exception: server.kill()
print("servidor desligado. Agora: Runtime > Desconectar e excluir.")
'''),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
      "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.12"},
      "accelerator": "GPU", "colab": {"gpuType": "T4"}},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "ora19-colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("notebook:", out, len(cells), "celulas")
