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
md("## (b) Instalar/validar TabbyAPI + ExLlamaV3 ANTES de baixar so `exllamav3/*`"),
code('''import subprocess, os, sys
os.chdir("/content")
if not os.path.exists("tabbyAPI"):
    subprocess.run(["git","clone","--depth","1",
                    "https://github.com/theroyallab/tabbyAPI"], check=True)
os.chdir("/content/tabbyAPI")
# Instala dependencias de forma sincrona ANTES de gastar tempo baixando 6,94 GB.
# Se tentar compilar exllamav3 do fonte por minutos, abortar e reportar (nao depurar na sessao).
subprocess.run(["./start.sh","--update-deps"], stdin=subprocess.DEVNULL, check=True)
py = "/content/tabbyAPI/venv/bin/python" if os.path.exists("/content/tabbyAPI/venv/bin/python") else sys.executable
subprocess.run([py,"-c",
    "import torch, exllamav3; "
    "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'exl3', exllamav3.__version__); "
    "assert torch.cuda.is_available(), 'CUDA indisponivel'; "
    "v = tuple(int(x) for x in exllamav3.__version__.split('.')[:3]); "
    "assert v >= (1, 5, 4), f'exllamav3 {v} < 1.5.4'"], check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","huggingface_hub"], check=True)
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
code('''import subprocess, os, time, pathlib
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
py = "/content/tabbyAPI/venv/bin/python" if os.path.exists("/content/tabbyAPI/venv/bin/python") else "python3"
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
