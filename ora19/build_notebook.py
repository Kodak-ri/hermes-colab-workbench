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
via TabbyAPI, cache 65536. Smoke primeiro (testes 1, 6, 7, 12); se 2+ falhas
inaceitaveis, parar. Cota e dinheiro: teto de sessao 75 min no harness, transcript
salvo a cada teste. Confira que a conta logada e a pessoal Pro antes de conectar.
Velocidade aqui nao mede o Bazzite; isto e qualidade/comportamento."""),
md("## (a) GPU, conta e Drive (opcional)"),
code('''import subprocess, os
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
md("## (b) Instalar TabbyAPI e baixar so `exllamav3/*`"),
code('''import subprocess, os, sys
os.chdir("/content")
if not os.path.exists("tabbyAPI"):
    subprocess.run(["git","clone","--depth","1",
                    "https://github.com/theroyallab/tabbyAPI"], check=True)
subprocess.run([sys.executable,"-m","pip","install","-q","huggingface_hub"], check=True)
from huggingface_hub import snapshot_download
snapshot_download("oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR",
                  allow_patterns=["exllamav3/*"],
                  local_dir="/content/tabbyAPI/models/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR")
print("download ok:", os.listdir("/content/tabbyAPI/models/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/exllamav3")[:10])
'''),
md("## (c) Subir servidor (subprocesso, log, health-check)"),
code('''import subprocess, os, time
os.chdir("/content/tabbyAPI")
log = open("/content/tabby.log","ab")
server = subprocess.Popen(
    ["./start.sh","--model-name","Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/exllamav3",
     "--cache-size","65536","--use-generation-config","true"],
    stdout=log, stderr=subprocess.STDOUT)
print("pid", server.pid, "| log em /content/tabby.log (tail se travar)")
# Primeira subida instala PyTorch/ExLlamaV3: pode levar varios minutos.
'''),
code(harness + '''

import os
os.environ.setdefault("ORA19_STAMP", "ora19-" + time.strftime("%Y%m%d-%H%M%S"))
ids = health_check(timeout_s=1200)
print("servidor ok, modelos:", ids)
MODEL_NAME = ids[0]
'''),
md("## (d) Smoke — testes 1, 6, 7, 12 (parar se 2+ inaceitaveis)"),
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
