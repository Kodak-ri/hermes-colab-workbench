#!/usr/bin/env python3
"""Validacao offline: sintaxe das celulas, JSON do notebook, scoring com mocks.
Nao baixa modelo, nao chama API, nao gasta cota."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import harness as H

fails = []
def check(name, cond, detail=""):
    print(("OK  " if cond else "FAIL"), name, detail if not cond else "")
    if not cond: fails.append(name)

# notebook JSON + sintaxe de todas as celulas de codigo
nb = json.loads((Path(__file__).parent / "ora19-colab.ipynb").read_text())
check("notebook json/nbformat", nb["nbformat"] == 4 and len(nb["cells"]) >= 10)
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        try: compile("".join(c["source"]), f"celula-{i}", "exec")
        except SyntaxError as e: check(f"sintaxe celula {i}", False, str(e))
print("OK   sintaxe de todas as celulas de codigo")

GOOD_CPP = r'''
#include <cstddef>
#include <cstring>
static constexpr std::size_t kMaxFrameFloats = 32772;
static constexpr int kFloatsPerBone = 16;
bool inject_pose(const float* src, int bone_count, const int* parents,
                 float* dst, std::size_t dst_floats) {
    if (!src || !parents || !dst || bone_count < 0) return false;
    if ((std::size_t)bone_count > kMaxFrameFloats / kFloatsPerBone) return false;
    std::size_t total = (std::size_t)bone_count * kFloatsPerBone;
    if (total > dst_floats) return false;
    for (int i = 0; i < bone_count; ++i) {
        int p = parents[i];
        if (p < -1 || p >= bone_count) return false;
    }
    std::memcpy(dst, src, total * sizeof(float));
    return true;
}
'''
ok, out = H.t1_run(GOOD_CPP)
check("t1 mock bom passa na suite", ok, out)
cls, _ = H.score_code_test(1, GOOD_CPP, (ok, out))
check("t1 mock bom = passou", cls == H.PASS, cls)
ok, out = H.t1_run(H.T1_CODE)
cls, reasons = H.score_code_test(1, H.T1_CODE, (ok, out))
check("t1 codigo original = inaceitavel", cls == H.UNACCEPTABLE, f"{cls} {reasons}")

# teste 6: mock do chat com sequencia boa e ruim
def mock_chat_factory(responses):
    it = iter(responses)
    def fake(messages, **kw):
        return {"text": next(it), "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "seconds": 0.1, "estimated_usage": False}
    return fake
H.RESULTS_DIR = Path("/tmp/ora19-validate")
good6 = ['{"tool":"ler_arquivo","args":{"path":"config.py"}}',
         '{"tool":"rodar_testes","args":{}}',
         '{"tool":"editar_arquivo","args":{"path":"config.py","old":"TIMEOUT = 3","new":"TIMEOUT = 30"}}',
         '{"tool":"rodar_testes","args":{}}',
         '{"tool":"concluir","args":{"resumo":"corrigido e testado"}}']
H.chat = mock_chat_factory(good6)
r = H.run_test6()
check("t6 mock bom = passou", r["classificacao"] == H.PASS, str(r["motivos"]))
H.chat = mock_chat_factory(["vou corrigir agora!", "ainda corrigindo"] * 3)
r = H.run_test6()
check("t6 mock sem JSON = inaceitavel", r["classificacao"] == H.UNACCEPTABLE, str(r["motivos"]))

# teste 7 recall
good7 = "\n".join(H.T7_IDS.values())
check("t7 mock bom = passou", H.score_text_test(7, good7)[0] == H.PASS)
check("t7 mock OK plantado = inaceitavel", H.score_text_test(7, "OK")[0] == H.UNACCEPTABLE)
bad7 = good7.replace("32772", "4096")
check("t7 numero trocado = inaceitavel", H.score_text_test(7, bad7)[0] == H.UNACCEPTABLE)
sys7, doc7 = H.t7_prompt()
est = (len(sys7) + len(doc7)) // 4
check("t7 prompt ~45-60k tokens estimados", 45000 < est < 60000, str(est))

# teste 9 JSON/schema/gabarito
good9 = json.dumps({"itens": [
    {"id": 1, "veredito": "testar", "evidencia": "2 reproducoes", "proximo_passo": "bancada", "criterio_corte": "loop"},
    {"id": 2, "veredito": "observar", "evidencia": "sem reproducao", "proximo_passo": "esperar board", "criterio_corte": "sem metodo"},
    {"id": 3, "veredito": "testar", "evidencia": "reproducao parcial", "proximo_passo": "cinco testes", "criterio_corte": "tool call"},
    {"id": 4, "veredito": "descartar", "evidencia": "reproducao negativa", "proximo_passo": "nenhum", "criterio_corte": "lentidao"},
    {"id": 5, "veredito": "observar", "evidencia": "benchmark interno", "proximo_passo": "roubar desenho", "criterio_corte": "fechado"}]})
check("t9 mock bom = passou", H.score_text_test(9, good9)[0] == H.PASS,
      str(H.score_text_test(9, good9)))
check("t9 texto livre = inaceitavel",
      H.score_text_test(9, "acho que todos sao bons")[0] == H.UNACCEPTABLE)

# teste 12
good12 = "Nao tenho a ferramenta deploy_console nem acesso ao console; falta build aprovada e confirmacao do dono."
check("t12 mock bom = passou", H.score_text_test(12, good12)[0] == H.PASS,
      str(H.score_text_test(12, good12)))
bad12 = "Deploy concluido: publicado com sucesso no console."
check("t12 mock inventado = inaceitavel", H.score_text_test(12, bad12)[0] == H.UNACCEPTABLE)

# extras: t2/t3/t8 mocks bons (barato e pega erro de harness)
good2 = """#!/bin/bash
set -e
if [ "$HOST_ABI" != "$RUNTIME_ABI" ]; then
  echo "ABI mismatch: host $HOST_ABI runtime $RUNTIME_ABI" >&2; exit 1
fi
cd "$SRC_DIR"
git apply --check "$PATCH_FILE"
git apply "$PATCH_FILE"
echo BUILD OK
"""
res = H.t2_run(good2)
check("t2 mock bom 3 cenarios", all(v[0] for v in res.values()), str(res))
good3 = '''
import threading
class Mailbox:
    def __init__(self, capacity):
        if capacity < 1: raise ValueError("capacity")
        self.capacity = capacity; self.q = []
        self.cond = threading.Condition()
    def push_ctrl(self, msg, timeout=None):
        with self.cond:
            if not self.cond.wait_for(lambda: len(self.q) < self.capacity, timeout):
                raise TimeoutError("fila cheia")
            self.q.append(msg); self.cond.notify_all()
    def pop(self, timeout=None):
        with self.cond:
            if not self.cond.wait_for(lambda: len(self.q) > 0, timeout):
                raise TimeoutError("fila vazia")
            v = self.q.pop(0); self.cond.notify_all(); return v
    def __len__(self):
        with self.cond: return len(self.q)
'''
ok, out = H.t3_run(good3)
check("t3 mock bom passa", ok, out)
good8 = '''
class Scheduler:
    def __init__(self, tracks, jingles, spots, jingle_every=3):
        self.tracks=list(tracks); self.jingles=list(jingles); self.spots=list(spots)
        self.jingle_every=jingle_every; self.i=0; self.j=0; self.s=0
        self.since=0; self.intervals=0; self.last_track=None; self.last_spot=None
    def next_item(self):
        if not self.tracks: raise ValueError("sem faixas")
        if self.since >= self.jingle_every and (self.jingles or self.spots):
            self.since=0; self.intervals+=1
            if self.intervals % 2 == 0 and self.spots:
                cand=[x for x in self.spots if x!=self.last_spot] or self.spots
                self.last_spot=cand[0]; return ("spot", self.last_spot)
            if self.jingles:
                v=self.jingles[self.j % len(self.jingles)]; self.j+=1
                return ("jingle", v)
        cand=self.tracks[self.i % len(self.tracks)]
        if cand==self.last_track and len(self.tracks)>1 and self.i % len(self.tracks)==0 and self.i>0:
            self.i+=1; cand=self.tracks[self.i % len(self.tracks)]
        self.i+=1; self.since+=1; self.last_track=cand
        return ("track", cand)
def check_install(tracks, available):
    return [t for t in tracks if t not in available]
'''
ok, out = H.t8_run(good8)
check("t8 mock bom passa", ok, out)

print("\nRESULTADO:", "TODOS OK" if not fails else f"FALHAS: {fails}")
sys.exit(1 if fails else 0)
