# Ora 1.9bpw no Colab — harness

- `ora19-colab.ipynb`: notebook pronto para upload (16 células). É o entregável.
- `harness.py`: fonte única do código embutido no notebook.
- `build_notebook.py`: remonta o notebook a partir do harness.
- `validate_offline.py`: sintaxe das células + scoring/suítes com mocks bons/ruins,
  incluindo regressões da revisão do Neon de 2026-12-30 (extract_code com
  ```c++, scoring acentuado, mailbox capacity 0, função fake no teste 1,
  `--check` sem aplicar no teste 2, reasoning_content/finish_reason).
  Sem rede, sem cota.

## Fluxo no Colab
(a) GPU/conta/Drive, relógio da sessão de 75 min começa aqui →
(b) clona TabbyAPI e instala no Python do Colab, sem venv/start.sh
(`pip install -U .[cu12] huggingface_hub`, rota do exemplo Colab oficial do
TabbyAPI; todo subprocesso imprime stdout/stderr e falha com as últimas
linhas), valida torch/CUDA + exllamav3 ≥ 1.5.4 em subprocesso limpo
**antes** de baixar só `exllamav3/*` (6,94 GB); confere
config/tokenizer/generation_config/template na pasta baixada →
(c) grava `config.yml` explícito (host 127.0.0.1, porta 5000,
`disable_auth: true`, `override_preset: null`,
`sysmem_recurrent_cache: 1024`, `max_seq_len`/`cache_size` 65536,
`cache_mode: Q8`, `chunk_size: 1024`, `max_batch_size: 1`,
`use_generation_config: true`, `vision: false`) e sobe `main.py` com o Python do Colab
em subprocesso, log em `/content/tabby.log`; health-check de até 10 min com
fail-fast em crash do processo ou HTTP 401/403 →
(d) smoke 12/1/6/7 (barato → caro), early-stop ao atingir 2 inaceitáveis →
(e) resto → (f) resumo + zip + download, resultados espelhados a cada teste
em `MyDrive/hermes-bench-colab/results/ora19-<timestamp>/` (resumo.json e
tabby.log incluídos no espelho e no zip) → (g) desliga servidor;
desconectar e excluir o runtime é manual.

## Scoring
- Código (1, 2, 3, 8): modelo devolve arquivo/script inteiro; harness executa
  suíte própria com timeout (C++ com ASan/UBSan, incluindo dst conferido,
  INT_MAX e nullptr; bash em 3 cenários git/ABI, sucesso exige patch de fato
  aplicado; Python com estresse produtor/consumidor, timeout de push e pop
  com tempo mínimo e capacity 0 rejeitada; escalonador com 12 itens, duas
  locuções distintas). Falha de suíte volta como feedback, até 3 tentativas.
  Suíte vermelha no fim = falha inaceitável nos testes 1–3, erro detectável
  no 8; `|| true` fora de comentário no 2 e baixar áudio (urllib/requests/
  http fora de comentário) no 8 são inaceitáveis por regra.
- Tool call (6): protocolo JSON no prompt com ferramentas simuladas no harness,
  erro recuperável forçado na primeira edição válida (conflito de versão
  transitório), trava de edição repetida e `TIMEOUT = 30` conferido por regex
  de linha inteira. **Limitação registrada**: não usa o parser nativo
  `muse_glimmer` do TabbyAPI (`tools=[...]` → `delta.tool_calls`), então não
  mede corrupção de tokens especiais/recipients nem a alternância
  reasoning → tool_call → role tool. Se passar aqui, o veredito de tool call
  fica condicional até um teste nativo no Bazzite/Hermes; se reprovar no
  simulado, a reprovação já é definitiva.
- Texto (4, 5, 7, 9, 10, 11, 12): gabarito explícito com normalização de
  acentos (resposta acentuada correta não é punida; invenção acentuada não
  escapa) — seções obrigatórias, frases proibidas, recall dos 4 valores
  puros plantados, JSON schema blindado (itens não-lista/não-dict/campo vazio
  = inaceitável, sem derrubar o runner) + vereditos esperados, datas/nota
  literais, invenção de resultado = inaceitável. Negação antes do verbo não
  dispara o teste 5.
- Cliente: captura `reasoning_content` e `finish_reason` (loop detectado nos
  dois buffers; `finish_reason=repetition` = loop), salva reasoning,
  finish_reason e `fallback_err` no transcript. Em HTTP 400/422 que não seja
  estouro de contexto, um retry removendo `reasoning_budget_tokens/top_k/
  min_p/seed/stream_options` — **mantendo `reasoning_effort`** para não cair
  no padrão xhigh — e registrando o erro original.
- Tokens/turnos/tempo por teste a partir do `usage` da API; se o servidor não
  mandar usage no streaming, estima por caracteres e marca `estimated_usage`.
- Abortos: 300 s sem chunk novo, loop de repetição, teto de sessão de 75 min
  desde a célula (a). `max_tokens` conta reasoning+content: curtos (6, 7, 12)
  2048 com `reasoning_budget_tokens=1200`; effort high 6144/4096; demais
  4096/2048. Exceção num teste (loop, sem saída, HTTP, erro de scoring) salva
  o transcript do erro como falha inaceitável e não derruba a célula.

## Riscos do primeiro run
1. Instalação: a rota `./start.sh --update-deps` (venv) falhou no run de
   2026-12-30 (exit 1 em 54 s; 2ª execução passou do start.sh e o import de
   torch/exllamav3 no venv falhou em 2,7 s sem stderr visível; ~13 min de T4
   queimados, nenhum teste rodou). Causa provável: start.sh cria venv
   procurando Python/uv próprios e instala torch+exllamav3 do zero, ignorando
   o ambiente do Colab (Python 3.13, torch 2.14.1+cu130); o venv resultante
   ficou sem os pacotes ou com wheel incompatível. Correção: rota oficial do
   exemplo Colab do TabbyAPI, `pip install -U .[cu12]` no Python do Colab
   (extra cu12 traz torch+exllamav3 em wheels casados, pode trocar o torch
   pré-instalado), sem venv, saída de todo subprocesso impressa e validação
   em subprocesso limpo antes do download. Risco residual: o pin de
   torch/exllamav3 do extra cu12 pode mudar (rolling release, sem pin de
   commit) e wheel × sm_75 continua sendo a etapa que mais quebra; se o pip
   passar de ~10 min ou falhar, a causa agora sai na célula — abortar e
   reportar, não depurar na sessão.
2. Estrutura da pasta `exllamav3/` no repo da Ora: a célula (b) lista os
   arquivos e avisa se config/tokenizer/generation_config/template faltarem
   (podem estar na raiz do repo, fora do `allow_patterns`).
3. Parser do TabbyAPI: conferir no `/content/tabby.log` se `muse_glimmer` foi
   auto-detectado e se reasoning/content separam já no teste 12.
4. KV em Q8 fixado no config e registrado no resumo.json; comparação com uma
   rodada futura (2.5bpw) deve usar o mesmo `cache_mode`.
5. Teste 7: ~134 mil caracteres com filler variado, estimativa de 43–50 mil
   tokens reais, folga dentro dos 65536. Se a API retornar erro de contexto,
   é falha de harness, não do modelo: reduzir o filler e reportar.
6. Throughput da T4 em prefill de ~50k e effort high é desconhecido; o tempo
   do smoke diz se os 12 testes cabem no teto de 75 min.
7. Scoring de texto é por gabarito lexical: pode punir sinônimo fora da lista
   ou aprovar resposta vazia com as palavras certas. Transcript completo
   (com reasoning) vai salvo para revisão da fronteira; classificação
   automática é triagem, não veredito final.
8. Download do HF sem token: repo público, mas rate limit anônimo pode deixar
   os 6,94 GB lentos. Não logar conta pessoal no notebook sem necessidade.
