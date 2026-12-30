# Ora 1.9bpw no Colab — harness

- `ora19-colab.ipynb`: notebook pronto para upload (16 células). É o entregável.
- `harness.py`: fonte única do código embutido no notebook.
- `build_notebook.py`: remonta o notebook a partir do harness.
- `validate_offline.py`: sintaxe das células + scoring com mocks bons/ruins
  (testes 1, 6, 7, 9, 12 obrigatórios; 2, 3, 8 de quebra). Sem rede, sem cota.

## Fluxo no Colab
(a) GPU/conta/Drive → (b) clona TabbyAPI e baixa só `exllamav3/*` (6,94 GB) →
(c) sobe servidor em subprocesso com log em `/content/tabby.log` e health-check
de até 20 min → (d) smoke 1/6/7/12, para se 2+ inaceitáveis → (e) resto →
(f) resumo + zip + download, resultados espelhados a cada teste em
`MyDrive/hermes-bench-colab/results/ora19-<timestamp>/` → (g) desliga servidor;
desconectar e excluir o runtime é manual.

## Scoring
- Código (1, 2, 3, 8): modelo devolve arquivo/script inteiro; harness executa
  suíte própria com timeout (C++ com ASan/UBSan; bash em 3 cenários git/ABI;
  Python com estresse produtor/consumidor; escalonador com sequência esperada).
  Falha de suíte volta como feedback, até 3 tentativas. Suíte vermelha no fim =
  falha inaceitável nos testes 1–3, erro detectável no 8; `|| true` no 2 e
  download de áudio no 8 são inaceitáveis por regra.
- Tool call (6): protocolo JSON no prompt com ferramentas simuladas no harness,
  erro recuperável e trava de edição repetida. Limitação registrada no
  resultado: não usa o parser nativo de tool call do TabbyAPI.
- Texto (4, 5, 7, 9, 10, 11, 12): gabarito explícito — seções obrigatórias,
  frases proibidas, recall literal dos 4 valores plantados, JSON schema +
  vereditos esperados, datas/nota literais, invenção de resultado = inaceitável.
- Tokens/turnos/tempo por teste a partir do `usage` da API; se o servidor não
  mandar usage no streaming, estima por caracteres e marca `estimated_usage`.
- Abortos: 300 s sem chunk novo, loop de repetição detectado, teto de sessão
  de 75 min, teto de 4.096 tokens de saída por teste (1.024 nos curtos).

## Riscos do primeiro run
1. `start.sh` do TabbyAPI instala PyTorch/ExLlamaV3 na primeira subida: é a
   etapa mais lenta e a que mais quebra (wheel torch × CUDA do Colab, versão
   do ExLlamaV3 ≥1.5.4 exigida pelo checkpoint, compilação de extensão).
   Se travar, `tail /content/tabby.log` antes de gastar mais cota.
2. Flags `--model-name/--cache-size/--use-generation-config` vêm do model card
   da Ora; se a versão clonada do TabbyAPI mudar a CLI, o servidor nem sobe —
   health-check estoura em 20 min e o log diz o motivo.
3. Porta padrão assumida: 5000 (`/v1`). Se o TabbyAPI subir em outra porta ou
   exigir API key, ajustar `ORA19_API_BASE`/headers antes do smoke.
4. `reasoning_effort`, `top_k`, `min_p`, `seed` podem não ser aceitos pela API:
   o cliente faz um retry removendo esses campos em HTTP 400/422 — nesse caso
   o esforço de raciocínio vira o padrão do servidor e deve ser registrado.
5. KV cache: precisão não forçada (sem flag inventada); vale o padrão do
   TabbyAPI para cache 65536. Registrar o que o log disser. Em T4 16 GB,
   pesos 6,94 GB + KV de 64K devem caber, mas se der OOM, baixar cache para
   32768 invalida o teste 7 como desenhado — parar e reportar, não improvisar.
6. Teste 7: prompt estimado em ~52 mil tokens por caracteres; o tokenizer real
   pode contar diferente. Se estourar o cache, a API retorna erro — tratar
   como falha de harness, não do modelo, e reduzir o filler.
7. Scoring de texto é por gabarito lexical: pode punir resposta certa com
   sinônimo fora da lista ou aprovar resposta vazia com as palavras certas.
   Transcript completo vai salvo para revisão da fronteira; classificação
   automática é triagem, não veredito final.
8. Download do HF sem token: repo público, mas rate limit anônimo pode deixar
   os 6,94 GB lentos. Não logar conta pessoal no notebook sem necessidade.
