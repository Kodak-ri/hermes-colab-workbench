# Análise da bancada Colab — Eletron, 27/12/2026

Run final: `run_20261228_013322Z` (conta pessoal Pro, T4 RAM alta, ~40 min, ~1,3–1,5 CU estimadas, encerrada por ordem do Raphael).
Artefatos no Drive: `hermes-bench-colab/results/run_20261228_013322Z/` (smoke, ngl_attempts, speed JSON do Qwen4, logs do servidor; relatórios consolidados não gerados porque as células ficaram na fila até a exclusão do runtime).

## Números medidos

Qwen4-35B-A3B Ora 2.6bpw + tabela N-gram, ngl forçado 41/41 sob teto MPS de 7.168 MiB, `--cpu-moe`, contexto 64K, KV q8_0:

- 1K (1.011 tokens), decode 256: prefill 16,2 / 17,6 tok/s; decode 5,48 / 5,57 tok/s (mediana ~5,53); TTFT ~63 s.
- 12K (11.905 tokens): prefill 39,8 tok/s, timeout de 300 s, aborto precoce; Frente 2 (cinco testes agênticos) pulada pelo pipeline.
- Sessão anterior com fit automático (ngl 0/31): decode 1K mediano 5,65 tok/s, TTFT ~62,8 s; 12K também estourou 300 s.
- Glimmer 1.5 Ora 3.1bpw: ngl estimado 30/52 sob o teto; interrompido na subida do servidor, sem número de probe. Na sessão anterior, com fit-target de 256 MiB, não imprimiu nem a primeira repetição em ~11 min.

## Comparação com relatos de setup parecido

- Qwen4 UD-Q4_K_XL a 80 tok/s de decode em RTX 3060 12 GB + 48 GB DDR4 (relato em r/LocalLLaMA, 24/12/2026).
- Nano 95B GSQ-RCO a 67,2 tok/s a 64K em RTX 3070 8 GB no Strata (relato de 25/12/2026, RAM não informada).
- Basalt-Ampere levando Qwen4 de 100 para 303 tok/s em RTX 3090 (relato do autor, com drafter).
- Consenso do post sobre Glimmer em RTX 3070 8 GB + 32 GB RAM: carrega, mas 2–5 tok/s estimados para denso 30B com a maior parte fora da VRAM; recomendação repetida de MoE.

A bancada deu 5,53 tok/s onde relatos dão 67–303. Não é o modelo 15× pior; é outro desenho de medição.

## O que deu errado e o que é diferente (ordem de peso)

1. **Tabela N-gram de 11,52 GB via mmap em disco virtual do Colab** (staging a 73,6 MB/s). Cada token consulta a tabela; no NVMe do Bazzite a leitura é ~5.500 MB/s, ~75× mais rápida. Os relatos de 80 tok/s não carregam essa tabela.
2. **`--cpu-moe` em CPU virtualizada** (Xeon compartilhado) contra Ryzen 5 5600G com DDR4 real. Experts moram fora da GPU por desenho; quem paga é CPU/RAM.
3. **Contexto 64K com prompt de 12K**: o prefill sozinho estourou 300 s nas duas sessões. Relatos rodam contexto curto e prompt pequeno. TTFT de ~63 s já no 1K mostra prefill como custo dominante.
4. **Tetos artificiais** (VRAM 7.168 MiB via MPS, RAM via balão ~14,8 GiB úteis) que não existem assim no hardware real.
5. **T4 Turing** sem os kernels Ampere da 3060 Ti, e llama.cpp puro com offload ingênuo contra Strata/Basalt-Ampere/PolyStrata dos relatos bons.

## Achado principal

ngl 41/41 deu o mesmo número que ngl 0 (5,53 vs 5,65 tok/s). A GPU não era o gargalo em nenhum momento; o gargalo é tabela + experts fora da GPU e prefill gigante. Isso muda a pergunta para o Bazzite: não é qual modelo cabe, é quanto do prompt fica em cache, se a tabela N-gram vale o custo dela no NVMe, e qual engine trata MoE direito nesse hardware (PolyStrata atual, Strata, Basalt-Ampere, Tundra).

## Conclusão

A bancada Colab como simulador de velocidade do Bazzite encerrou: o gargalo simulado não é o gargalo real. Serve ainda para qualidade/comportamento (os cinco testes agênticos nunca rodaram) e para treino de modelos de RI. Medição de velocidade, só no Bazzite real. Correções feitas só em sessão e ainda não salvas no repo: smoke test sem modelo e ngl parcial forçado com `--fit off` (remover `--mmap`, inválido neste binário; mmap é o padrão).
