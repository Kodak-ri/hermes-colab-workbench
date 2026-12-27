# hermes-colab-workbench

Bancada reproduzível no **Google Colab Pro (T4 High-RAM)** simulando o orçamento útil de um **Bazzite headless (RTX 3060 Ti 8 GB → ~7 GiB VRAM · 16 GB DDR4 → ~14 GiB RAM · NVMe 500 GB)** para avaliar candidatos locais ao papel de operário do agente **Hermes** (`64K` contexto, `llama.cpp b13732`).

## Arquivos

- [`bancada_hermes_colab.ipynb`](bancada_hermes_colab.ipynb) — Notebook Colab pronto para executar célula a célula (`T4` + `machine_shape: hm`, todos os comandos `hf download` comentados na Célula 1 e `runtime.unassign()` comentado na Célula 11).
- [`REVISAO_PLANO.md`](REVISAO_PLANO.md) — Revisão crítica do plano (limites do Colab, fidelidade ao hardware real, pontos de vazamento de cota e auditoria dos 5 testes agênticos).
- [`build_notebook.py`](build_notebook.py) — Gerador determinístico do notebook.
- [`test_workbench.py`](test_workbench.py) — Suíte de validação offline (`python3 -W error::SyntaxWarning -m unittest test_workbench.py -v`).

## Abrir no Google Colab

Como o repositório é **privado**, abra o Colab em `https://colab.research.google.com/github/Kodak-ri/hermes-colab-workbench/blob/main/bancada_hermes_colab.ipynb` (marque **"Incluir repositórios privados"** ao autenticar o GitHub no Colab) ou faça download do `.ipynb` direto daqui.

## Travas de Segurança e Economia de Cota

1. **Zero download automático de modelos:** todos os comandos `hf download` estão comentados na Célula 1 (recomendado rodar antes em sessão **CPU gratuita** salvando no Google Drive).
2. **Zero download automático de binário:** `APPROVE_ENGINE_DOWNLOAD = False` na Célula 2 (após a 1ª aprovação, o binário oficial `llama.cpp b13732` fica em cache permanente no Drive).
3. **Trava anti-A100:** aborta automaticamente se detectar A100.
4. **2ª leva desativada por padrão:** `RUN_SECOND_WAVE_GLIMMER_IQ3_S = False` e `RUN_OPTIONAL_STRATA_MISTRAL5_QUALITY = False`.
5. **Desligamento sob seu controle:** `runtime.unassign()` permanece comentado na Célula 11 até você conferir os resultados e o relatório de Compute Units.
