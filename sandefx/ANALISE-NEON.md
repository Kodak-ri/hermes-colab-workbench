# Análise Neon — SandeFX × `vise-skate-ps5`

Data: 01/01/2027  
Base analisada: [`sandefx/RELATORIO.md`](./RELATORIO.md) e [`sandefx/PROMPT-NEON.txt`](./PROMPT-NEON.txt) (commit `0831db9`).

## Nota sobre escopo e evidência disponível

- **Fato:** na pasta `sandefx/` foram publicados apenas [`PROMPT-NEON.txt`](./PROMPT-NEON.txt) e [`RELATORIO.md`](./RELATORIO.md); **nenhum trecho bruto de código-fonte** foi publicado junto.
- **Fato (`RELATORIO.md:4-9, 66-69`):** o pacote obtido via `gta6-mods.io` API (`mod.zip`, 19.297.685 bytes, `sha256 30ee1d29c4ee4a6b5758d7cb824284b97c843f5dcf32f063fe94d09fed3592f5`) é a versão antiga `2.8.3` (`sandevistan.luau:38`), **sem `SandeFX-source/` e sem `SandeFX.asi`**. Portanto, o **SandeFX (renderização/cor DX12/DLSS em GPL) NÃO foi auditado**; todas as referências de código abaixo vêm do núcleo Luau (`extraido/scripts/sandevistan.luau`, 6.423 linhas) conforme documentado em [`RELATORIO.md`](./RELATORIO.md).
- **Fato do ambiente:** o repositório `vise-skate-ps5` não estava montado durante esta análise; na seção **(e)**, os pontos de mudança são indicados por camada/módulo conceitual, sem inventar nomes de arquivo do `vise-skate-ps5`.

---

## a. Como o SandeFX (núcleo Luau auditado) captura a pose

### Fatos do código (via `RELATORIO.md:15-32`)
- **Mecanismo (sem hook na captura):** usa **leitura direta de memória somente leitura** (`vise.memory.read`, `RELATORIO.md:15, 60`), e não hook.
- **Descoberta da base da imagem:** varre a memória procurando cabeçalho `MZ`/`PE` + timestamp `BUILD` e cacheia o endereço base (`sandevistan.luau:1042-1110`; `RELATORIO.md:16`).
- **Resolução Handle → Entidade (`sandevistan.luau:1170-1202`; `RELATORIO.md:17-18`):**
  - Hash Murmur3 x64 sobre o handle de 16 bytes.
  - Offsets/constantes reportados: `RVA_MAP_COUNT = 0x7445E40`, grupos de 16 entradas de `0x190`; `RVA_COMPONENTS = 0xABBF3B0`; `IMAGE_SIZE = 0xB06D000`.
- **Resolução Entidade → Esqueleto (`sandevistan.luau:1205-1244`; `RELATORIO.md:19-20`):**
  - Segue o caminho interno do jogo (`0x4E258A0`): `frag + 0x170 -> +0x100 -> +0x1A0`.
  - Fallbacks: `+0x468`, `+0x4A0`, `ent + 0x38`, `ent + 0xF0 -> +0x10`.
- **Estrutura de partes do esqueleto (`sandevistan.luau:1246-1320`; `RELATORIO.md:21-23`):**
  - Esqueleto dividido por partes (corpo + acessórios como boné/óculos): nº de partes em `+0x14`, dados em `+0x18`, ossos/parte em `+0x6C`.
  - Índice global = soma cumulativa das partes anteriores; como a ordem das partes varia entre corpos/roupas, o mapeamento é feito **por tamanho de parte**, nunca confiando no índice global cru (origem do bug histórico de "roupa rasgada" até v2.8.2).
- **Layout dos transforms locais (`sandevistan.luau:1328-1363`; `RELATORIO.md:24-27`):**
  - Cabeçalho: nº de ossos em `+0x1D4`, capacidade em `+0x1D8`, ponteiro em `+0x0`.
  - Mapa `u16` em `at + cap * 0x60 + 0x30`; páginas de `85` ossos com stride `0x30`.
  - Contagem observada para Jason: **867–891 ossos**.
  - Por osso: quaternion `f32 (x, y, z, w)` em `+0..12` e posição `f32 (x, y, z)` em `+16..24`.
- **Custo / otimização de leitura (`sandevistan.luau:1374-1498`; `RELATORIO.md:28-29`):**
  - 1 read custa ~0,5 ms; caminho completo exigia 25 reads/afterimage (stutter de 14–25 ms).
  - Otimização: cacheia o caminho de ponteiros e lê apenas partes com ossos principais + partes que se moveram (5–7 reads; stutter reduzido para 3–4 ms).
- **Fallback por natives (`sandevistan.luau:229-231, 1505-1635`; `RELATORIO.md:30-32`):**
  - Natives: `bone_coords` (`0xBF1794B1E83F8039`), `bone_index` (`0x41A551CEC0BD72F7`), `bone_rot` (`0x8D09B8C0C54C5889`).
  - Cadeia de 23 ossos principais (nota: `RELATORIO.md:56` resume como "22 ossos por natives" — divergência de 1 osso no próprio relatório), conversão de rotações world→local com correção aprendida da primeira afterimage e validação cruzada memória vs. natives.

### Inferência
- **Frequência de captura:** `RELATORIO.md` **não informa a frequência exata** (em Hz ou ms) de captura das afterimages. Pelos números de custo (5–7 reads por afterimage gerando 3–4 ms de custo pontual e envio incremental com orçamento por tick), infere-se que a captura ocorre sob demanda a cada spawn/atualização de afterimage no loop de ticks do script, evitando varrer todas as partes a cada frame.

---

## b. Como reaplica/renderiza a pose e como valida limites/índices de ossos

### Fatos do código (via `RELATORIO.md:12-13, 21-27, 34-44`)
- **Renderização das afterimages:**
  - Peds reais clonados (mesmo modelo/roupas, sem colisão, IA ou sombra), em pool reutilizável e escondidos até uso (`sandevistan.luau:11-28`), criados via `VISE::_CREATE_PED` (`sandevistan.luau:356, 2770`).
  - Visual no núcleo Luau: highlight nativo (`0xD770CEF9B796C4AF`) + luzes (`RELATORIO.md:43`).
  - `SandeFX.asi` (cor por afterimage via DX12/DLSS, só NVIDIA testado) **não foi auditado** (`RELATORIO.md:8, 43-44`).
- **Reaplicação da pose:**
  - Via `vise.anim.pose.set_many(handle, {bone, rot, pos}..., {ttl=0, weight=1})` e `.clear` (`sandevistan.luau:1669, 1757, 1787`).
  - Por baixo, o VISE hooka `crSkeleton::PoseAndUpdateFused` (`RVA 0x4DA5740`), por onde passa toda avaliação de pose do jogo; o VISE assume o hook no primeiro uso (`sandevistan.luau:1670-1750`).
  - **Envio incremental e warm-up (`sandevistan.luau:1779-2010`; `RELATORIO.md:40-42`):** envia apenas ossos que mudaram (enviar centenas custa 20–35 ms), respeita orçamento por tick e faz warm-up do pool em idle aplicando uma pose inteira uma vez.
- **Validação de limites e índices de ossos:**
  1. **Validade geométrica por osso na leitura (`sandevistan.luau:1350-1363`):** checa `|q| ≈ 1` e `|p| < 6`; osso helper inválido é **pulado individualmente** sem rejeitar a pose inteira.
  2. **Correspondência entre partes (`sandevistan.luau:1246-1320`):** mapeia partes por tamanho (`ossos/parte` em `+0x6C`), evitando desalinhamento quando mudam roupas/acessórios.
  3. **Limite superior na escrita (`sandevistan.luau:1779-1795`):** `set_many` recusa o **batch inteiro** se qualquer índice ultrapassar o último osso válido; o script descobre o teto real via **busca binária do limite**.

### Inferência
- A rejeição atômica do batch no VISE + descoberta por busca binária mostra que a camada de escrita não faz clamp silencioso: o emissor precisa conhecer o `bone_count` exato do esqueleto ativo antes de enviar lotes grandes ou deltas.

---

## c. O que transfere conceitualmente para o PS5 vs. o que é específico de PC/DX12/VODKA

| Aspecto | Transfere para o `vise-skate-ps5`? | Base (`RELATORIO.md`) |
| :--- | :--- | :--- |
| **Ponto único de injeção** (`crSkeleton::PoseAndUpdateFused`) com `ttl` e `weight` | **Sim (conceito).** Ganhar da animação nativa todo frame exige interceptar o ponto único de avaliação/fusão do esqueleto, não escrever de forma assíncrona nos transforms. | Fato `L35-36, L47-49` |
| **Modelo conceitual do esqueleto RAGE** (partes, ~867–891 ossos, quat+pos, mapa `u16`) | **Sim (arquitetura/dimensionamento).** Alerta direto para dimensionar `kMaxFrameFloats` para ~890+ ossos (não 830) e não confiar em índice global fixo quando há troca de roupa/acessório. | Fato `L21-27, L50-53` |
| **Validação por osso + descarte seletivo** (`|q| ≈ 1`, `|p| < 6`, pular helper inválido) | **Sim (direto).** Protege o console contra poses corrompidas vindas do host sem derrubar o frame inteiro por 1 osso auxiliar inválido. | Fato `L26-27, L50-51` |
| **Delta incremental + orçamento por frame + warm-up** | **Sim (direto).** Reduz banda/latência na mailbox e evita picos de latência ao aplicar centenas de ossos. | Fato `L40-42, L54` |
| **Detecção de conflito de hook no prólogo + fallback degradado** | **Sim (conceito).** Falhar alto nomeando conflito evita corrupção silenciosa; fallback em cadeia reduzida evita falha total. | Fato `L37-39, L55-56` |
| **RVAs, offsets e hashes da build PC/Xbox `1.0.2.1`** (`0x7445E40`, `0xABBF3B0`, `0x4E258A0`, `0x4DA5740`, `+0x170/+0x100/+0x1A0`, etc.) | **Não transfere.** São da build PC/VODKA; no PS5 todos os endereços e layouts de struct precisam ser re-derivados/confirmados no binário do PS5. | Fato `L59` |
| **APIs VISE/Luau** (`vise.memory.read`, `VISE::_CREATE_PED`, `vise.anim.pose.*`) | **Não transfere.** No PS5 a execução é via payload próprio + mailbox. | Fato `L60-61` |
| **DX12 / DLSS (`SandeFX.asi`)** | **Não transfere** (e nem foi auditado). PS5 usa stack gráfico próprio, sem DX12/DLSS. | Fato `L8, L43-44, L61` |
| **Clonagem/pool de peds para afterimages** | **Não transfere para o fluxo principal.** O `vise-skate-ps5` injeta pose no personagem existente; pool de peds só interessaria para ghost/replay futuro. | Fato `L62-63` |
| **Câmera / streaming** | **Não transfere.** O auditado só usa natives básicos `cam_pos`/`cam_rot`; não ajuda no streaming nem em câmera do `vise-skate-ps5`. | Fato `L64` |

---

## d. Coexistência de hooks, sincronização e IPC aproveitáveis para o mailbox do `vise`

### Fatos do código (via `RELATORIO.md:35-42`)
- **Coexistência de hooks (`sandevistan.luau:1670-1750`, `fx.svc_fail`):** até o VISE `0.9.10`, se outro mod (`VISF`) hookasse `crSkeleton::PoseAndUpdateFused` antes, o VISE recusava poses com `"unavailable"` até reiniciar. O código inspeciona os bytes do prólogo da função-alvo em busca de trampolins x86-64 (`jmp` `E9`, `EB`, `FF 25`, ou `mov rax, ... ; jmp rax`) e nomeia o módulo culpado no log.
- **IPC:** **não existe IPC/mailbox no código auditado** (o script roda in-process no runtime Luau/VISE).
- **Sincronização de estado de pose:** usa `ttl` e `weight` em `set_many`, envio incremental apenas de ossos alterados, orçamento por tick e warm-up inicial completo (`sandevistan.luau:1669, 1779-2010`).

### Inferência (aproveitável para o mailbox do `vise-skate-ps5`)
1. **Preflight de prólogo no payload PS5 com reporte pelo canal de controle:** antes de patchear a função de pose no PS5 (também x86-64), checar se os bytes iniciais batem com o prólogo esperado ou já contêm desvio (`E9`/`EB`/`FF 25`/`mov rax + jmp`), devolvendo erro explícito pelo mailbox em vez de sobrescrever hook alheio.
2. **Expiração automática (`ttl` + `weight`):** embutir `ttl` (em frames/ms) em cada pacote de pose garante que, se o host travar ou a mailbox atrasar, o ped volta para a animação nativa em vez de congelar.
3. **Keyframe + delta com geração (`epoch`) e orçamento por frame:** reduz pressão sobre a fila da mailbox e impede que um lote completo trave o consumidor sob backpressure.
4. **Handshake de capacidade (`bone_count` real do ped):** em vez de busca binária por tentativa-e-erro, o payload PS5 pode publicar o `bone_count` efetivo no mailbox ao anexar o esqueleto.

---

## e. Propostas concretas para o `vise-skate-ps5`

> **Aviso de licença (GPL):** não copie código do `SandeFX` (GPL) nem do script auditado para o `vise-skate-ps5`, sob pena de impor copyleft GPL ao projeto derivado. Todas as propostas abaixo descrevem **técnicas em implementação limpa (clean-room)**, sem reutilização de código-fonte de terceiros.

### 1. Redimensionar `kMaxFrameFloats` para esqueletos de 890+ ossos e negociar `bone_count` real
- **O que mudar:** recalcular `kMaxFrameFloats` com margem acima dos **867–891 ossos** observados (`RELATORIO.md:25, 52`), adicionar guarda contra overflow em `bone_count * floats_per_bone` e publicar no mailbox o `bone_count` efetivo do esqueleto ativo (com rejeição explícita se o host exceder esse limite).
- **Onde:** cabeçalho compartilhado de protocolo da mailbox + ponte de pose (host e payload PS5; caminhos exatos a confirmar no repo `vise-skate-ps5`).
- **Risco:** alteração de tamanho de struct quebra compatibilidade ABI entre host e runtime PS5 se não houver versionamento/checagem de ABI na inicialização.
- **Como testar:**
  - *Host-only:* testes unitários/fuzz na ponte de pose com `bone_count` em `0`, `830`, `867`, `891`, `1024`, `bone_index == bone_count`, `parent < 0`, e overflow de multiplicação.
  - *Só no PS5:* logar o `bone_count` real do jogador com diferentes roupas/acessórios e confirmar zero descarte inesperado de frames e zero corrupção de memória.

### 2. Sanitizar cada osso individualmente (quaternion/posição) e evitar índice global fixo entre partes
- **O que mudar:** validar por osso `isfinite`, norma do quaternion próxima de `1` (`|q| ≈ 1`) e translação local limitada (ex.: `|p| < 6`, calibrável), **pulando apenas o osso inválido** sem derrubar a pose inteira. Em esqueletos com múltiplos segmentos/acessórios, mapear ossos por identificador/parte (ou tabela `u16`) em vez de índice global assumido.
- **Onde:** validador/aplicador de pose do payload PS5 (e pré-validação opcional no encoder do host).
- **Risco:** limiar `|p|` muito baixo pode filtrar ossos raiz ou de acoplamento com a prancha; requer telemetria de ossos pulados para calibrar.
- **Como testar:**
  - *Host-only:* suíte unitária injetando NaN/Inf, quaternions de norma 0 ou 5, posições extremas e tabelas de partes permutadas (simulando entrada/saída de acessório), garantindo descarte seletivo e contagem correta.
  - *Só no PS5:* trocar roupas/acessórios com pose ativa e confirmar ausência de malha rasgada/esticada e contagem de ossos rejeitados estável.

### 3. Aplicar pose no ponto único de avaliação do esqueleto com semântica `ttl` + `weight`
- **O que mudar:** aplicar a pose dentro do hook equivalente a `crSkeleton::PoseAndUpdateFused` no binário PS5 (a ser re-derivado no PS5; **não** usar `0x4DA5740`), mantendo buffer de pose alvo com `ttl` (expiração) e `weight` (`[0..1]`) para devolver controle suavemente à animação nativa quando `ttl` zera.
- **Onde:** hook de animação/esqueleto do payload PS5 + mensagem de pose no mailbox.
- **Risco:** alto — erro na assinatura/calling convention no binário PS5 ou acesso concorrente ao esqueleto causa `SIGSEGV`.
- **Como testar:**
  - *Host-only:* testar em C/C++ a máquina de estados (`ttl`, `weight`, decaimento por tick, starvation do host, reset limpo) sobre um buffer mock de transforms.
  - *Só no PS5:* instalar primeiro em modo **somente leitura/instrumentação** (confirmar chamadas por frame, ponteiro do jogador e validade do esqueleto) antes de habilitar escrita; validar recuperação limpa ao pausar o host.

### 4. Envio incremental de ossos (delta) com keyframe de warm-up e orçamento por tick na mailbox
- **O que mudar:** migrar de envio contínuo do esqueleto completo para **keyframe inicial (warm-up) + deltas de ossos alterados**, limitado por orçamento máximo de ossos por tick e protegido por `epoch`/`generation_id` (em caso de backpressure ou descarte na fila, o payload pede novo keyframe em vez de acumular drift).
- **Onde:** produtor de pose no host + consumidor/cache de última pose válida no payload PS5 (camada IPC/mailbox).
- **Risco:** complexidade extra de sincronismo; se o pedido de resync (`epoch`) não passar sob fila cheia, membros podem ficar presos na última pose até o `ttl` expirar.
- **Como testar:**
  - *Host-only:* teste determinístico de estresse da mailbox com consumidor lento e fila cheia, verificando ausência de deadlock/hang, respeito ao orçamento por tick e convergência após queda/resync.
  - *Só no PS5:* comparar frame time (ms) e taxa efetiva de entrega no console entre full-frame e envio incremental sob movimento intenso.

### 5. Verificação de prólogo antes do hook (coexistência) + caminho degradado com reporte explícito
- **O que mudar:** antes de instalar o hook de pose no PS5, inspecionar os bytes iniciais da função-alvo contra a assinatura esperada e detectar desvios já presentes (`E9`, `EB`, `FF 25`, `mov rax + jmp`), abortando com status/log explícito no mailbox (endereço + bytes lidos + região/módulo conflitante se mapeável). Em paralelo, prever modo degradado explícito (cadeia reduzida de ossos principais) caso o caminho completo do esqueleto falhe na validação.
- **Onde:** instalador de hooks do payload PS5 + canal de diagnóstico/status na mailbox.
- **Risco:** update do jogo pode alterar o prólogo esperado (recusa segura até atualizar assinatura); modo degradado só é aplicável se existir caminho alternativo estável de ossos no PS5.
- **Como testar:**
  - *Host-only:* testes unitários do inspetor de prólogo x86-64 sobre buffers sintéticos (prólogo limpo vs. cada padrão de trampolim) + verificação do payload de erro emitido na mailbox.
  - *Só no PS5:* confirmar leitura limpa do prólogo no binário-alvo e testar cenário de duplo carregamento/conflito com outro payload para validar falha limpa sem crash.
