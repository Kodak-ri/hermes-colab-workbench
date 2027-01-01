# Auditoria Sandevistan GTA6 — técnica de afterimages/pose
Data: 01/01/2027. Somente leitura; nenhum binário executado.

## Proveniência / hash
- gtavimod.com v2.9.3: download caiu em interstitial de anúncio (dl.haustierhaltung.com), não obtido; hash esperado 07f30549... NÃO conferido.
- Obtido via gta6-mods.io API: mod.zip 19.297.685 bytes, sha256 30ee1d29c4ee4a6b5758d7cb824284b97c843f5dcf32f063fe94d09fed3592f5.
  É versão ANTIGA (scripts de 29/12, VERSION="2.8.3" em sandevistan.luau:38), SEM SandeFX-source/.asi.
  Logo: SandeFX (cor DX12) NÃO auditado; auditado o núcleo Luau, que é onde mora a pose.
- Estrutura: scripts/sandevistan.luau (6.423 linhas, 262KB), lib i18n, wavs, fontes, README.

## Como funciona (extraido/scripts/sandevistan.luau)
Afterimages são peds reais clonados (mesmo modelo/roupas, sem colisão/IA/sombra), pool reutilizado,
escondidos até usar (linhas 11-28). Criação via native VISE::_CREATE_PED (linha 356, uso 2770).

### Captura de pose — leitura direta de memória (somente leitura)
- Acha imagem do jogo varrendo memória (MZ/PE + timestamp BUILD), cacheia base (1042-1110).
- Handle->entidade: tabela hash murmur3 x64 do handle de 16 bytes, RVA_MAP_COUNT 0x7445E40,
  grupos de 16 entradas de 0x190 (1170-1202). RVA_COMPONENTS 0xABBF3B0, IMAGE_SIZE 0xB06D000.
- Entidade->esqueleto: caminho do próprio jogo (0x4E258A0): frag+0x170->+0x100->+0x1A0, fallbacks
  +0x468/+0x4A0, ent+0x38, ent+0xF0->+0x10 (1205-1244).
- Esqueleto por partes (corpo + boné/óculos/etc): nº partes +0x14, dados +0x18, ossos/parte +0x6C;
  índice global = soma das partes anteriores — ordem difere entre corpos, mapear por tamanho de
  parte, não confiar no índice (1246-1320). Bug histórico: roupa rasgada até 2.8.2.
- Transforms locais: cabeça +0x1D4 nº ossos, +0x1D8 capacidade, ptr+0; mapa u16 em
  at+cap*0x60+0x30; páginas de 85 ossos, stride 0x30 (1328-1348). Jason: 867-891 ossos.
- Bone: quat f32 x,y,z,w em +0..12, posição f32 em +16..24; validação |q|~1 e |p|<6, osso
  helper inválido é pulado individualmente, não rejeita pose (1350-1363).
- Otimização: 1 read ~0,5ms; caminho completo 25 reads/afterimage. Cacheia caminho, lê só partes
  com ossos principais + partes que mexeram (5-7 reads vs 25; stutter 14-25ms -> 3-4ms) (1374-1498).
- Fallback por natives: bone_coords 0xBF1794B1E83F8039, bone_index 0x41A551CEC0BD72F7,
  bone_rot 0x8D09B8C0C54C5889 (229-231); cadeia de 23 ossos principais, rotações world->local
  com correção aprendida da primeira afterimage (1505-1635). Validação cruzada memória vs natives.

### Reaplicação — hook na função de pose do jogo via VISE
- vise.anim.pose.set_many(handle, {bone,rot,pos}..., {ttl=0,weight=1}) e .clear (1669, 1757, 1787).
- Por baixo: VISE hooka crSkeleton::PoseAndUpdateFused, RVA 0x4DA5740 — TODA pose passa por ela;
  VISE assume no primeiro uso (1670-1750). Coexistência: até VISE 0.9.10, se outro mod (VISF)
  hookou antes, poses recusadas ("unavailable") até reiniciar; código detecta dono do hook lendo
  prólogo (jmp E9/EB/FF25/mov rax+jmp) e nomeia o módulo culpado no log (1670-1750, fx.svc_fail).
- Envio incremental: só ossos que mudaram (centenas = 20-35ms), orçamento por tick, warm-up do
  pool em idle vestindo pose inteira uma vez (1779-2010). Batch com osso além do último é
  recusado inteiro: busca binária do limite (1779-1795).
- Cor: highlight nativo do jogo (native 0xD770CEF9B796C4AF) + luzes; SandeFX.asi (não auditado)
  adiciona cor por afterimage via DX12/DLSS, só NVIDIA testado.

## Aproveitável para o vise-skate-ps5 (conceitual)
1. Ponto de injeção certo é a função única de pose do esqueleto (crSkeleton::PoseAndUpdateFused),
   não escrita solta nos transforms: quem hooka ali vence a animação todo frame. Equivalente PS5:
   achar essa função no binário e aplicar pose do mailbox dentro dela, com ttl/weight.
2. Formato/estrutura do esqueleto RAGE: partes, mapa u16, stride 0x30, quat+pos, 867+ ossos,
   validação |q|~1/|p|<6 e pular osso inválido — direto para validar pose vinda do host e para
   o kMaxFrameFloats (esqueleto ~890 ossos, não 830).
3. Mapeamento entre corpos por partes/tamanho, nunca por índice cru (roupa/acessório muda ordem).
4. Envio incremental + orçamento por frame + warm-up: mailbox só manda ossos que mudaram.
5. Detecção de dono de hook e falha alta nomeando culpado: modelo para conflito com outro payload.
6. Fallback degradado (22 ossos por natives) em vez de falhar tudo.

## Não transfere
- RVAs/offsets são da build PC/Xbox 1.0.2.1 no VODKA; PS5 exige re-derivar tudo no binário dele.
- vise.memory.read, natives VISE::_CREATE_PED e vise.anim.pose são API do VISE/PC; no PS5 é
  payload próprio + mailbox. DX12/DLSS do SandeFX idem.
- Clonar ped inteiro não é o caminho do vise (pose no personagem existente); pool de peds só
  interessa se um dia quiser ghost/replay.
- Câmera: nada aqui além de natives cam_pos/cam_rot; não ajuda no streaming.

## Lacunas
- SandeFX-source (GPL) não obtido: tentar libertycity/gtavimod com navegador logado ou esperar
  mirror; técnica de cor é secundária para o vise.
- v2.9.3 pode ter mudado offsets; auditar de novo se obtido.
