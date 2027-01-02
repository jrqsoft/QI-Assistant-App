<p align="center">
  <img src="assets/qi-mascot.jpg" alt="QI Assistant — Queiroz Intelligence" width="220" />
</p>

<h1 align="center">QI Assistant App (Android)</h1>

<p align="center">
  <strong>Assistente flutuante em tempo real rodando o motor C11 do <a href="https://github.com/jrqsoft/QI">QI (Queiroz Intelligence)</a> direto no Flash do seu Android.</strong><br/>
  <em>Sem Termux · Sem terminal · Sem nuvem · Resposta em microssegundos (O(1) Flash Vault)</em>
</p>

---

## Para Usuários Comuns — Como Instalar e Usar

1. Baixe o APK mais recente na aba **[Releases](../../releases/latest)** (`QI-Assistant-Android.apk`).
2. Instale no seu celular Android (Android 8.0+ / `arm64-v8a`).
3. Abra o **QI Assistant**, toque em **Liberar Sobreposição** e **Liberar Microfone**.
4. Toque em **Ativar Botão Flutuante do QI** — o robozinho do QI aparecerá flutuando sobre qualquer aplicativo!

### Como interagir em tempo real

- **Toque curto no robozinho flutuante**: abre o painel do assistente por cima de qualquer tela.
- **Toque longo no robozinho**: abre já ouvindo sua voz em português (pt-BR).
- **Arraste para os lados**: o botão gruda automaticamente na borda da tela.
- **Arraste para o ✕ embaixo**: fecha o botão flutuante.
- **HIT no Flash (`⚡`)**: quando o QI já conhece a resposta, responde em **microssegundos** e já fala em voz alta pelo hook zero-copy `QIAU` → TTS.
- **Quarentena + Ensinar (`🧪`)**: quando o QI ainda não sabe, você pode tocar em **Ensinar**, digitar a resposta e salvar direto no cofre Flash — na próxima pergunta ele já responde instantaneamente e a barra **Tamanho do QI** cresce na hora!

---

## Arquitetura Técnica

- **Núcleo C11 real do QI embutido (`libqi_jni.so`, `arm64-v8a` + `x86_64`)**:
  - `app/src/main/cpp/qi_core/qi_prompt.c` — Camada 0: `qi_prompt_opcode64` em tabela L1d de 2.75 KB (**0 `stp`/`ldp`/`bl`** auditado em ARM64).
  - `app/src/main/cpp/qi_core/qi_vault.c` — Camada 1: Cofre Transacional no Flash com quarentena (`staging.tdbl`), rollover `< 4 GiB` e índice hash $O(1)$ de 16 bytes (`qi_master.idx`).
  - `app/src/main/cpp/qi_core/qi_audio_hook.c` — Hook zero-copy `QIAU` disparando cada frase completa direto para `QiEngine.onNativeAudioChunk()` → Android `TextToSpeech` (pt-BR).
  - `app/src/main/cpp/qi_core/qi_tdb.c` — Métricas reais de `/proc/self/status` (`VmRSS`/`VmHWM`) e política adaptativa de `1/8 RAM` anti-LMK.
- **Camada 2 Opcional (Loyal 6GB local)**:
  - Se você também estiver rodando o `llama-server` local do QI (`http://127.0.0.1:8080`), o app consulta automaticamente em streaming SSE quando der MISS no Flash e coloca a resposta em quarentena para você decidir se grava (`Sim, gravar`) ou descarta (`Não`). Se não estiver rodando, o app funciona 100% standalone no Flash!

---

## Como Compilar Localmente

```bash
./gradlew assembleDebug
# APK gerado em: app/build/outputs/apk/debug/app-debug.apk
```

## Licença

**PolyForm Noncommercial License 1.0.0** (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`) — veja [LICENSE](LICENSE) e [NOTICE](NOTICE).

- **Uso não comercial gratuito:** você pode usar, testar, estudar, modificar e redistribuir para fins não comerciais (uso pessoal, estudo, pesquisa, hobby, instituições educacionais, governamentais ou sem fins lucrativos), preservando os avisos de [LICENSE](LICENSE) e [NOTICE](NOTICE).
- **Uso comercial:** qualquer uso comercial (incorporação em produtos/serviços pagos, SaaS, distribuição comercial ou dispositivos comerciais) requer uma **licença comercial separada da JRQ Soft** — contato: **jrqsoft@gmail.com** ([github.com/jrqsoft](https://github.com/jrqsoft)).
- **Modelos de terceiros:** pesos pré-treinados baixados separadamente pelo usuário (ex.: Qwen, FLUX.2-klein) permanecem sujeitos às suas respectivas licenças originais.
