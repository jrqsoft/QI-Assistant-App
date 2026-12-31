package com.jrqsoft.qi

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.annotation.Keep
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.UUID
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class QiStatus(
    val committedRecords: Long,
    val activeSegBytes: Long,
    val rolloverLimitBytes: Long,
    val segmentCount: Long,
    val stagingCursor: Long,
    val vmRssKb: Long,
    val vmHwmKb: Long,
    val budgetMb: Long,
    val lmkHalvings: Long
) {
    val fillPercent: Int
        get() = if (rolloverLimitBytes > 0L) {
            ((activeSegBytes * 100L) / rolloverLimitBytes).toInt().coerceIn(0, 100)
        } else 0
}

enum class QiAnswerSource {
    FLASH_HIT,
    FLASH_CONTEXT_HIT,
    MATH_ALU,
    BASE3_FLASH,
    LOYAL_STREAM,
    QUARANTINE_MISS
}

data class QiResponse(
    val prompt: String,
    val answer: String,
    val source: QiAnswerSource,
    val latencyUs: Long,
    val awaitingApproval: Boolean
)

/**
 * Bridge principal do QI (Queiroz Intelligence) no Android:
 *  - Carrega libqi_jni.so (Camada 0 opcode64 + Camada 1 Cofre Flash O(1) + Base-3 .tdb3p + Hook QIAU)
 *  - Recebe frases em tempo real via onNativeAudioChunk() -> Android TTS (pt-BR)
 *  - Suporta Camada 2 local opcional (Qwen 2.5 via llama-server SSE em 127.0.0.1:8080)
 */
class QiEngine private constructor(private val appContext: Context) {

    companion object {
        private const val TAG = "QiEngine"
        const val AUDIO_FLAG_SENTENCE = 1 shl 0
        const val AUDIO_FLAG_FINAL = 1 shl 1
        const val AUDIO_FLAG_CACHE_HIT = 1 shl 2

        @Volatile
        private var instance: QiEngine? = null

        init {
            System.loadLibrary("qi_jni")
        }

        fun getInstance(context: Context): QiEngine {
            return instance ?: synchronized(this) {
                instance ?: QiEngine(context.applicationContext).also { instance = it }
            }
        }
    }

    interface Listener {
        fun onSpeakingChanged(speaking: Boolean) {}
        fun onStatusChanged(status: QiStatus) {}
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "qi-engine-worker").apply { isDaemon = true }
    }
    private val listeners = CopyOnWriteArraySet<Listener>()
    private val initialized = AtomicBoolean(false)
    private val ttsReady = AtomicBoolean(false)
    private val flushNextAudio = AtomicBoolean(false)

    @Volatile
    private var tts: TextToSpeech? = null

    @Volatile
    private var activeSpeakCount = 0

    @Volatile
    private var activeConnection: HttpURLConnection? = null

    @Volatile
    private var activeBase3DeltaCallback: ((String) -> Unit)? = null

    private val cancelGenerationFlag = AtomicBoolean(false)

    private data class Turn(val prompt: String, val answer: String)
    private val recentTurns = ArrayDeque<Turn>()
    private val maxRecentTurns = 3

    // ---- Assinaturas nativas exatas do qi_jni.c ----
    external fun nativeInit(vaultDir: String): Boolean
    external fun nativeAsk(prompt: String): String
    external fun nativeLookupOnly(prompt: String): String
    external fun nativeResolveCalcTags(prompt: String, text: String): String
    external fun nativeConvertGgufToTdb3(ggufPath: String, tdb3Path: String): String
    external fun nativeLoadBase3Model(tdb3Path: String, maxSeq: Int, threads: Int): Boolean
    external fun nativeUnloadBase3Model()
    external fun nativeIsBase3Loaded(): Boolean
    external fun nativeCancelBase3Gen()
    external fun nativeGenerateBase3(systemPrompt: String, userPrompt: String, maxTokens: Int): String
    external fun nativeStage(prompt: String, answer: String): Boolean
    external fun nativeFindContextHints(prompt: String, maxResults: Int): String
    external fun nativeEmitAudioSentence(sentence: String, flags: Int)
    external fun nativeCommit(): Boolean
    external fun nativeDiscard(): Boolean
    external fun nativeTeachAndCommit(prompt: String, answer: String): Boolean
    external fun nativeGetStatus(): LongArray
    external fun nativeGetMemoryStats(): LongArray
    external fun nativeExportVaultJson(outPath: String, area: String, subarea: String, auditor: String): Int
    external fun nativeClose()

    @Keep
    fun onNativeBase3Delta(partialText: String) {
        val cb = activeBase3DeltaCallback ?: return
        mainHandler.post { cb(partialText) }
    }

    private fun recordTurn(prompt: String, answer: String) {
        val cleanA = QiSafety.stripCertStampForSpeech(answer).take(260)
        if (cleanA.isBlank()) return
        synchronized(recentTurns) {
            if (recentTurns.size >= maxRecentTurns) {
                recentTurns.removeFirst()
            }
            recentTurns.addLast(Turn(prompt.take(200), cleanA))
        }
    }

    private fun snapshotRecentTurns(): List<Turn> = synchronized(recentTurns) {
        recentTurns.toList()
    }

    fun clearConversationHistory() {
        synchronized(recentTurns) { recentTurns.clear() }
    }

    fun addListener(listener: Listener) {
        listeners.add(listener)
    }

    fun removeListener(listener: Listener) {
        listeners.remove(listener)
    }

    fun cancelActiveGeneration() {
        cancelGenerationFlag.set(true)
        try {
            nativeCancelBase3Gen()
        } catch (_: Exception) {
        }
        try {
            activeConnection?.disconnect()
        } catch (_: Exception) {
        }
        activeConnection = null
        stopSpeaking()
    }

    fun ensureInitialized(onReady: ((Boolean) -> Unit)? = null) {
        if (initialized.get()) {
            onReady?.let { cb -> mainHandler.post { cb(true) } }
            return
        }
        initTtsIfNeeded()
        worker.execute {
            val ok = if (initialized.get()) {
                true
            } else {
                val vaultDir = File(appContext.filesDir, "qi_vault").apply { mkdirs() }
                val rc = nativeInit(vaultDir.absolutePath)
                if (rc) {
                    initialized.set(true)
                    seedStarterKnowledgeIfFirstRun()
                }
                rc
            }
            val st = readStatusSync()
            mainHandler.post {
                notifyStatus(st)
                onReady?.invoke(ok)
            }
        }
    }

    @Volatile
    private var suppressTtsDuringSeed = false

    private fun seedStarterKnowledgeIfFirstRun() {
        if (QiPrefs.isStarterSeeded(appContext)) return
        suppressTtsDuringSeed = true
        try {
            val starters = listOf(
                "oi" to "Olá! Sou o QI, seu assistente local em tempo real. Tudo que você me ensinar fica gravado direto no Flash do seu celular.",
                "olá" to "Olá! Sou o QI, rodando 100% local no seu Android. Pode falar ou digitar que eu respondo na hora!",
                "bom dia" to "Bom dia! O QI está pronto no Flash. Como posso ajudar você hoje?",
                "boa tarde" to "Boa tarde! O QI está ligado e pronto no Flash. Em que posso ajudar?",
                "boa noite" to "Boa noite! O QI está pronto aqui no Flash do seu celular.",
                "quem é você" to "Eu sou o QI, Queiroz Intelligence. Rodo direto no Flash do celular, respondo em microssegundos e aprendo com você sem depender da nuvem.",
                "como você funciona" to "Eu transformo sua pergunta em um código de 64 bits, busco no meu cofre Flash em microssegundos e, se ainda não souber, você pode me ensinar na hora!"
            )
            for ((q, a) in starters) {
                if (!nativeLookupOnly(q).startsWith("1|")) {
                    nativeTeachAndCommit(q, a)
                }
            }
            QiPrefs.markStarterSeeded(appContext)
        } finally {
            suppressTtsDuringSeed = false
        }
    }

    private fun initTtsIfNeeded() {
        if (tts != null) return
        mainHandler.post {
            if (tts != null) return@post
            tts = TextToSpeech(appContext) { status ->
                if (status == TextToSpeech.SUCCESS) {
                    val engine = tts ?: return@TextToSpeech
                    val br = Locale("pt", "BR")
                    val res = engine.setLanguage(br)
                    if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                        engine.setLanguage(Locale.getDefault())
                    }
                    engine.setSpeechRate(1.06f)
                    engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {
                            activeSpeakCount++
                            mainHandler.post { notifySpeaking(true) }
                        }

                        override fun onDone(utteranceId: String?) {
                            activeSpeakCount = (activeSpeakCount - 1).coerceAtLeast(0)
                            if (activeSpeakCount == 0) {
                                mainHandler.post { notifySpeaking(false) }
                            }
                        }

                        @Deprecated("Deprecated in Android API")
                        override fun onError(utteranceId: String?) {
                            activeSpeakCount = (activeSpeakCount - 1).coerceAtLeast(0)
                            if (activeSpeakCount == 0) {
                                mainHandler.post { notifySpeaking(false) }
                            }
                        }
                    })
                    ttsReady.set(true)
                } else {
                    Log.w(TAG, "Android TTS init failed with code $status")
                }
            }
        }
    }

    /**
     * Callback zero-copy invocado diretamente pelo C11 (qi_audio_hook.c -> qi_jni.c)
     * a cada frase completa (. ! ? \n) para saída de voz imediata em tempo real.
     */
    @Keep
    fun onNativeAudioChunk(text: String, flags: Int) {
        if (suppressTtsDuringSeed) return
        val clean = QiSafety.stripCertStampForSpeech(text)
        if (clean.isEmpty()) return
        if (QiPrefs.isKidsModeEnabled(appContext) && !QiSafety.isSafeForFamily(clean)) return
        if (!QiPrefs.isTtsEnabled(appContext)) return
        if (!ttsReady.get()) return

        val shouldFlush = flushNextAudio.getAndSet(false)
        val queueMode = if (shouldFlush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val utteranceId = "qiau-${flags}-${UUID.randomUUID()}"
        mainHandler.post {
            tts?.speak(clean, queueMode, null, utteranceId)
        }
    }

    fun stopSpeaking() {
        activeSpeakCount = 0
        mainHandler.post {
            tts?.stop()
            notifySpeaking(false)
        }
    }

    /**
     * Consulta em tempo real:
     *  0. Se Modo Infantil estiver ATIVO: bloqueia conteúdo impróprio e NUNCA acorda a Camada 2!
     *  1. Camada 0 + Camada 1: busca O(1) exata (canônica) ou por contexto no Cofre Flash (+ QIAU imediato).
     *  2. Se MISS e modelo neural estiver carregado (ou endpoint externo ativo): faz streaming SSE,
     *     dispara frase a frase via QIAU, e coloca na Quarentena (`staging.tdbl`) aguardando aprovação.
     *  3. Se modelo estiver descarregado: chama `nativeAsk()` para acionar o modo Ensinar.
     */
    fun askRealtime(
        rawPrompt: String,
        onStreamDelta: (String) -> Unit,
        onComplete: (QiResponse) -> Unit
    ) {
        val prompt = rawPrompt.trim()
        if (prompt.isEmpty()) return

        ensureInitialized {
            worker.execute {
                flushNextAudio.set(true)
                val kidsMode = QiPrefs.isKidsModeEnabled(appContext)

                if (kidsMode && !QiSafety.isSafeForFamily(prompt)) {
                    val safeMsg = "O Modo Infantil está ativo! Vamos conversar sobre histórias, escola ou curiosidades legais?"
                    nativeEmitAudioSentence(safeMsg, AUDIO_FLAG_FINAL)
                    mainHandler.post {
                        onComplete(
                            QiResponse(
                                prompt = prompt,
                                answer = safeMsg,
                                source = QiAnswerSource.QUARANTINE_MISS,
                                latencyUs = 1L,
                                awaitingApproval = false
                            )
                        )
                    }
                    return@execute
                }

                // 1. Tentativa no Cofre Flash (1 = O(1) exato canônico, 2 = contexto/palavras-chave)
                val lookup = nativeLookupOnly(prompt)
                val firstBar = lookup.indexOf('|')
                val secondBar = if (firstBar >= 0) lookup.indexOf('|', firstBar + 1) else -1
                if (firstBar > 0 && secondBar > firstBar) {
                    val code = lookup.substring(0, firstBar)
                    val latencyUs = lookup.substring(firstBar + 1, secondBar).toLongOrNull() ?: 0L
                    val body = lookup.substring(secondBar + 1)
                    if ((code == "1" || code == "2" || code == "4" || code == "5") && body.isNotEmpty()) {
                        if (code != "4" && kidsMode && !QiSafety.isSafeForFamily(body)) {
                            val blockedMsg = "🛡️ Conteúdo bloqueado pelo Modo Infantil."
                            mainHandler.post {
                                onComplete(
                                    QiResponse(prompt, blockedMsg, QiAnswerSource.QUARANTINE_MISS, latencyUs, false)
                                )
                            }
                            return@execute
                        }
                        val src = when (code) {
                            "1" -> QiAnswerSource.FLASH_HIT
                            "4" -> QiAnswerSource.MATH_ALU
                            "5" -> QiAnswerSource.BASE3_FLASH
                            else -> QiAnswerSource.FLASH_CONTEXT_HIT
                        }
                        recordTurn(prompt, body)
                        val st = readStatusSync()
                        mainHandler.post {
                            notifyStatus(st)
                            onComplete(
                                QiResponse(
                                    prompt = prompt,
                                    answer = body,
                                    source = src,
                                    latencyUs = latencyUs,
                                    awaitingApproval = false
                                )
                            )
                        }
                        return@execute
                    }
                }

                // Em Modo Infantil: NUNCA acorda a Camada 2 (100% determinístico no Flash Certificado!)
                if (kidsMode) {
                    val kidsMiss = "🛡️ Modo Infantil: ainda não tenho essa resposta certificada no Flash. Peça para um adulto baixar um pacote certificado ou me ensinar!"
                    nativeEmitAudioSentence(kidsMiss, AUDIO_FLAG_FINAL)
                    val st = readStatusSync()
                    mainHandler.post {
                        notifyStatus(st)
                        onComplete(
                            QiResponse(
                                prompt = prompt,
                                answer = kidsMiss,
                                source = QiAnswerSource.QUARANTINE_MISS,
                                latencyUs = 10L,
                                awaitingApproval = false
                            )
                        )
                    }
                    return@execute
                }

                // 2. Se MISS e modelo neural estiver CARREGADO (Base-3 C11 Nativo ou GGUF local), consulta Camada 2
                val modelMgr = QiModelManager.getInstance(appContext)
                if (nativeIsBase3Loaded()) {
                    cancelGenerationFlag.set(false)
                    val useBridge = QiPrefs.isFlashBridgeEnabled(appContext)
                    val flashHints = if (useBridge) {
                        sanitizeFlashHints(nativeFindContextHints(prompt, 2))
                    } else ""

                    val sysPrompt = buildString {
                        append(
                            "Você é o QI, assistente local em português rodando no motor Base-3 C11. " +
                                "Responda em português de forma clara e bem curta (no máximo 2 frases), sem Markdown. " +
                                "Para cálculos use [[CALC: expressao]]."
                        )
                        if (flashHints.isNotEmpty()) {
                            append("\nMemória Flash confirmada:\n")
                            append(flashHints.take(500))
                        }
                    }

                    mainHandler.post { onStreamDelta("🧬 QI-Base3-LLM C11 (0 MUL) pensando...") }
                    val t0 = System.nanoTime()
                    activeBase3DeltaCallback = onStreamDelta
                    val rawGen = try {
                        nativeGenerateBase3(sysPrompt, prompt, 96)
                    } finally {
                        activeBase3DeltaCallback = null
                    }
                    val elapsedUs = (System.nanoTime() - t0) / 1000L
                    val trimmed = rawGen.trim()
                    if (cancelGenerationFlag.get()) {
                        val msg = if (trimmed.isNotEmpty()) "$trimmed\n\n(Geração interrompida)" else "(Geração interrompida pelo usuário)"
                        val st = readStatusSync()
                        mainHandler.post {
                            notifyStatus(st)
                            onComplete(
                                QiResponse(prompt, msg, QiAnswerSource.LOYAL_STREAM, elapsedUs, trimmed.isNotEmpty())
                            )
                        }
                        if (trimmed.isNotEmpty()) nativeStage(prompt, trimmed)
                        return@execute
                    }
                    if (trimmed.isNotEmpty()) {
                        val resolved = if (trimmed.contains("[[CALC:")) {
                            nativeResolveCalcTags(prompt, trimmed)
                        } else {
                            trimmed
                        }
                        val safeAnswer = if (QiSafety.isSafeForFamily(resolved)) {
                            resolved
                        } else {
                            "🛡️ Resposta bloqueada pelo filtro de segurança familiar do QI."
                        }
                        if (safeAnswer == resolved) {
                            nativeStage(prompt, safeAnswer)
                            recordTurn(prompt, safeAnswer)
                        }
                        val st = readStatusSync()
                        mainHandler.post {
                            notifyStatus(st)
                            onComplete(
                                QiResponse(
                                    prompt = prompt,
                                    answer = safeAnswer,
                                    source = QiAnswerSource.LOYAL_STREAM,
                                    latencyUs = elapsedUs,
                                    awaitingApproval = (safeAnswer == resolved)
                                )
                            )
                        }
                        return@execute
                    }
                } else if (modelMgr.isModelLoaded() || QiPrefs.isLoyalEnabled(appContext)) {
                    val loyalUrl = if (modelMgr.isModelLoaded()) {
                        QiModelManager.LOCAL_SERVER_URL
                    } else {
                        QiPrefs.getLoyalUrl(appContext)
                    }
                    cancelGenerationFlag.set(false)

                    val useBridge = QiPrefs.isFlashBridgeEnabled(appContext)
                    val flashHints = if (useBridge) {
                        sanitizeFlashHints(nativeFindContextHints(prompt, 3))
                    } else ""
                    val history = if (useBridge) snapshotRecentTurns() else emptyList()

                    val thinkingLabel = if (flashHints.isNotEmpty()) {
                        "🧠 + ⚡ Consultando modelo com memória do Flash..."
                    } else {
                        "🧠 Gerando no modelo local..."
                    }
                    mainHandler.post { onStreamDelta(thinkingLabel) }
                    val t0 = System.nanoTime()
                    val streamed = tryStreamLoyal6Gb(loyalUrl, prompt, flashHints, history, onStreamDelta)
                    if (cancelGenerationFlag.get()) {
                        val partial = streamed?.trim().orEmpty()
                        val msg = if (partial.isNotEmpty()) "$partial\n\n(Geração interrompida)" else "(Geração interrompida pelo usuário)"
                        val st = readStatusSync()
                        mainHandler.post {
                            notifyStatus(st)
                            onComplete(
                                QiResponse(
                                    prompt = prompt,
                                    answer = msg,
                                    source = QiAnswerSource.LOYAL_STREAM,
                                    latencyUs = (System.nanoTime() - t0) / 1000L,
                                    awaitingApproval = partial.isNotEmpty()
                                )
                            )
                        }
                        if (partial.isNotEmpty()) nativeStage(prompt, partial)
                        return@execute
                    }
                    if (streamed != null && streamed.isNotBlank()) {
                        val elapsedUs = (System.nanoTime() - t0) / 1000L
                        val resolved = if (streamed.contains("[[CALC:")) {
                            nativeResolveCalcTags(prompt, streamed)
                        } else {
                            streamed
                        }
                        val safeAnswer = if (QiSafety.isSafeForFamily(resolved)) {
                            resolved
                        } else {
                            "🛡️ Resposta bloqueada pelo filtro de segurança familiar do QI."
                        }
                        if (safeAnswer == resolved) {
                            nativeStage(prompt, safeAnswer)
                            recordTurn(prompt, safeAnswer)
                        }
                        val st = readStatusSync()
                        mainHandler.post {
                            notifyStatus(st)
                            onComplete(
                                QiResponse(
                                    prompt = prompt,
                                    answer = safeAnswer,
                                    source = QiAnswerSource.LOYAL_STREAM,
                                    latencyUs = elapsedUs,
                                    awaitingApproval = (safeAnswer == resolved)
                                )
                            )
                        }
                        return@execute
                    }
                }

                // 3. Fallback 100% Flash standalone -> nativeAsk (Quarentena + Ensinar)
                val t0 = System.nanoTime()
                val raw = nativeAsk(prompt)
                val elapsedUs = (System.nanoTime() - t0) / 1000L
                val sep = raw.indexOf('|')
                val state = if (sep > 0) raw.substring(0, sep) else "3"
                val answer = if (sep >= 0) raw.substring(sep + 1) else raw
                if (state == "1") recordTurn(prompt, answer)
                val st = readStatusSync()
                mainHandler.post {
                    notifyStatus(st)
                    onComplete(
                        QiResponse(
                            prompt = prompt,
                            answer = answer,
                            source = if (state == "1") QiAnswerSource.FLASH_HIT else QiAnswerSource.QUARANTINE_MISS,
                            latencyUs = elapsedUs,
                            awaitingApproval = (state != "1")
                        )
                    )
                }
            }
        }
    }

    private fun sanitizeFlashHints(rawHints: String): String {
        if (rawHints.isBlank()) return ""
        return rawHints
            .split("\n---\n")
            .mapNotNull { entry ->
                val cleaned = entry.lines()
                    .filterNot { it.trim().startsWith("🏅") }
                    .joinToString("\n")
                    .trim()
                cleaned.takeIf { it.isNotEmpty() }
            }
            .joinToString("\n---\n")
            .take(1000)
    }

    private fun tryStreamLoyal6Gb(
        baseUrl: String,
        prompt: String,
        flashHints: String,
        history: List<Turn>,
        onStreamDelta: (String) -> Unit
    ): String? {
        var conn: HttpURLConnection? = null
        val full = StringBuilder()
        return try {
            val endpoint = URL(baseUrl.trimEnd('/') + "/v1/chat/completions")
            conn = (endpoint.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 500
                readTimeout = 90000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            activeConnection = conn

            val systemText = buildString {
                append(
                    "Você é o QI (Queiroz Intelligence), assistente de voz local no Android. " +
                        "Responda em português de forma clara e bem curta (no máximo 3 frases diretas), " +
                        "em texto simples sem tabelas, sem Markdown e sem símbolos como #, *, | ou `. " +
                        "Se precisar fazer qualquer cálculo numérico, não calcule de cabeça: escreva [[CALC: expressao]] (ex.: [[CALC: sqrt(3^2 + 4^2)]]) para a ALU C11 calcular exatamente. " +
                        "Seja sempre educado e seguro para toda a família."
                )
                if (flashHints.isNotEmpty()) {
                    append("\n\nMemória permanente confirmada do usuário (use estes fatos se forem relevantes para a pergunta):\n")
                    append(flashHints)
                }
            }

            val payload = JSONObject().apply {
                put("model", "loyal")
                put("stream", true)
                put("cache_prompt", true)
                put("max_tokens", 180)
                put("temperature", 0.25)
                put("top_p", 0.9)
                put("repeat_penalty", 1.15)
                put("chat_template_kwargs", JSONObject().apply {
                    put("enable_thinking", false)
                })
                put("messages", JSONArray().apply {
                    put(JSONObject().apply {
                        put("role", "system")
                        put("content", systemText)
                    })
                    for (turn in history) {
                        put(JSONObject().apply {
                            put("role", "user")
                            put("content", turn.prompt)
                        })
                        put(JSONObject().apply {
                            put("role", "assistant")
                            put("content", turn.answer)
                        })
                    }
                    put(JSONObject().apply {
                        put("role", "user")
                        put("content", prompt)
                    })
                })
            }

            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                writer.write(payload.toString())
                writer.flush()
            }

            if (conn.responseCode !in 200..299) return null

            val sentenceBuf = StringBuilder()
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (!cancelGenerationFlag.get()) {
                    val line = reader.readLine() ?: break
                    val trimmed = line.trim()
                    if (!trimmed.startsWith("data:")) continue
                    val data = trimmed.removePrefix("data:").trim()
                    if (data == "[DONE]") break
                    val token = parseDeltaToken(data) ?: continue
                    full.append(token)
                    sentenceBuf.append(token)
                    val snapshot = full.toString()
                    mainHandler.post { onStreamDelta(snapshot) }

                    if (!cancelGenerationFlag.get()) {
                        flushCompletedSentences(sentenceBuf)
                    }
                }
            }
            val tail = sentenceBuf.toString().trim()
            if (tail.isNotEmpty() && !cancelGenerationFlag.get()) {
                nativeEmitAudioSentence(tail, AUDIO_FLAG_FINAL)
            }
            full.toString().trim()
        } catch (e: Exception) {
            if (cancelGenerationFlag.get()) {
                full.toString().trim()
            } else {
                Log.d(TAG, "Local model unavailable (${e.message}); using Flash standalone")
                null
            }
        } finally {
            activeConnection = null
            conn?.disconnect()
        }
    }

    private fun parseDeltaToken(jsonLine: String): String? {
        return try {
            val obj = JSONObject(jsonLine)
            val choices = obj.optJSONArray("choices") ?: return null
            if (choices.length() == 0) return null
            val delta = choices.getJSONObject(0).optJSONObject("delta") ?: return null
            if (delta.isNull("content")) null else delta.optString("content", "").takeIf { it.isNotEmpty() }
        } catch (_: Exception) {
            null
        }
    }

    private fun flushCompletedSentences(buf: StringBuilder) {
        val seps = charArrayOf('.', '!', '?', '\n')
        while (true) {
            var idx = -1
            for (i in 0 until buf.length) {
                if (buf[i] in seps) {
                    idx = i
                    break
                }
            }
            if (idx < 0) break
            val sentence = buf.substring(0, idx + 1).trim()
            buf.delete(0, idx + 1)
            if (sentence.isNotEmpty()) {
                nativeEmitAudioSentence(sentence, 0)
            }
        }
    }

    fun commitStaging(onDone: (Boolean) -> Unit) {
        worker.execute {
            val ok = nativeCommit()
            val st = readStatusSync()
            mainHandler.post {
                notifyStatus(st)
                onDone(ok)
            }
        }
    }

    fun discardStaging(onDone: (Boolean) -> Unit) {
        worker.execute {
            val ok = nativeDiscard()
            val st = readStatusSync()
            mainHandler.post {
                notifyStatus(st)
                onDone(ok)
            }
        }
    }

    fun teachAndCommit(prompt: String, answer: String, onDone: (Boolean) -> Unit) {
        val q = prompt.trim()
        val a = answer.trim()
        if (q.isEmpty() || a.isEmpty()) {
            mainHandler.post { onDone(false) }
            return
        }
        worker.execute {
            val ok = nativeTeachAndCommit(q, a)
            val st = readStatusSync()
            mainHandler.post {
                notifyStatus(st)
                onDone(ok)
            }
        }
    }

    fun refreshStatus(onResult: ((QiStatus) -> Unit)? = null) {
        ensureInitialized {
            worker.execute {
                val st = readStatusSync()
                mainHandler.post {
                    notifyStatus(st)
                    onResult?.invoke(st)
                }
            }
        }
    }

    private fun readStatusSync(): QiStatus {
        val v = nativeGetStatus()
        val m = nativeGetMemoryStats()
        return QiStatus(
            committedRecords = v.getOrElse(0) { 0L },
            activeSegBytes = v.getOrElse(1) { 0L },
            rolloverLimitBytes = v.getOrElse(2) { 0xFC000000L },
            segmentCount = v.getOrElse(3) { 0L },
            stagingCursor = v.getOrElse(4) { 0L },
            vmRssKb = m.getOrElse(0) { 0L },
            vmHwmKb = m.getOrElse(1) { 0L },
            budgetMb = m.getOrElse(2) { 0L },
            lmkHalvings = m.getOrElse(3) { 0L }
        )
    }

    private fun notifySpeaking(speaking: Boolean) {
        for (l in listeners) l.onSpeakingChanged(speaking)
    }

    private fun notifyStatus(status: QiStatus) {
        for (l in listeners) l.onStatusChanged(status)
    }

    fun shutdown() {
        stopSpeaking()
        worker.execute {
            if (initialized.getAndSet(false)) {
                nativeClose()
            }
        }
        mainHandler.post {
            tts?.shutdown()
            tts = null
            ttsReady.set(false)
        }
    }
}
