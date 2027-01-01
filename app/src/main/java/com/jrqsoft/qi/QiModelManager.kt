package com.jrqsoft.qi

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class QiModelSpec(
    val id: String,
    val name: String,
    val description: String,
    val filename: String,
    val url: String,
    val sizeBytes: Long,
    val minRamGb: Int,
    val ctxSize: Int,
    val isLoyal: Boolean,
    val recommended: Boolean,
    val useBase3: Boolean = false
)

enum class ModelRuntimeState {
    UNLOADED,
    LOADING,
    LOADED,
    ERROR
}

data class ModelDownloadProgress(
    val modelId: String,
    val downloadedBytes: Long,
    val totalBytes: Long,
    val percent: Int,
    val active: Boolean,
    val error: String? = null
)

/**
 * Gerenciador do Motor Neural Local (Camada 2):
 *  - Busca catálogo de modelos direto do repositório GitHub (`models/manifest.json`)
 *  - Faz download resumível com barra de progresso (`Range: bytes=...`)
 *  - Suporta tanto o Motor Nativo QI-Base3-LLM (.tdb3, 0 MUL, Flash-as-RAM) quanto GGUF via llama-server.
 */
class QiModelManager private constructor(private val appContext: Context) {

    companion object {
        private const val TAG = "QiModelManager"
        private const val MANIFEST_URL =
            "https://raw.githubusercontent.com/jrqsoft/QI-Assistant-App/main/models/manifest.json"
        const val LOCAL_SERVER_URL = "http://127.0.0.1:8080"

        @Volatile
        private var instance: QiModelManager? = null

        fun getInstance(context: Context): QiModelManager {
            return instance ?: synchronized(this) {
                instance ?: QiModelManager(context.applicationContext).also { instance = it }
            }
        }
    }

    interface Listener {
        fun onRuntimeStateChanged(state: ModelRuntimeState, loadedModel: QiModelSpec?, detail: String) {}
        fun onDownloadProgress(progress: ModelDownloadProgress) {}
        fun onCatalogUpdated(models: List<QiModelSpec>, fromNetwork: Boolean) {}
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val ioExecutor = Executors.newCachedThreadPool()
    private val listeners = CopyOnWriteArraySet<Listener>()
    private val cancelDownloadFlag = AtomicBoolean(false)
    private val downloading = AtomicBoolean(false)

    @Volatile
    private var serverProcess: Process? = null

    @Volatile
    var runtimeState: ModelRuntimeState = ModelRuntimeState.UNLOADED
        private set

    @Volatile
    var activeModel: QiModelSpec? = null
        private set

    @Volatile
    var activeRamCeilingMb: Int? = null
        private set

    @Volatile
    var statusDetail: String = "Somente Flash O(1) QI (0 MB neural)"
        private set

    @Volatile
    var catalog: List<QiModelSpec> = defaultFallbackCatalog()
        private set

    fun addListener(listener: Listener) {
        listeners.add(listener)
    }

    fun removeListener(listener: Listener) {
        listeners.remove(listener)
    }

    fun modelsDir(): File {
        val base = appContext.getExternalFilesDir("models") ?: File(appContext.filesDir, "models")
        if (!base.exists()) base.mkdirs()
        return base
    }

    fun modelFile(spec: QiModelSpec): File = File(modelsDir(), spec.filename)

    fun tdb3File(spec: QiModelSpec): File =
        File(modelsDir(), spec.filename.removeSuffix(".gguf") + ".tdb3")

    fun partialFile(spec: QiModelSpec): File = File(modelsDir(), "${spec.filename}.part")

    fun isDownloaded(spec: QiModelSpec): Boolean {
        val f = modelFile(spec)
        if (f.exists() && f.length() > 1_000_000L) return true
        if (spec.useBase3) {
            val t = tdb3File(spec)
            if (t.exists() && t.length() > 1_000_000L) return true
        }
        return false
    }

    fun isServerBinaryBundled(): Boolean {
        val bin = serverBinaryFile()
        return bin.exists() && bin.canExecute()
    }

    fun serverBinaryFile(): File =
        File(appContext.applicationInfo.nativeLibraryDir, "libqi_llama_server.so")

    fun isModelLoaded(): Boolean {
        if (runtimeState != ModelRuntimeState.LOADED) return false
        if (serverProcess?.isAlive == true) return true
        return try {
            QiEngine.getInstance(appContext).nativeIsBase3Loaded()
        } catch (_: Exception) {
            false
        }
    }

    fun fetchCatalogFromRepo(onDone: ((List<QiModelSpec>, Boolean) -> Unit)? = null) {
        ioExecutor.execute {
            var fromNetwork = false
            val parsed = try {
                val conn = (URL(MANIFEST_URL).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 6000
                    readTimeout = 8000
                    requestMethod = "GET"
                }
                if (conn.responseCode in 200..299) {
                    val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
                    conn.disconnect()
                    val list = parseManifest(body)
                    if (list.isNotEmpty()) {
                        fromNetwork = true
                        list
                    } else defaultFallbackCatalog()
                } else {
                    conn.disconnect()
                    defaultFallbackCatalog()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Using offline fallback model catalog: ${e.message}")
                defaultFallbackCatalog()
            }
            catalog = parsed
            mainHandler.post {
                for (l in listeners) l.onCatalogUpdated(parsed, fromNetwork)
                onDone?.invoke(parsed, fromNetwork)
            }
        }
    }

    private fun parseManifest(jsonStr: String): List<QiModelSpec> {
        val root = JSONObject(jsonStr)
        val arr = root.optJSONArray("models") ?: return emptyList()
        val out = mutableListOf<QiModelSpec>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                QiModelSpec(
                    id = o.getString("id"),
                    name = o.getString("name"),
                    description = o.optString("description", ""),
                    filename = o.getString("filename"),
                    url = o.getString("url"),
                    sizeBytes = o.optLong("size_bytes", 0L),
                    minRamGb = o.optInt("min_ram_gb", 4),
                    ctxSize = o.optInt("ctx_size", 2048),
                    isLoyal = o.optBoolean("is_loyal", false),
                    recommended = o.optBoolean("recommended", false),
                    useBase3 = o.optBoolean("use_base3", false)
                )
            )
        }
        return out
    }

    fun startDownload(spec: QiModelSpec) {
        if (!downloading.compareAndSet(false, true)) return
        cancelDownloadFlag.set(false)

        ioExecutor.execute {
            val part = partialFile(spec)
            val dest = modelFile(spec)
            var conn: HttpURLConnection? = null
            try {
                var existing = if (part.exists()) part.length() else 0L
                val url = URL(spec.url)
                conn = (url.openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 15000
                    readTimeout = 30000
                    if (existing > 0L) {
                        setRequestProperty("Range", "bytes=$existing-")
                    }
                }
                val code = conn.responseCode
                val append = (code == HttpURLConnection.HTTP_PARTIAL)
                if (!append) existing = 0L
                if (code !in 200..299) {
                    throw IllegalStateException("HTTP $code ao baixar ${spec.filename}")
                }

                val contentLen = conn.contentLengthLong
                val total = when {
                    append && contentLen > 0L -> existing + contentLen
                    contentLen > 0L -> contentLen
                    else -> spec.sizeBytes
                }

                var downloaded = existing
                var lastNotifyMs = 0L
                conn.inputStream.use { input ->
                    FileOutputStream(part, append).use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            if (cancelDownloadFlag.get()) {
                                throw InterruptedException("Download cancelado pelo usuário")
                            }
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            downloaded += n
                            val now = System.currentTimeMillis()
                            if (now - lastNotifyMs >= 250L) {
                                lastNotifyMs = now
                                val pct = if (total > 0L) ((downloaded * 100L) / total).toInt().coerceIn(0, 100) else 0
                                emitDownloadProgress(
                                    ModelDownloadProgress(spec.id, downloaded, total, pct, active = true)
                                )
                            }
                        }
                        output.flush()
                    }
                }

                if (dest.exists()) dest.delete()
                if (!part.renameTo(dest)) {
                    throw IllegalStateException("Falha ao finalizar arquivo ${spec.filename}")
                }
                QiPrefs.setSelectedModelId(appContext, spec.id)
                emitDownloadProgress(ModelDownloadProgress(spec.id, downloaded, total, 100, active = false))
            } catch (e: Exception) {
                emitDownloadProgress(
                    ModelDownloadProgress(
                        modelId = spec.id,
                        downloadedBytes = if (part.exists()) part.length() else 0L,
                        totalBytes = spec.sizeBytes,
                        percent = 0,
                        active = false,
                        error = e.message ?: "Erro no download"
                    )
                )
            } finally {
                conn?.disconnect()
                downloading.set(false)
            }
        }
    }

    fun cancelDownload() {
        cancelDownloadFlag.set(true)
    }

    fun deleteModelFile(spec: QiModelSpec): Boolean {
        if (activeModel?.id == spec.id) {
            unloadModel()
        }
        val a = modelFile(spec).let { !it.exists() || it.delete() }
        val b = partialFile(spec).let { !it.exists() || it.delete() }
        val c = tdb3File(spec).let { !it.exists() || it.delete() }
        return a && b && c
    }

    /**
     * Carrega o modelo selecionado:
     *  - Se `spec.useBase3 == true`: converte GGUF -> .tdb3 (se ainda não existir) e abre direto
     *    no motor nativo QI-Base3-LLM C11 (0 MUL / 0 float, Flash-as-RAM, sem llama-server!).
     *  - Caso contrário: executa o binário embutido `libqi_llama_server.so` em 127.0.0.1:8080.
     */
    fun loadModel(spec: QiModelSpec) {
        if (QiPrefs.isKidsModeEnabled(appContext)) {
            updateRuntime(
                ModelRuntimeState.UNLOADED,
                null,
                "🛡️ Bloqueado pelo Modo Infantil (Somente Flash Certificado)"
            )
            return
        }
        val file = modelFile(spec)
        val tdb3 = tdb3File(spec)
        if (spec.useBase3) {
            if (!tdb3.exists() && !file.exists()) {
                updateRuntime(ModelRuntimeState.ERROR, null, "Baixe o modelo ${spec.name} primeiro.")
                return
            }
            unloadModelInternal(notify = false)
            QiPrefs.setSelectedModelId(appContext, spec.id)
            updateRuntime(ModelRuntimeState.LOADING, spec, "🧬 Preparando Motor Base-3 C11 (${spec.name})...")

            ioExecutor.execute {
                try {
                    val engine = QiEngine.getInstance(appContext)
                    if (!tdb3.exists() || tdb3.length() < 1_000_000L) {
                        updateRuntime(
                            ModelRuntimeState.LOADING,
                            spec,
                            "🧬 Convertendo GGUF → Base-3 3³ (.tdb3) no Flash... aguarde (~30s)"
                        )
                        val tmpOut = File(modelsDir(), tdb3.name + ".tmp")
                        if (tmpOut.exists()) tmpOut.delete()
                        val res = engine.nativeConvertGgufToTdb3(file.absolutePath, tmpOut.absolutePath)
                        if (res != "OK") {
                            tmpOut.delete()
                            throw IllegalStateException("Falha na conversão Base-3: $res")
                        }
                        if (tdb3.exists()) tdb3.delete()
                        if (!tmpOut.renameTo(tdb3)) {
                            throw IllegalStateException("Não foi possível renomear .tdb3 final")
                        }
                    }

                    updateRuntime(
                        ModelRuntimeState.LOADING,
                        spec,
                        "🧬 Mapeando .tdb3 em Flash-as-RAM (0 MUL)..."
                    )
                    val availCpus = Runtime.getRuntime().availableProcessors()
                    val threads = if (availCpus >= 4) (availCpus - 2).coerceIn(2, 6) else availCpus.coerceAtLeast(1)
                    val ctx = spec.ctxSize.coerceIn(512, 1024)
                    val loaded = engine.nativeLoadBase3Model(tdb3.absolutePath, ctx, threads)
                    if (!loaded) {
                        throw IllegalStateException("Não foi possível abrir ${tdb3.name} no motor Base-3 C11")
                    }

                    activeRamCeilingMb = QiPrefs.getRamCeilingMb(appContext)
                    QiPrefs.setLoyalEnabled(appContext, false)
                    val mb = tdb3.length() / (1024L * 1024L)
                    updateRuntime(
                        ModelRuntimeState.LOADED,
                        spec,
                        "🟢 🧬 Base-3 C11 Nativo ativo (${mb} MiB .tdb3 · 0 MUL · ${threads}T)"
                    )
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to load Base-3 model", e)
                    unloadModelInternal(notify = false)
                    updateRuntime(
                        ModelRuntimeState.ERROR,
                        null,
                        "Erro Base-3: ${e.message}"
                    )
                }
            }
            return
        }

        if (!file.exists()) {
            updateRuntime(ModelRuntimeState.ERROR, null, "Baixe o modelo ${spec.name} primeiro.")
            return
        }
        val bin = serverBinaryFile()
        if (!bin.exists()) {
            updateRuntime(
                ModelRuntimeState.ERROR,
                null,
                "Motor ARM64 (libqi_llama_server.so) não encontrado neste ABI."
            )
            return
        }

        unloadModelInternal(notify = false)
        QiPrefs.setSelectedModelId(appContext, spec.id)
        val ceilingMb = QiPrefs.getRamCeilingMb(appContext)
        val ceilingShort = when {
            ceilingMb == QiPrefs.RAM_CEILING_UNLIMITED -> "Modo Livre (OS mmap)"
            ceilingMb > 0 -> "Teto ${ceilingMb} MiB"
            else -> "Auto 1/8 RAM"
        }
        updateRuntime(ModelRuntimeState.LOADING, spec, "Carregando ${spec.name} ($ceilingShort)...")

        ioExecutor.execute {
            try {
                val threads = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)
                val mobileCtx = spec.ctxSize.coerceAtMost(2048)
                val cmd = mutableListOf(
                    bin.absolutePath,
                    "--model", file.absolutePath,
                    "--alias", "loyal",
                    "--ctx-size", mobileCtx.toString(),
                    "--threads", threads.toString(),
                    "--gpu-layers", "0",
                    "--no-webui",
                    "--reasoning", "off",
                    "--reasoning-budget", "0",
                    "--host", "127.0.0.1",
                    "--port", "8080"
                )
                if (spec.isLoyal) {
                    cmd.addAll(
                        listOf(
                            "--cache-type-k", "q8_0",
                            "--cache-type-v", "q8_0",
                            "--jinja",
                            "--temp", "0.7",
                            "--top-p", "0.9",
                            "--top-k", "20",
                            "--min-p", "0.05",
                            "--presence-penalty", "1.2"
                        )
                    )
                }

                val pb = ProcessBuilder(cmd)
                pb.directory(modelsDir())
                pb.redirectErrorStream(true)
                val env = pb.environment()
                if (ceilingMb == QiPrefs.RAM_CEILING_UNLIMITED) {
                    env["QI_FLASH_STREAM"] = "0"
                } else {
                    env["QI_FLASH_STREAM"] = "1"
                    env["QI_CACHE_BUDGET_MB"] = if (ceilingMb > 0) ceilingMb.toString() else "auto"
                }
                env["QI_PIN_TOPDOWN"] = "1"
                env["TMPDIR"] = appContext.cacheDir.absolutePath

                val proc = pb.start()
                serverProcess = proc

                // Consome stdout/stderr em background para nunca travar pipe
                var lastLogLine = ""
                ioExecutor.execute {
                    try {
                        BufferedReader(InputStreamReader(proc.inputStream)).use { br ->
                            while (true) {
                                val line = br.readLine() ?: break
                                lastLogLine = line
                                Log.d(TAG, "[llama-server] $line")
                            }
                        }
                    } catch (_: Exception) {
                    }
                }

                // Aguarda /health responder 200 OK (até 120s para modelos de 6 GB)
                var ready = false
                val deadline = System.currentTimeMillis() + 120_000L
                while (System.currentTimeMillis() < deadline) {
                    if (!proc.isAlive) {
                        throw IllegalStateException(
                            "Motor encerrou (exit=${proc.exitValue()}): ${lastLogLine.take(120)}"
                        )
                    }
                    if (checkHealth()) {
                        ready = true
                        break
                    }
                    Thread.sleep(500L)
                }

                if (!ready) {
                    unloadModelInternal(notify = false)
                    throw IllegalStateException("Timeout aguardando ${spec.name} iniciar em 127.0.0.1:8080")
                }

                activeRamCeilingMb = ceilingMb
                QiPrefs.setLoyalUrl(appContext, LOCAL_SERVER_URL)
                QiPrefs.setLoyalEnabled(appContext, true)
                updateRuntime(
                    ModelRuntimeState.LOADED,
                    spec,
                    "🟢 Carregado: ${spec.name} · $ceilingShort"
                )
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load model", e)
                unloadModelInternal(notify = false)
                updateRuntime(
                    ModelRuntimeState.ERROR,
                    null,
                    "Erro ao carregar: ${e.message}"
                )
            }
        }
    }

    /** Descarrega o modelo da RAM imediatamente para isolar/testar somente o Flash O(1) do QI. */
    fun unloadModel() {
        ioExecutor.execute {
            unloadModelInternal(notify = true)
        }
    }

    private fun unloadModelInternal(notify: Boolean) {
        try {
            QiEngine.getInstance(appContext).nativeUnloadBase3Model()
        } catch (_: Exception) {
        }
        val p = serverProcess
        serverProcess = null
        activeRamCeilingMb = null
        if (p != null) {
            try {
                p.destroy()
                if (p.isAlive) p.destroyForcibly()
            } catch (_: Exception) {
            }
        }
        QiPrefs.setLoyalEnabled(appContext, false)
        if (notify) {
            updateRuntime(
                ModelRuntimeState.UNLOADED,
                null,
                "⚪ Descarregado — rodando 100% no Flash O(1) QI"
            )
        }
    }

    private fun checkHealth(): Boolean {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL("$LOCAL_SERVER_URL/health").openConnection() as HttpURLConnection).apply {
                connectTimeout = 400
                readTimeout = 400
                requestMethod = "GET"
            }
            conn.responseCode == 200
        } catch (_: Exception) {
            false
        } finally {
            conn?.disconnect()
        }
    }

    private fun updateRuntime(state: ModelRuntimeState, model: QiModelSpec?, detail: String) {
        runtimeState = state
        activeModel = model
        statusDetail = detail
        mainHandler.post {
            for (l in listeners) l.onRuntimeStateChanged(state, model, detail)
        }
    }

    private fun emitDownloadProgress(progress: ModelDownloadProgress) {
        mainHandler.post {
            for (l in listeners) l.onDownloadProgress(progress)
        }
    }

    private fun defaultFallbackCatalog(): List<QiModelSpec> = listOf(
        QiModelSpec(
            id = "qi-base3-0.5b",
            name = "🧬 QI Base-3 0.5B Nativo (Recomendado · Motor C11 · 0 MUL)",
            description = "Motor nativo QI-Base3-LLM (3³ = 27 níveis balanceados, 0 MUL / 0 float no kernel ARM64, Flash-as-RAM .tdb3 sem llama-server).",
            filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            sizeBytes = 491400032L,
            minRamGb = 3,
            ctxSize = 1024,
            isLoyal = false,
            recommended = true,
            useBase3 = true
        ),
        QiModelSpec(
            id = "qi-base3-1.5b",
            name = "🧬 QI Base-3 1.5B Nativo (Motor C11 · 0 MUL · Reaproveita Qwen 1.5B)",
            description = "Roda os pesos do Qwen 2.5 1.5B convertidos para Base-3 3³ (.tdb3) direto no motor C11 sem llama-server.",
            filename = "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sizeBytes = 1117320736L,
            minRamGb = 4,
            ctxSize = 1024,
            isLoyal = false,
            recommended = false,
            useBase3 = true
        ),
        QiModelSpec(
            id = "qwen2.5-1.5b",
            name = "Qwen 2.5 1.5B Instruct (GGUF · Liso PT-BR)",
            description = "Motor GGUF clássico (1,04 GiB) com aceleração ARM64 dotprod para comparar lado a lado com o motor Base-3.",
            filename = "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sizeBytes = 1117320736L,
            minRamGb = 4,
            ctxSize = 2048,
            isLoyal = false,
            recommended = false,
            useBase3 = false
        )
    )
}
