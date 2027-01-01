package com.jrqsoft.qi

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.text.format.Formatter
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class QiVisionFileSource(
    val filename: String,
    val url: String,
    val sizeBytes: Long
)

data class QiVisionModelSpec(
    val id: String,
    val name: String,
    val description: String,
    val compactB39: Boolean,
    val steps: Int,
    val defaultWidth: Int,
    val defaultHeight: Int,
    val finalDiskBytes: Long,
    val minFreeBytes: Long,
    val minRamGb: Int,
    val recommended: Boolean,
    val vaeOutputName: String,
    val vaeSource: QiVisionFileSource,
    val ditOutputName: String,
    val ditSource: QiVisionFileSource,
    val qwen3OutputName: String,
    val qwen3TokenizerName: String,
    val qwen3TokenizerUrl: String,
    val qwen3Shards: List<QiVisionFileSource>
)

data class QiVisionSetupProgress(
    val modelId: String,
    val active: Boolean,
    val percent: Int,
    val stageTitle: String,
    val detail: String,
    val completed: Boolean = false,
    val error: String? = null
)

/**
 * Gerenciador 100% Automático do Módulo Base-3 Vision (FLUX.2-klein-4B):
 *  - Busca catálogo remoto `models/vision_manifest.json` no GitHub (com fallback offline embutido)
 *  - Faz download resumível (`Range: bytes=...` + redirect 301/302/307/308 para HuggingFace CDN)
 *  - Executa pipeline sequencial de pico mínimo de armazenamento:
 *      Etapa 1/3: Baixa VAE -> converte `.tdb3vae` -> apaga bruto
 *      Etapa 2/3: Baixa DiT -> converte `.tdb3v` (B3-9) -> apaga bruto (~7.7 GB liberados na hora!)
 *      Etapa 3/3: Baixa Qwen3 (2 shards + tokenizer.json) -> converte `.tdb3t` direto sem mesclar -> apaga brutos!
 *  - Ativa o módulo automaticamente e zera todos os buffers nativos (`flushBuffers()` -> 0 B RAM!).
 */
class QiVisionManager private constructor(private val appContext: Context) {

    companion object {
        private const val TAG = "QiVisionManager"
        private const val MANIFEST_URL =
            "https://raw.githubusercontent.com/jrqsoft/QI-Assistant-App/main/models/vision_manifest.json"

        @Volatile
        private var instance: QiVisionManager? = null

        fun getInstance(context: Context): QiVisionManager {
            return instance ?: synchronized(this) {
                instance ?: QiVisionManager(context.applicationContext).also { instance = it }
            }
        }
    }

    interface Listener {
        fun onVisionCatalogUpdated(models: List<QiVisionModelSpec>, fromNetwork: Boolean) {}
        fun onVisionSetupProgress(progress: QiVisionSetupProgress) {}
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val ioExecutor = Executors.newCachedThreadPool()
    private val listeners = CopyOnWriteArraySet<Listener>()
    private val running = AtomicBoolean(false)
    private val cancelFlag = AtomicBoolean(false)

    @Volatile
    var catalog: List<QiVisionModelSpec> = defaultFallbackCatalog()
        private set

    @Volatile
    var lastProgress: QiVisionSetupProgress? = null
        private set

    fun isRunning(): Boolean = running.get()

    fun addListener(listener: Listener) {
        listeners.add(listener)
    }

    fun removeListener(listener: Listener) {
        listeners.remove(listener)
    }

    fun visionModelsDir(): File {
        val base = appContext.getExternalFilesDir("qi_vision") ?: QiVisionModule.visionDir(appContext)
        if (!base.exists()) base.mkdirs()
        return base
    }

    fun vaeVaultFile(spec: QiVisionModelSpec): File = File(visionModelsDir(), spec.vaeOutputName)
    fun ditVaultFile(spec: QiVisionModelSpec): File = File(visionModelsDir(), spec.ditOutputName)
    fun qwen3VaultFile(spec: QiVisionModelSpec): File = File(visionModelsDir(), spec.qwen3OutputName)

    fun isFullyInstalled(spec: QiVisionModelSpec): Boolean =
        isValidVault(vaeVaultFile(spec), 10_000_000L) &&
            isValidVault(ditVaultFile(spec), 50_000_000L) &&
            isValidVault(qwen3VaultFile(spec), 50_000_000L)

    fun installedStageCount(spec: QiVisionModelSpec): Int {
        var n = 0
        if (isValidVault(vaeVaultFile(spec), 10_000_000L)) n++
        if (isValidVault(ditVaultFile(spec), 50_000_000L)) n++
        if (isValidVault(qwen3VaultFile(spec), 50_000_000L)) n++
        return n
    }

    private fun isValidVault(f: File, minBytes: Long): Boolean = f.exists() && f.length() >= minBytes

    fun fetchCatalogFromRepo(onDone: ((List<QiVisionModelSpec>, Boolean) -> Unit)? = null) {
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
                Log.w(TAG, "Using offline fallback vision catalog: ${e.message}")
                defaultFallbackCatalog()
            }
            catalog = parsed
            mainHandler.post {
                for (l in listeners) l.onVisionCatalogUpdated(parsed, fromNetwork)
                onDone?.invoke(parsed, fromNetwork)
            }
        }
    }

    private fun parseManifest(jsonStr: String): List<QiVisionModelSpec> {
        val root = JSONObject(jsonStr)
        val arr = root.optJSONArray("models") ?: return emptyList()
        val out = mutableListOf<QiVisionModelSpec>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val vaeObj = o.getJSONObject("vae")
            val ditObj = o.getJSONObject("dit")
            val q3Obj = o.getJSONObject("qwen3")
            val shardsArr = q3Obj.getJSONArray("shards")
            val shards = mutableListOf<QiVisionFileSource>()
            for (s in 0 until shardsArr.length()) {
                val so = shardsArr.getJSONObject(s)
                shards.add(
                    QiVisionFileSource(
                        filename = so.getString("filename"),
                        url = so.getString("url"),
                        sizeBytes = so.optLong("size_bytes", 0L)
                    )
                )
            }
            out.add(
                QiVisionModelSpec(
                    id = o.getString("id"),
                    name = o.getString("name"),
                    description = o.optString("description", ""),
                    compactB39 = o.optBoolean("compact_b3_9", true),
                    steps = o.optInt("steps", 4),
                    defaultWidth = o.optInt("default_width", 384),
                    defaultHeight = o.optInt("default_height", 384),
                    finalDiskBytes = o.optLong("final_disk_bytes", 5_583_457_484L),
                    minFreeBytes = o.optLong("min_free_bytes", 9_663_676_416L),
                    minRamGb = o.optInt("min_ram_gb", 6),
                    recommended = o.optBoolean("recommended", true),
                    vaeOutputName = vaeObj.getString("output_filename"),
                    vaeSource = QiVisionFileSource(
                        filename = vaeObj.getString("source_filename"),
                        url = vaeObj.getString("url"),
                        sizeBytes = vaeObj.optLong("size_bytes", 168_100_000L)
                    ),
                    ditOutputName = ditObj.getString("output_filename"),
                    ditSource = QiVisionFileSource(
                        filename = ditObj.getString("source_filename"),
                        url = ditObj.getString("url"),
                        sizeBytes = ditObj.optLong("size_bytes", 7_750_000_000L)
                    ),
                    qwen3OutputName = q3Obj.getString("output_filename"),
                    qwen3TokenizerName = q3Obj.getString("tokenizer_filename"),
                    qwen3TokenizerUrl = q3Obj.getString("tokenizer_url"),
                    qwen3Shards = shards
                )
            )
        }
        return out
    }

    fun cancelSetup() {
        cancelFlag.set(true)
    }

    fun deleteAllVisionFiles(spec: QiVisionModelSpec) {
        cancelSetup()
        val dir = visionModelsDir()
        listOf(
            vaeVaultFile(spec),
            ditVaultFile(spec),
            qwen3VaultFile(spec),
            File(dir, spec.vaeSource.filename),
            File(dir, "${spec.vaeSource.filename}.part"),
            File(dir, "${spec.vaeOutputName}.tmp"),
            File(dir, spec.ditSource.filename),
            File(dir, "${spec.ditSource.filename}.part"),
            File(dir, "${spec.ditOutputName}.tmp"),
            File(dir, spec.qwen3TokenizerName),
            File(dir, "${spec.qwen3TokenizerName}.part"),
            File(dir, "${spec.qwen3OutputName}.tmp")
        ).forEach { if (it.exists()) it.delete() }
        for (sh in spec.qwen3Shards) {
            File(dir, sh.filename).let { if (it.exists()) it.delete() }
            File(dir, "${sh.filename}.part").let { if (it.exists()) it.delete() }
        }
        QiVisionModule.flushBuffers()
    }

    /**
     * Inicia o download + conversão automática em 1 toque (3 etapas sequenciais).
     * Etapas já convertidas em disco são puladas automaticamente (retomada inteligente).
     */
    fun startAutomaticSetup(spec: QiVisionModelSpec) {
        if (!running.compareAndSet(false, true)) return
        cancelFlag.set(false)

        ioExecutor.execute {
            val dir = visionModelsDir()
            try {
                // Verifica espaço livre apenas para o que falta baixar/converter
                val vaeVault = vaeVaultFile(spec)
                val ditVault = ditVaultFile(spec)
                val qwen3Vault = qwen3VaultFile(spec)

                val needVae = !isValidVault(vaeVault, 10_000_000L)
                val needDit = !isValidVault(ditVault, 50_000_000L)
                val needQwen3 = !isValidVault(qwen3Vault, 50_000_000L)

                if (needDit || needQwen3) {
                    val stat = StatFs(dir.absolutePath)
                    val freeBytes = stat.availableBytes
                    val minNeeded = if (needQwen3) 8_800_000_000L else 8_200_000_000L
                    if (freeBytes < minNeeded) {
                        val freeStr = Formatter.formatShortFileSize(appContext, freeBytes)
                        val needStr = Formatter.formatShortFileSize(appContext, minNeeded)
                        throw IllegalStateException(
                            "Espaço livre insuficiente ($freeStr livres; precisa de pelo menos $needStr livres para baixar e converter sem lotar o Flash)."
                        )
                    }
                }

                // =============================================================
                // ETAPA 1/3: AutoencoderKL VAE (.tdb3vae)
                // =============================================================
                if (needVae) {
                    val rawVae = File(dir, spec.vaeSource.filename)
                    downloadResumable(
                        urlStr = spec.vaeSource.url,
                        destFile = rawVae,
                        expectedSize = spec.vaeSource.sizeBytes
                    ) { dl, tot, pct, mbps ->
                        val overall = (pct * 5) / 100
                        emitProgress(
                            QiVisionSetupProgress(
                                modelId = spec.id,
                                active = true,
                                percent = overall,
                                stageTitle = "Etapa 1/3 · Baixando VAE (AutoencoderKL)",
                                detail = "${fmtBytes(dl)} / ${fmtBytes(tot)} ($pct%) · $mbps"
                            )
                        )
                    }
                    checkCancelled()
                    emitProgress(
                        QiVisionSetupProgress(
                            modelId = spec.id,
                            active = true,
                            percent = 6,
                            stageTitle = "Etapa 1/3 · Convertendo VAE → .tdb3vae (BN2d)",
                            detail = "Empacotando FP16 + BatchNorm2d FLUX.2 no Flash..."
                        )
                    )
                    val tmpVae = File(dir, "${spec.vaeOutputName}.tmp")
                    if (tmpVae.exists()) tmpVae.delete()
                    val vrc = QiVisionModule.convertVaeOnDevice(rawVae.absolutePath, tmpVae.absolutePath)
                    if (vrc != 0 || !tmpVae.exists()) {
                        tmpVae.delete()
                        throw IllegalStateException("Falha ao converter VAE safetensors → .tdb3vae (código $vrc)")
                    }
                    if (vaeVault.exists()) vaeVault.delete()
                    if (!tmpVae.renameTo(vaeVault)) {
                        throw IllegalStateException("Falha ao salvar ${vaeVault.name}")
                    }
                    rawVae.delete()
                    QiPrefs.setVisionVaePath(appContext, vaeVault.absolutePath)
                    QiVisionModule.flushBuffers()
                } else {
                    QiPrefs.setVisionVaePath(appContext, vaeVault.absolutePath)
                }

                // =============================================================
                // ETAPA 2/3: FLUX.2-klein-4B DiT (.tdb3v B3-9)
                // =============================================================
                if (needDit) {
                    val rawDit = File(dir, spec.ditSource.filename)
                    downloadResumable(
                        urlStr = spec.ditSource.url,
                        destFile = rawDit,
                        expectedSize = spec.ditSource.sizeBytes
                    ) { dl, tot, pct, mbps ->
                        val overall = 8 + (pct * 34) / 100 // 8..42%
                        emitProgress(
                            QiVisionSetupProgress(
                                modelId = spec.id,
                                active = true,
                                percent = overall,
                                stageTitle = "Etapa 2/3 · Baixando FLUX.2-klein-4B DiT",
                                detail = "${fmtBytes(dl)} / ${fmtBytes(tot)} ($pct%) · $mbps"
                            )
                        )
                    }
                    checkCancelled()
                    emitProgress(
                        QiVisionSetupProgress(
                            modelId = spec.id,
                            active = true,
                            percent = 43,
                            stageTitle = "Etapa 2/3 · Convertendo DiT → Base-3 (.tdb3v)",
                            detail = "Streaming row-by-row (< 32 MiB RAM)..."
                        )
                    )
                    val tmpDit = File(dir, "${spec.ditOutputName}.tmp")
                    if (tmpDit.exists()) tmpDit.delete()
                    val ditRes = QiVisionModule.convertSafetensorsWithProgress(
                        srcSafetensors = rawDit.absolutePath,
                        dstTdb3v = tmpDit.absolutePath,
                        compactB39 = spec.compactB39,
                        progress = object : QiVisionModule.ConvertProgressCallback {
                            override fun onConvertProgress(percent: Int, stage: String) {
                                val overall = 43 + (percent * 12) / 100 // 43..55%
                                emitProgress(
                                    QiVisionSetupProgress(
                                        modelId = spec.id,
                                        active = true,
                                        percent = overall,
                                        stageTitle = "Etapa 2/3 · Convertendo DiT → Base-3 ($percent%)",
                                        detail = stage
                                    )
                                )
                            }
                        }
                    )
                    if (!ditRes.startsWith("OK") || !tmpDit.exists()) {
                        tmpDit.delete()
                        throw IllegalStateException("Falha na conversão DiT: $ditRes")
                    }
                    if (ditVault.exists()) ditVault.delete()
                    if (!tmpDit.renameTo(ditVault)) {
                        throw IllegalStateException("Falha ao salvar ${ditVault.name}")
                    }
                    // Apaga imediatamente os ~7.75 GB brutos antes de baixar o Qwen3!
                    rawDit.delete()
                    QiPrefs.setVisionDitPath(appContext, ditVault.absolutePath)
                    QiVisionModule.flushBuffers()
                } else {
                    QiPrefs.setVisionDitPath(appContext, ditVault.absolutePath)
                }

                // =============================================================
                // ETAPA 3/3: Qwen3-4B Text Encoder (2 shards + tokenizer -> .tdb3t)
                // =============================================================
                if (needQwen3) {
                    val tokFile = File(dir, spec.qwen3TokenizerName)
                    downloadResumable(
                        urlStr = spec.qwen3TokenizerUrl,
                        destFile = tokFile,
                        expectedSize = 11_400_000L
                    ) { dl, tot, pct, mbps ->
                        emitProgress(
                            QiVisionSetupProgress(
                                modelId = spec.id,
                                active = true,
                                percent = 56,
                                stageTitle = "Etapa 3/3 · Baixando tokenizer.json Qwen3",
                                detail = "${fmtBytes(dl)} / ${fmtBytes(tot)} ($pct%) · $mbps"
                            )
                        )
                    }
                    checkCancelled()

                    val shardFiles = mutableListOf<File>()
                    val totalShards = spec.qwen3Shards.size.coerceAtLeast(1)
                    spec.qwen3Shards.forEachIndexed { idx, sh ->
                        val f = File(dir, sh.filename)
                        shardFiles.add(f)
                        downloadResumable(
                            urlStr = sh.url,
                            destFile = f,
                            expectedSize = sh.sizeBytes
                        ) { dl, tot, pct, mbps ->
                            val sliceStart = 57 + (idx * 28) / totalShards
                            val sliceSpan = 28 / totalShards
                            val overall = sliceStart + (pct * sliceSpan) / 100 // 57..85%
                            emitProgress(
                                QiVisionSetupProgress(
                                    modelId = spec.id,
                                    active = true,
                                    percent = overall,
                                    stageTitle = "Etapa 3/3 · Baixando Qwen3-4B (Parte ${idx + 1}/$totalShards)",
                                    detail = "${fmtBytes(dl)} / ${fmtBytes(tot)} ($pct%) · $mbps"
                                )
                            )
                        }
                        checkCancelled()
                    }

                    emitProgress(
                        QiVisionSetupProgress(
                            modelId = spec.id,
                            active = true,
                            percent = 86,
                            stageTitle = "Etapa 3/3 · Convertendo Qwen3 → Base-3 (.tdb3t)",
                            detail = "Streaming direto dos 2 shards (camadas 0..26, < 16 MiB RAM)..."
                        )
                    )
                    val tmpQ3 = File(dir, "${spec.qwen3OutputName}.tmp")
                    if (tmpQ3.exists()) tmpQ3.delete()
                    val q3Res = QiVisionModule.convertQwen3ShardsWithProgress(
                        shardPaths = shardFiles.map { it.absolutePath }.toTypedArray(),
                        tokenizerJsonPath = tokFile.absolutePath,
                        dstTdb3t = tmpQ3.absolutePath,
                        compactB39 = spec.compactB39,
                        progress = object : QiVisionModule.ConvertProgressCallback {
                            override fun onConvertProgress(percent: Int, stage: String) {
                                val overall = 86 + (percent * 13) / 100 // 86..99%
                                emitProgress(
                                    QiVisionSetupProgress(
                                        modelId = spec.id,
                                        active = true,
                                        percent = overall,
                                        stageTitle = "Etapa 3/3 · Convertendo Qwen3 ($percent%)",
                                        detail = stage
                                    )
                                )
                            }
                        }
                    )
                    if (!q3Res.startsWith("OK") || !tmpQ3.exists()) {
                        tmpQ3.delete()
                        throw IllegalStateException("Falha na conversão Qwen3: $q3Res")
                    }
                    if (qwen3Vault.exists()) qwen3Vault.delete()
                    if (!tmpQ3.renameTo(qwen3Vault)) {
                        throw IllegalStateException("Falha ao salvar ${qwen3Vault.name}")
                    }
                    // Apaga imediatamente ambos os shards (~8.05 GB) + tokenizer.json!
                    shardFiles.forEach { if (it.exists()) it.delete() }
                    if (tokFile.exists()) tokFile.delete()
                    QiPrefs.setVisionQwen3Path(appContext, qwen3Vault.absolutePath)
                    QiVisionModule.flushBuffers()
                } else {
                    QiPrefs.setVisionQwen3Path(appContext, qwen3Vault.absolutePath)
                }

                // Ativa o Vision automaticamente e limpa 100% da RAM de conversão!
                QiPrefs.setVisionVaePath(appContext, vaeVault.absolutePath)
                QiPrefs.setVisionDitPath(appContext, ditVault.absolutePath)
                QiPrefs.setVisionQwen3Path(appContext, qwen3Vault.absolutePath)
                QiPrefs.setVisionEnabled(appContext, true)
                QiVisionModule.ensureEnabledFromPrefs(appContext)
                QiVisionModule.flushBuffers()

                val totalSz = vaeVault.length() + ditVault.length() + qwen3Vault.length()
                emitProgress(
                    QiVisionSetupProgress(
                        modelId = spec.id,
                        active = false,
                        percent = 100,
                        stageTitle = "✅ FLUX.2-klein-4B Base-3 pronto!",
                        detail = "3 cofres prontos (${fmtBytes(totalSz)}) · arquivos brutos apagados · 🧹 RAM 0 B",
                        completed = true
                    )
                )
            } catch (e: Exception) {
                Log.e(TAG, "Vision setup failed or cancelled", e)
                QiVisionModule.flushBuffers()
                emitProgress(
                    QiVisionSetupProgress(
                        modelId = spec.id,
                        active = false,
                        percent = 0,
                        stageTitle = if (cancelFlag.get()) "⏹️ Download/conversão pausado" else "❌ Erro na instalação Vision",
                        detail = e.message ?: "Erro desconhecido",
                        completed = false,
                        error = e.message ?: "Erro desconhecido"
                    )
                )
            } finally {
                running.set(false)
            }
        }
    }

    private fun checkCancelled() {
        if (cancelFlag.get()) {
            throw InterruptedException("Pausado pelo usuário (toque de novo para retomar de onde parou)")
        }
    }

    /**
     * Download HTTP resumível (`.part` + `Range: bytes=...`) com suporte explícito a
     * redirecionamentos 301/302/303/307/308 entre domínios do HuggingFace CDN!
     */
    private fun downloadResumable(
        urlStr: String,
        destFile: File,
        expectedSize: Long,
        onProgress: (downloaded: Long, total: Long, pct: Int, speedLabel: String) -> Unit
    ) {
        if (destFile.exists() && destFile.length() > 100_000L) {
            onProgress(destFile.length(), destFile.length(), 100, "Pronto")
            return
        }
        val partFile = File(destFile.parentFile, "${destFile.name}.part")
        var existing = if (partFile.exists()) partFile.length() else 0L

        var conn: HttpURLConnection? = null
        try {
            var currentUrl = urlStr
            var redirects = 0
            while (true) {
                checkCancelled()
                conn?.disconnect()
                conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = 20_000
                    readTimeout = 45_000
                    setRequestProperty("User-Agent", "QI-Assistant-App/0.3 (Android; Base3-Vision)")
                    if (existing > 0L) {
                        setRequestProperty("Range", "bytes=$existing-")
                    }
                }
                val code = conn.responseCode
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    val loc = conn.getHeaderField("Location")
                        ?: throw IllegalStateException("Redirect $code sem Location em ${destFile.name}")
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    if (++redirects > 8) throw IllegalStateException("Muitos redirecionamentos em ${destFile.name}")
                    continue
                }
                if (code == 416) {
                    // Range já completo no .part!
                    if (destFile.exists()) destFile.delete()
                    if (partFile.renameTo(destFile)) {
                        onProgress(destFile.length(), destFile.length(), 100, "Pronto")
                        return
                    }
                    existing = 0L
                    partFile.delete()
                    continue
                }
                if (code !in 200..299) {
                    throw IllegalStateException("HTTP $code ao baixar ${destFile.name}")
                }
                val append = (code == HttpURLConnection.HTTP_PARTIAL)
                if (!append) existing = 0L

                val contentLen = conn.contentLengthLong
                val total = when {
                    append && contentLen > 0L -> existing + contentLen
                    contentLen > 0L -> contentLen
                    else -> expectedSize
                }

                var downloaded = existing
                var lastNotifyMs = 0L
                var speedWindowStartMs = System.currentTimeMillis()
                var speedWindowBytes = 0L
                var lastSpeedStr = "..."

                conn.inputStream.use { input ->
                    FileOutputStream(partFile, append).use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            checkCancelled()
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            downloaded += n
                            speedWindowBytes += n
                            val now = System.currentTimeMillis()
                            if (now - speedWindowStartMs >= 1000L) {
                                val sec = (now - speedWindowStartMs) / 1000.0
                                val mbps = (speedWindowBytes / (1024.0 * 1024.0)) / sec
                                lastSpeedStr = String.format("%.1f MB/s", mbps)
                                speedWindowStartMs = now
                                speedWindowBytes = 0L
                            }
                            if (now - lastNotifyMs >= 300L) {
                                lastNotifyMs = now
                                val pct = if (total > 0L) ((downloaded * 100L) / total).toInt().coerceIn(0, 100) else 0
                                onProgress(downloaded, total, pct, lastSpeedStr)
                            }
                        }
                        output.flush()
                    }
                }
                if (destFile.exists()) destFile.delete()
                if (!partFile.renameTo(destFile)) {
                    throw IllegalStateException("Falha ao finalizar arquivo ${destFile.name}")
                }
                onProgress(downloaded, total.coerceAtLeast(downloaded), 100, lastSpeedStr)
                return
            }
        } finally {
            conn?.disconnect()
        }
    }

    private fun fmtBytes(bytes: Long): String = Formatter.formatShortFileSize(appContext, bytes)

    private fun emitProgress(progress: QiVisionSetupProgress) {
        lastProgress = progress
        mainHandler.post {
            for (l in listeners) l.onVisionSetupProgress(progress)
        }
    }

    private fun defaultFallbackCatalog(): List<QiVisionModelSpec> = listOf(
        QiVisionModelSpec(
            id = "flux2-klein-4b-b3-9",
            name = "📸 FLUX.2-klein-4B Base-3 (Foto Real · 4 Passos · Apache-2.0)",
            description = "Pipeline 3-Estágios Zero-Leak (Qwen3 .tdb3t → FLUX.2 DiT .tdb3v → AutoencoderKL .tdb3vae). Baixa, converte para Base-3 B3-9 e apaga os arquivos brutos automaticamente! RAM volta a 0 B após cada foto.",
            compactB39 = true,
            steps = 4,
            defaultWidth = 384,
            defaultHeight = 384,
            finalDiskBytes = 5_583_457_484L,
            minFreeBytes = 9_663_676_416L,
            minRamGb = 6,
            recommended = true,
            vaeOutputName = "flux2_vae.tdb3vae",
            vaeSource = QiVisionFileSource(
                filename = "vae_diffusion_pytorch_model.safetensors",
                url = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors",
                sizeBytes = 168_100_000L
            ),
            ditOutputName = "flux2_klein_4b_b3_9.tdb3v",
            ditSource = QiVisionFileSource(
                filename = "dit_diffusion_pytorch_model.safetensors",
                url = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/transformer/diffusion_pytorch_model.safetensors",
                sizeBytes = 7_750_000_000L
            ),
            qwen3OutputName = "flux2_qwen3_b3_9.tdb3t",
            qwen3TokenizerName = "qwen3_tokenizer.json",
            qwen3TokenizerUrl = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/tokenizer/tokenizer.json",
            qwen3Shards = listOf(
                QiVisionFileSource(
                    filename = "qwen3_shard_1_of_2.safetensors",
                    url = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/model-00001-of-00002.safetensors",
                    sizeBytes = 4_970_000_000L
                ),
                QiVisionFileSource(
                    filename = "qwen3_shard_2_of_2.safetensors",
                    url = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/text_encoder/model-00002-of-00002.safetensors",
                    sizeBytes = 3_080_000_000L
                )
            )
        )
    )
}
