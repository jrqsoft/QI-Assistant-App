package com.jrqsoft.qi

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

data class QiCertPack(
    val id: String,
    val area: String,
    val subarea: String,
    val description: String,
    val url: String,
    val kidsSafe: Boolean,
    val count: Int
)

data class QiCertSyncResult(
    val pack: QiCertPack,
    val importedCount: Int,
    val error: String? = null
)

/**
 * Sincronizador de Pacotes Certificados (jrqsoft/QI-Certification + brain-packs):
 *  - Lê manifestos de áreas certificadas direto do GitHub
 *  - Importa somente registros com `estado == "certified"` para o Cofre Flash O(1)
 *  - Preserva o carimbo eterno (`🏅 Área / Subárea · @auditor · #commit`) em cada resposta!
 */
object QiCertSync {

    private const val TAG = "QiCertSync"
    private val MANIFEST_URLS = listOf(
        "https://raw.githubusercontent.com/jrqsoft/QI-Certification/main/packs/manifest.json",
        "https://raw.githubusercontent.com/jrqsoft/QI-Assistant-App/main/brain-packs/manifest.json"
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val executor = Executors.newSingleThreadExecutor()

    fun fetchAvailablePacks(onDone: (List<QiCertPack>, String) -> Unit) {
        executor.execute {
            val merged = LinkedHashMap<String, QiCertPack>()
            var sourcesOk = 0
            for (urlStr in MANIFEST_URLS) {
                try {
                    val text = httpGetText(urlStr) ?: continue
                    val root = JSONObject(text)
                    val arr = root.optJSONArray("packs") ?: continue
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        val pack = QiCertPack(
                            id = o.getString("id"),
                            area = o.optString("area", "Geral"),
                            subarea = o.optString("subarea", ""),
                            description = o.optString("description", ""),
                            url = o.getString("url"),
                            kidsSafe = o.optBoolean("kids_safe", false),
                            count = o.optInt("count", 0)
                        )
                        merged[pack.id] = pack
                    }
                    sourcesOk++
                } catch (e: Exception) {
                    Log.d(TAG, "Cert manifest source skipped ($urlStr): ${e.message}")
                }
            }
            val list = merged.values.toList()
            val summary = if (list.isEmpty()) {
                "Sem conexão com o GitHub no momento."
            } else {
                "${list.size} pacotes certificados encontrados ($sourcesOk fonte(s))"
            }
            mainHandler.post { onDone(list, summary) }
        }
    }

    fun syncPackIntoFlash(
        context: Context,
        pack: QiCertPack,
        onDone: (QiCertSyncResult) -> Unit
    ) {
        val engine = QiEngine.getInstance(context)
        engine.ensureInitialized {
            executor.execute {
                try {
                    val text = httpGetText(pack.url)
                        ?: throw IllegalStateException("Não foi possível baixar ${pack.area}")
                    val root = JSONObject(text)
                    val records = root.optJSONArray("records")
                        ?: throw IllegalStateException("Formato inválido de pacote certificado")

                    var imported = 0
                    for (i in 0 until records.length()) {
                        val rec = records.getJSONObject(i)
                        val estado = rec.optString("estado", "certified")
                        if (!estado.equals("certified", ignoreCase = true)) continue

                        val pergunta = rec.optString("pergunta", "").trim()
                        val resposta = rec.optString("resposta", "").trim()
                        if (pergunta.isEmpty() || resposta.isEmpty()) continue

                        val area = rec.optString("area", pack.area).trim()
                        val subarea = rec.optString("subarea", pack.subarea).trim()
                        val auditor = rec.optString("verified_auditor", rec.optString("auditor_declarado", "@jrqsoft")).trim()
                        val commit = rec.optString("commit_sha", "git").trim().take(7)

                        val stamp = buildString {
                            append(QiSafety.CERT_MARKER)
                            append("Certificado · ")
                            append(area)
                            if (subarea.isNotEmpty()) {
                                append(" / ")
                                append(subarea)
                            }
                            if (auditor.isNotEmpty()) {
                                append(" · ")
                                append(if (auditor.startsWith("@")) auditor else "@$auditor")
                            }
                            if (commit.isNotEmpty()) {
                                append(" · #")
                                append(commit)
                            }
                        }

                        val fullAnswer = if (resposta.contains("🏅")) resposta else "$resposta$stamp"
                        if (engine.nativeTeachAndCommit(pergunta, fullAnswer)) {
                            imported++
                        }
                    }

                    engine.refreshStatus()
                    mainHandler.post { onDone(QiCertSyncResult(pack, imported, null)) }
                } catch (e: Exception) {
                    mainHandler.post {
                        onDone(QiCertSyncResult(pack, 0, e.message ?: "Erro ao importar pacote"))
                    }
                }
            }
        }
    }

    /** Importa um arquivo JSON local (exportado pelo QI ou QI-Certification) para o Cofre Flash O(1). */
    fun importLocalJsonIntoFlash(
        context: Context,
        jsonText: String,
        onDone: (Int, String?) -> Unit
    ) {
        val engine = QiEngine.getInstance(context)
        engine.ensureInitialized {
            executor.execute {
                try {
                    val trimmed = jsonText.trim()
                    val records: org.json.JSONArray
                    val defaultArea: String
                    val defaultSub: String
                    if (trimmed.startsWith("[")) {
                        records = org.json.JSONArray(trimmed)
                        defaultArea = "Comunidade"
                        defaultSub = "Importado"
                    } else {
                        val root = JSONObject(trimmed)
                        records = root.optJSONArray("records")
                            ?: throw IllegalStateException("JSON sem campo 'records'")
                        defaultArea = root.optString("area", "Comunidade")
                        defaultSub = root.optString("subarea", "Importado")
                    }

                    var imported = 0
                    for (i in 0 until records.length()) {
                        val rec = records.getJSONObject(i)
                        val estado = rec.optString("estado", "certified")
                        if (!estado.equals("certified", ignoreCase = true)) continue

                        val pergunta = rec.optString("pergunta", "").trim()
                        val resposta = rec.optString("resposta", "").trim()
                        if (pergunta.isEmpty() || resposta.isEmpty()) continue

                        val area = rec.optString("area", defaultArea).trim()
                        val subarea = rec.optString("subarea", defaultSub).trim()
                        val auditor = rec.optString("verified_auditor", rec.optString("auditor_declarado", "")).trim()
                        val commit = rec.optString("commit_sha", "").trim().take(7)

                        val fullAnswer = if (resposta.contains("🏅") || auditor.isEmpty()) {
                            resposta
                        } else {
                            buildString {
                                append(resposta)
                                append(QiSafety.CERT_MARKER)
                                append("Certificado · ")
                                append(area)
                                if (subarea.isNotEmpty()) append(" / ").append(subarea)
                                append(" · ")
                                append(if (auditor.startsWith("@")) auditor else "@$auditor")
                                if (commit.isNotEmpty()) append(" · #").append(commit)
                            }
                        }
                        if (engine.nativeTeachAndCommit(pergunta, fullAnswer)) {
                            imported++
                        }
                    }
                    engine.refreshStatus()
                    mainHandler.post { onDone(imported, null) }
                } catch (e: Exception) {
                    mainHandler.post { onDone(0, e.message ?: "Erro ao ler JSON") }
                }
            }
        }
    }

    /** Exporta todas as lições do Cofre Flash para JSON compatível com QI-Certification. */
    fun exportVaultJsonFile(
        context: Context,
        area: String,
        subarea: String,
        auditor: String,
        onDone: (java.io.File?, Int, String?) -> Unit
    ) {
        val engine = QiEngine.getInstance(context)
        engine.ensureInitialized {
            executor.execute {
                try {
                    val dir = java.io.File(context.cacheDir, "exports").apply { mkdirs() }
                    val ts = java.text.SimpleDateFormat("yyyyMMdd-HHmm", java.util.Locale.US)
                        .format(java.util.Date())
                    val outFile = java.io.File(dir, "qi-brain-$ts.json")
                    val count = engine.nativeExportVaultJson(outFile.absolutePath, area, subarea, auditor)
                    if (count < 0) {
                        throw IllegalStateException("Erro C11 ao exportar cofre (code=$count)")
                    }
                    mainHandler.post { onDone(outFile, count, null) }
                } catch (e: Exception) {
                    mainHandler.post { onDone(null, 0, e.message ?: "Erro na exportação") }
                }
            }
        }
    }

    /** Compacta o Cofre Flash binário real (*.tdbl + qi_master.idx + qi_manifest.bin) em ZIP para backup. */
    fun exportVaultBinaryZip(
        context: Context,
        onDone: (java.io.File?, Int, String?) -> Unit
    ) {
        executor.execute {
            try {
                val vaultDir = java.io.File(context.filesDir, "qi_vault")
                val files = vaultDir.listFiles()?.filter { it.isFile && !it.name.startsWith(".") }.orEmpty()
                if (files.isEmpty()) {
                    throw IllegalStateException("Cofre Flash vazio.")
                }
                val outDir = java.io.File(context.cacheDir, "exports").apply { mkdirs() }
                val ts = java.text.SimpleDateFormat("yyyyMMdd-HHmm", java.util.Locale.US)
                    .format(java.util.Date())
                val zipFile = java.io.File(outDir, "qi-vault-tdbl-$ts.zip")
                java.util.zip.ZipOutputStream(java.io.FileOutputStream(zipFile)).use { zos ->
                    val buf = ByteArray(16 * 1024)
                    for (f in files) {
                        zos.putNextEntry(java.util.zip.ZipEntry(f.name))
                        java.io.FileInputStream(f).use { fis ->
                            while (true) {
                                val n = fis.read(buf)
                                if (n <= 0) break
                                zos.write(buf, 0, n)
                            }
                        }
                        zos.closeEntry()
                    }
                }
                mainHandler.post { onDone(zipFile, files.size, null) }
            } catch (e: Exception) {
                mainHandler.post { onDone(null, 0, e.message ?: "Erro ao gerar backup .tdbl") }
            }
        }
    }

    private fun httpGetText(urlStr: String): String? {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                connectTimeout = 6000
                readTimeout = 10000
                requestMethod = "GET"
            }
            if (conn.responseCode in 200..299) {
                conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            } else null
        } finally {
            conn?.disconnect()
        }
    }
}
