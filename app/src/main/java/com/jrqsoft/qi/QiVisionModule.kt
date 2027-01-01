package com.jrqsoft.qi

import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream

/**
 * QI-Base3-Vision (JRQ Soft) — Módulo Opcional de Imagem & Vídeo Base-3 para a QIzinha.
 *
 * Disciplina Flash-as-RAM & Modularidade:
 *  - Se o usuário deixar desligado, `libqi_b3_vision.so` NEM É CARREGADA (0 bytes de RAM!).
 *  - Quando ligado, cada geração faz `mmap -> 4 steps DiT + VAE -> PNG -> munmap` imediato,
 *    sem nunca inchar a RAM junto do `QI-Base3-LLM` (.tdb3).
 */
object QiVisionModule {

    const val INTENT_NONE = 0
    const val INTENT_IMAGE = 1
    const val INTENT_VIDEO = 2

    interface ProgressCallback {
        /** Retorna true para cancelar a geração no próximo passo. */
        fun onProgress(step: Int, totalSteps: Int, stage: String): Boolean
    }

    data class Result(
        val ok: Boolean,
        val outputPath: String,
        val totalMs: Double,
        val denoiseMs: Double,
        val vaeMs: Double,
        val textEncMs: Double = 0.0,
        val error: String? = null
    )

    @Volatile
    private var nativeLoaded = false

    @Volatile
    var isEnabled: Boolean = false
        private set

    @Volatile
    var qwen3Path: String? = null
        private set

    @Volatile
    var ditPath: String? = null
        private set

    @Volatile
    var vaePath: String? = null
        private set

    fun visionDir(context: Context): File =
        File(context.applicationContext.filesDir, "qi_vision").apply { mkdirs() }

    fun outputDir(context: Context): File =
        File(context.applicationContext.cacheDir, "qi_vision_out").apply { mkdirs() }

    fun defaultMiniModelFile(context: Context): File =
        File(visionDir(context), "qi_vision_mini_v2_b3_9.tdb3v")

    @Synchronized
    private fun ensureLibraryLoaded(): Boolean {
        if (nativeLoaded) return true
        return try {
            System.loadLibrary("qi_b3_vision")
            nativeLoaded = true
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    @Synchronized
    fun enable(tdb3vModelPath: String, tdb3vaePath: String? = null, tdb3tQwenPath: String? = null): Boolean {
        if (!File(tdb3vModelPath).exists()) return false
        if (!ensureLibraryLoaded()) return false
        ditPath = tdb3vModelPath
        vaePath = tdb3vaePath?.takeIf { File(it).exists() }
        qwen3Path = tdb3tQwenPath?.takeIf { File(it).exists() }
        isEnabled = true
        return true
    }

    @Synchronized
    fun ensureEnabledFromPrefs(context: Context): Boolean {
        if (!QiPrefs.isVisionEnabled(context)) {
            isEnabled = false
            return false
        }
        val path = QiPrefs.getVisionDitPath(context)?.takeIf { File(it).exists() }
            ?: defaultMiniModelFile(context).takeIf { it.exists() }?.absolutePath
            ?: return false
        val vae = QiPrefs.getVisionVaePath(context)?.takeIf { File(it).exists() }
        val qwen3 = QiPrefs.getVisionQwen3Path(context)?.takeIf { File(it).exists() }
        return enable(path, vae, qwen3)
    }

    @Synchronized
    fun disable() {
        isEnabled = false
        qwen3Path = null
        ditPath = null
        vaePath = null
        if (nativeLoaded) nativeFlushBuffers()
    }

    fun flushBuffers() {
        if (nativeLoaded) nativeFlushBuffers()
    }

    fun backendInfo(): String = if (nativeLoaded) nativeBackendInfo() else "Desligado (0 B RAM)"

    fun detectIntent(prompt: String): Int {
        if (!isEnabled || !nativeLoaded) return INTENT_NONE
        return nativeDetectIntent(prompt)
    }

    fun extractCleanPrompt(prompt: String): String {
        if (!isEnabled || !nativeLoaded) return prompt
        return nativeExtractPrompt(prompt)
    }

    fun cancel() {
        if (nativeLoaded) nativeCancel()
    }

    interface ConvertProgressCallback {
        fun onConvertProgress(percent: Int, stage: String)
    }

    fun isFullFlux2Ready(): Boolean = (isEnabled && ditPath != null && vaePath != null && qwen3Path != null)

    fun createPresetOnDevice(
        dstPath: String,
        preset: String = "mini",
        compactB39: Boolean = true,
        seed: Long = 42L
    ): Boolean {
        if (!ensureLibraryLoaded()) return false
        return nativeCreatePreset(dstPath, preset, compactB39, seed) == 0
    }

    fun convertSafetensorsOnDevice(
        srcSafetensors: String,
        dstTdb3v: String,
        compactB39: Boolean = true
    ): Int {
        if (!ensureLibraryLoaded()) return -1
        return nativeConvertSafetensors(srcSafetensors, dstTdb3v, compactB39)
    }

    fun convertSafetensorsWithProgress(
        srcSafetensors: String,
        dstTdb3v: String,
        compactB39: Boolean = true,
        progress: ConvertProgressCallback? = null
    ): String {
        if (!ensureLibraryLoaded()) return "ERR(-1): libqi_b3_vision.so indisponível"
        return nativeConvertSafetensorsWithProgress(srcSafetensors, dstTdb3v, compactB39, progress)
    }

    fun convertVaeOnDevice(srcSafetensors: String, dstTdb3vae: String): Int {
        if (!ensureLibraryLoaded()) return -1
        return nativeConvertVaeSafetensors(srcSafetensors, dstTdb3vae)
    }

    fun convertQwen3ShardsWithProgress(
        shardPaths: Array<String>,
        tokenizerJsonPath: String?,
        dstTdb3t: String,
        compactB39: Boolean = true,
        progress: ConvertProgressCallback? = null
    ): String {
        if (!ensureLibraryLoaded()) return "ERR(-1): libqi_b3_vision.so indisponível"
        return nativeConvertQwen3Shards(shardPaths, tokenizerJsonPath, dstTdb3t, compactB39, progress)
    }

    fun generate(
        prompt: String,
        outputPath: String,
        width: Int = 256,
        height: Int = 256,
        steps: Int = 4,
        frames: Int = 1,
        threads: Int = 0,
        seed: Long = System.currentTimeMillis(),
        flashStream: Boolean = true,
        progress: ProgressCallback? = null
    ): Result {
        val dit = ditPath
        if (!isEnabled || !nativeLoaded || dit == null) {
            return Result(false, outputPath, 0.0, 0.0, 0.0, 0.0, "Módulo Base-3 Vision desligado ou sem .tdb3v.")
        }
        val clean = nativeExtractPrompt(prompt).ifBlank { prompt }
        val raw = nativeGenerate3Stage(
            qwen3Path, dit, vaePath, clean, outputPath,
            width, height, steps, frames, threads, seed, flashStream, progress
        )
        val parts = raw.split("|")
        return if (parts.isNotEmpty() && parts[0] == "0" && parts.size >= 4) {
            Result(
                ok = true,
                outputPath = outputPath,
                totalMs = parts[1].toDoubleOrNull() ?: 0.0,
                denoiseMs = parts[2].toDoubleOrNull() ?: 0.0,
                vaeMs = parts[3].toDoubleOrNull() ?: 0.0,
                textEncMs = parts.getOrNull(4)?.toDoubleOrNull() ?: 0.0
            )
        } else {
            Result(false, outputPath, 0.0, 0.0, 0.0, 0.0, raw)
        }
    }

    /**
     * Salva o PNG gerado direto na Galeria do Android (`Pictures/QI-Vision`)
     * sem pedir permissão legada em Android 10+ (MediaStore scoped storage!).
     */
    fun saveImageToGallery(context: Context, sourcePng: File, displayName: String): String? {
        if (!sourcePng.exists()) return null
        val safeName = if (displayName.endsWith(".png", ignoreCase = true)) displayName else "$displayName.png"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, safeName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/QI-Vision")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = context.applicationContext.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: return null
                resolver.openOutputStream(uri)?.use { out ->
                    FileInputStream(sourcePng).use { inp -> inp.copyTo(out) }
                } ?: return null
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                "Pictures/QI-Vision/$safeName"
            } else {
                @Suppress("DEPRECATION")
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                    "QI-Vision"
                ).apply { mkdirs() }
                val dst = File(dir, safeName)
                FileInputStream(sourcePng).use { inp ->
                    FileOutputStream(dst).use { out -> inp.copyTo(out) }
                }
                dst.absolutePath
            }
        } catch (_: Exception) {
            null
        }
    }

    @JvmStatic private external fun nativeBackendInfo(): String
    @JvmStatic private external fun nativeDetectIntent(prompt: String): Int
    @JvmStatic private external fun nativeExtractPrompt(prompt: String): String
    @JvmStatic private external fun nativeCancel()
    @JvmStatic private external fun nativeFlushBuffers()
    @JvmStatic private external fun nativeGenerate3Stage(
        qwenPath: String?, ditPath: String, vaePath: String?, prompt: String, outPath: String,
        width: Int, height: Int, steps: Int, nFrames: Int, nThreads: Int,
        seed: Long, flashStream: Boolean, progressCb: ProgressCallback?
    ): String
    @JvmStatic private external fun nativeGenerateOneShot(
        ditPath: String, vaePath: String?, prompt: String, outPath: String,
        width: Int, height: Int, steps: Int, nFrames: Int, nThreads: Int,
        seed: Long, flashStream: Boolean, progressCb: ProgressCallback?
    ): String
    @JvmStatic private external fun nativeConvertSafetensors(
        srcPath: String, dstPath: String, compactB39: Boolean
    ): Int
    @JvmStatic private external fun nativeConvertSafetensorsWithProgress(
        srcPath: String, dstPath: String, compactB39: Boolean, progressCb: ConvertProgressCallback?
    ): String
    @JvmStatic private external fun nativeConvertVaeSafetensors(
        srcPath: String, dstPath: String
    ): Int
    @JvmStatic private external fun nativeConvertQwen3Shards(
        shardPaths: Array<String>, tokenizerJsonPath: String?, dstPath: String,
        compactB39: Boolean, progressCb: ConvertProgressCallback?
    ): String
    @JvmStatic private external fun nativeCreatePreset(
        dstPath: String, preset: String, compactB39: Boolean, seed: Long
    ): Int
}
