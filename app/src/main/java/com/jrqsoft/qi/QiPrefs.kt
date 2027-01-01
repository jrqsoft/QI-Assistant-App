package com.jrqsoft.qi

import android.content.Context
import android.content.SharedPreferences

object QiPrefs {
    private const val PREFS_NAME = "qi_assistant_prefs"
    private const val KEY_TTS_ENABLED = "tts_enabled"
    private const val KEY_LOYAL_ENABLED = "loyal_enabled"
    private const val KEY_LOYAL_URL = "loyal_url"
    private const val KEY_AUTO_START = "auto_start_boot"
    private const val KEY_STARTER_SEEDED = "starter_seeded_v2"
    private const val KEY_KIDS_MODE = "kids_mode_enabled"
    private const val KEY_KIDS_PIN_HASH = "kids_pin_hash"
    private const val KEY_SELECTED_MODEL_ID = "selected_model_id"
    private const val KEY_RAM_CEILING_MB = "ram_ceiling_mb"
    private const val KEY_FLASH_BRIDGE_ENABLED = "flash_bridge_enabled"
    private const val KEY_VISION_ENABLED = "vision_base3_enabled"
    private const val KEY_VISION_DIT_PATH = "vision_base3_dit_path"
    private const val KEY_VISION_VAE_PATH = "vision_base3_vae_path"
    private const val KEY_VISION_QWEN3_PATH = "vision_base3_qwen3_path"

    /** 0 = Auto (1/8 RAM, anti-LMK); -1 = Livre (OS mmap sem eviction); >0 = teto manual em MiB */
    const val RAM_CEILING_AUTO = 0
    const val RAM_CEILING_UNLIMITED = -1

    private fun prefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun isTtsEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_TTS_ENABLED, true)

    fun setTtsEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_TTS_ENABLED, enabled).apply()
    }

    fun isLoyalEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_LOYAL_ENABLED, false)

    fun setLoyalEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_LOYAL_ENABLED, enabled).apply()
    }

    fun getLoyalUrl(context: Context): String =
        prefs(context).getString(KEY_LOYAL_URL, QiModelManager.LOCAL_SERVER_URL)
            ?: QiModelManager.LOCAL_SERVER_URL

    fun setLoyalUrl(context: Context, url: String) {
        prefs(context).edit()
            .putString(KEY_LOYAL_URL, url.trim().ifEmpty { QiModelManager.LOCAL_SERVER_URL })
            .apply()
    }

    fun isAutoStartOnBoot(context: Context): Boolean =
        prefs(context).getBoolean(KEY_AUTO_START, false)

    fun setAutoStartOnBoot(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_AUTO_START, enabled).apply()
    }

    fun isStarterSeeded(context: Context): Boolean =
        prefs(context).getBoolean(KEY_STARTER_SEEDED, false)

    fun markStarterSeeded(context: Context) {
        prefs(context).edit().putBoolean(KEY_STARTER_SEEDED, true).apply()
    }

    fun isKidsModeEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_KIDS_MODE, false)

    fun setKidsModeEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_KIDS_MODE, enabled).apply()
    }

    fun hasKidsPin(context: Context): Boolean =
        !prefs(context).getString(KEY_KIDS_PIN_HASH, null).isNullOrBlank()

    fun setKidsPin(context: Context, pin: String) {
        prefs(context).edit().putString(KEY_KIDS_PIN_HASH, QiSafety.hashPin(pin)).apply()
    }

    fun verifyKidsPin(context: Context, pin: String): Boolean {
        val stored = prefs(context).getString(KEY_KIDS_PIN_HASH, null) ?: return false
        return stored == QiSafety.hashPin(pin)
    }

    fun getSelectedModelId(context: Context): String =
        prefs(context).getString(KEY_SELECTED_MODEL_ID, "qwen2.5-1.5b") ?: "qwen2.5-1.5b"

    fun setSelectedModelId(context: Context, modelId: String) {
        prefs(context).edit().putString(KEY_SELECTED_MODEL_ID, modelId).apply()
    }

    fun getRamCeilingMb(context: Context): Int =
        prefs(context).getInt(KEY_RAM_CEILING_MB, RAM_CEILING_AUTO)

    fun setRamCeilingMb(context: Context, mb: Int) {
        prefs(context).edit().putInt(KEY_RAM_CEILING_MB, mb).apply()
    }

    fun formatRamCeilingLabel(mb: Int): String = when {
        mb == RAM_CEILING_AUTO -> "Auto (1/8 RAM · Anti-LMK)"
        mb == RAM_CEILING_UNLIMITED -> "Livre (OS mmap · Sem teto)"
        mb >= 1024 && mb % 1024 == 0 -> "${mb / 1024} GB (${mb} MiB · Anti-LMK)"
        mb >= 1024 -> String.format("%.1f GB (%d MiB · Anti-LMK)", mb / 1024.0, mb)
        else -> "$mb MiB · Anti-LMK"
    }

    fun isFlashBridgeEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_FLASH_BRIDGE_ENABLED, true)

    fun setFlashBridgeEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_FLASH_BRIDGE_ENABLED, enabled).apply()
    }

    fun isVisionEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_VISION_ENABLED, false)

    fun setVisionEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_VISION_ENABLED, enabled).apply()
    }

    fun getVisionDitPath(context: Context): String? =
        prefs(context).getString(KEY_VISION_DIT_PATH, null)

    fun setVisionDitPath(context: Context, path: String?) {
        prefs(context).edit().putString(KEY_VISION_DIT_PATH, path).apply()
    }

    fun getVisionVaePath(context: Context): String? =
        prefs(context).getString(KEY_VISION_VAE_PATH, null)

    fun setVisionVaePath(context: Context, path: String?) {
        prefs(context).edit().putString(KEY_VISION_VAE_PATH, path).apply()
    }

    fun getVisionQwen3Path(context: Context): String? =
        prefs(context).getString(KEY_VISION_QWEN3_PATH, null)

    fun setVisionQwen3Path(context: Context, path: String?) {
        prefs(context).edit().putString(KEY_VISION_QWEN3_PATH, path).apply()
    }
}
