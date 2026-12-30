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
        prefs(context).getString(KEY_SELECTED_MODEL_ID, "loyal-6gb") ?: "loyal-6gb"

    fun setSelectedModelId(context: Context, modelId: String) {
        prefs(context).edit().putString(KEY_SELECTED_MODEL_ID, modelId).apply()
    }
}
