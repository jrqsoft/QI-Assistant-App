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

    private fun prefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun isTtsEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_TTS_ENABLED, true)

    fun setTtsEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_TTS_ENABLED, enabled).apply()
    }

    fun isLoyalEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_LOYAL_ENABLED, true)

    fun setLoyalEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_LOYAL_ENABLED, enabled).apply()
    }

    fun getLoyalUrl(context: Context): String =
        prefs(context).getString(KEY_LOYAL_URL, "http://127.0.0.1:8080") ?: "http://127.0.0.1:8080"

    fun setLoyalUrl(context: Context, url: String) {
        prefs(context).edit().putString(KEY_LOYAL_URL, url.trim().ifEmpty { "http://127.0.0.1:8080" }).apply()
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
}
