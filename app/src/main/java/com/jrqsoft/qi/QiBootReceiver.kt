package com.jrqsoft.qi

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.provider.Settings

class QiBootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action == Intent.ACTION_BOOT_COMPLETED &&
            QiPrefs.isAutoStartOnBoot(context) &&
            Settings.canDrawOverlays(context)
        ) {
            QiOverlayService.start(context)
        }
    }
}
