package com.jrqsoft.qi

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.format.Formatter
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

/**
 * Tela inicial do QI Assistant App:
 *  - Configura permissões (Sobreposição, Microfone, Notificações) com 1 toque
 *  - Exibe a barra "Tamanho do QI" em tempo real (lições no Flash, bytes < 4 GiB, VmRSS real, teto 1/8 RAM)
 *  - Ativa/desativa o botão flutuante sobre a tela do Android
 *  - Permite configurar TTS QIAU, inicialização automática e endpoint local Loyal 6GB
 */
class MainActivity : AppCompatActivity(), QiEngine.Listener {

    private lateinit var engine: QiEngine

    private lateinit var tvLessonsCount: TextView
    private lateinit var tvFlashBytes: TextView
    private lateinit var tvRamMetrics: TextView
    private lateinit var pbQiSize: ProgressBar

    private lateinit var tvOverlayStatus: TextView
    private lateinit var tvMicStatus: TextView
    private lateinit var btnGrantOverlay: Button
    private lateinit var btnGrantMic: Button
    private lateinit var btnToggleBubble: Button

    private lateinit var switchTts: Switch
    private lateinit var switchLoyal: Switch
    private lateinit var switchAutoBoot: Switch
    private lateinit var etLoyalUrl: EditText
    private lateinit var btnSaveLoyalUrl: Button

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            refreshPermissionsUi()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = QiEngine.getInstance(this)
        engine.addListener(this)
        engine.ensureInitialized()

        bindViews()
        setupListeners()
        refreshPermissionsUi()
        refreshBubbleButtonUi()
        engine.refreshStatus()
    }

    override fun onResume() {
        super.onResume()
        refreshPermissionsUi()
        refreshBubbleButtonUi()
        engine.refreshStatus()
    }

    override fun onDestroy() {
        engine.removeListener(this)
        super.onDestroy()
    }

    private fun bindViews() {
        tvLessonsCount = findViewById(R.id.tv_lessons_count)
        tvFlashBytes = findViewById(R.id.tv_flash_bytes)
        tvRamMetrics = findViewById(R.id.tv_ram_metrics)
        pbQiSize = findViewById(R.id.pb_qi_size)

        tvOverlayStatus = findViewById(R.id.tv_overlay_status)
        tvMicStatus = findViewById(R.id.tv_mic_status)
        btnGrantOverlay = findViewById(R.id.btn_grant_overlay)
        btnGrantMic = findViewById(R.id.btn_grant_mic)
        btnToggleBubble = findViewById(R.id.btn_toggle_bubble)

        switchTts = findViewById(R.id.switch_tts)
        switchLoyal = findViewById(R.id.switch_loyal)
        switchAutoBoot = findViewById(R.id.switch_auto_boot)
        etLoyalUrl = findViewById(R.id.et_loyal_url)
        btnSaveLoyalUrl = findViewById(R.id.btn_save_loyal_url)

        switchTts.isChecked = QiPrefs.isTtsEnabled(this)
        switchLoyal.isChecked = QiPrefs.isLoyalEnabled(this)
        switchAutoBoot.isChecked = QiPrefs.isAutoStartOnBoot(this)
        etLoyalUrl.setText(QiPrefs.getLoyalUrl(this))
    }

    private fun setupListeners() {
        btnGrantOverlay.setOnClickListener {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
        }

        btnGrantMic.setOnClickListener {
            val needed = mutableListOf<String>()
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED
            ) {
                needed.add(Manifest.permission.RECORD_AUDIO)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                needed.add(Manifest.permission.POST_NOTIFICATIONS)
            }
            if (needed.isNotEmpty()) {
                permissionLauncher.launch(needed.toTypedArray())
            } else {
                Toast.makeText(this, R.string.toast_perms_ok, Toast.LENGTH_SHORT).show()
            }
        }

        btnToggleBubble.setOnClickListener {
            if (QiOverlayService.isRunning) {
                QiOverlayService.stop(this)
                btnToggleBubble.postDelayed({ refreshBubbleButtonUi() }, 250L)
            } else {
                if (!Settings.canDrawOverlays(this)) {
                    Toast.makeText(this, R.string.toast_need_overlay, Toast.LENGTH_LONG).show()
                    btnGrantOverlay.performClick()
                    return@setOnClickListener
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                    ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                    != PackageManager.PERMISSION_GRANTED
                ) {
                    permissionLauncher.launch(
                        arrayOf(
                            Manifest.permission.POST_NOTIFICATIONS,
                            Manifest.permission.RECORD_AUDIO
                        )
                    )
                }
                QiOverlayService.start(this)
                Toast.makeText(this, R.string.toast_bubble_started, Toast.LENGTH_SHORT).show()
                btnToggleBubble.postDelayed({ refreshBubbleButtonUi() }, 300L)
            }
        }

        switchTts.setOnCheckedChangeListener { _, checked ->
            QiPrefs.setTtsEnabled(this, checked)
            if (!checked) engine.stopSpeaking()
        }

        switchLoyal.setOnCheckedChangeListener { _, checked ->
            QiPrefs.setLoyalEnabled(this, checked)
        }

        switchAutoBoot.setOnCheckedChangeListener { _, checked ->
            QiPrefs.setAutoStartOnBoot(this, checked)
        }

        btnSaveLoyalUrl.setOnClickListener {
            val url = etLoyalUrl.text?.toString()?.trim().orEmpty()
            QiPrefs.setLoyalUrl(this, url)
            Toast.makeText(this, R.string.toast_url_saved, Toast.LENGTH_SHORT).show()
        }
    }

    private fun refreshPermissionsUi() {
        val overlayOk = Settings.canDrawOverlays(this)
        val micOk = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

        tvOverlayStatus.text = if (overlayOk) "✅ Sobreposição ativa" else "⚠️ Falta liberar sobreposição"
        tvOverlayStatus.setTextColor(
            ContextCompat.getColor(this, if (overlayOk) R.color.qi_emerald else R.color.qi_amber)
        )
        btnGrantOverlay.isEnabled = !overlayOk

        tvMicStatus.text = if (micOk) "✅ Microfone liberado (Voz em tempo real)" else "⚠️ Libere o microfone para falar com o QI"
        tvMicStatus.setTextColor(
            ContextCompat.getColor(this, if (micOk) R.color.qi_emerald else R.color.qi_amber)
        )
        btnGrantMic.isEnabled = !micOk
    }

    private fun refreshBubbleButtonUi() {
        if (QiOverlayService.isRunning) {
            btnToggleBubble.text = getString(R.string.btn_stop_bubble)
            btnToggleBubble.setBackgroundResource(R.drawable.bg_btn_danger)
        } else {
            btnToggleBubble.text = getString(R.string.btn_start_bubble)
            btnToggleBubble.setBackgroundResource(R.drawable.bg_btn_primary)
        }
    }

    override fun onStatusChanged(status: QiStatus) {
        tvLessonsCount.text = getString(R.string.main_lessons_fmt, status.committedRecords, status.segmentCount)
        val used = Formatter.formatShortFileSize(this, status.activeSegBytes)
        val cap = Formatter.formatShortFileSize(this, status.rolloverLimitBytes)
        tvFlashBytes.text = getString(R.string.main_flash_fmt, used, cap)

        val rssMb = status.vmRssKb / 1024.0
        tvRamMetrics.text = getString(
            R.string.main_ram_fmt,
            rssMb,
            status.budgetMb,
            status.lmkHalvings
        )
        pbQiSize.progress = status.fillPercent.coerceAtLeast(if (status.committedRecords > 0) 3 else 0)
    }
}
