package com.jrqsoft.qi

import android.Manifest
import android.app.ActivityManager
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.InputType
import android.text.format.Formatter
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream

/**
 * Dashboard principal do QI Assistant App v0.2.5:
 *  - Botão flutuante sobre qualquer app
 *  - Barra "Tamanho do QI" em tempo real + Exportar JSON / Backup .tdbl / Importar JSON
 *  - Motor Neural Local: catálogo GitHub, download GGUF, Teto de RAM ajustável, Carregar / Trocar / Descarregar
 *  - Ponte Duas Cabeças: injeta memória do Flash (.tdbl) + histórico recente na Cabeça Pensante
 *  - Cérebros Certificados (QI-Certification) + Modo Infantil / Família com PIN
 */
class MainActivity : AppCompatActivity(), QiEngine.Listener, QiModelManager.Listener, QiVisionManager.Listener {

    private lateinit var engine: QiEngine
    private lateinit var modelManager: QiModelManager
    private lateinit var visionManager: QiVisionManager

    // Flash / RAM metrics + Export/Import
    private lateinit var tvLessonsCount: TextView
    private lateinit var tvFlashBytes: TextView
    private lateinit var tvRamMetrics: TextView
    private lateinit var pbQiSize: ProgressBar
    private lateinit var btnExportJson: Button
    private lateinit var btnExportTdbl: Button
    private lateinit var btnImportJson: Button

    // Neural model loader / unloader + adjustable RAM ceiling
    private lateinit var tvModelRuntimeStatus: TextView
    private lateinit var btnFetchModels: Button
    private lateinit var modelsListContainer: LinearLayout
    private lateinit var tvModelDesc: TextView
    private lateinit var pbModelDownload: ProgressBar
    private lateinit var tvModelDownloadInfo: TextView
    private lateinit var tvRamCeilingValue: TextView
    private lateinit var tvDeviceRamInfo: TextView
    private lateinit var sbRamCeiling: SeekBar
    private lateinit var btnRamAuto: Button
    private lateinit var btnRam2g: Button
    private lateinit var btnRam3g: Button
    private lateinit var btnRam4g: Button
    private lateinit var btnRamFree: Button
    private lateinit var btnDownloadOrDeleteModel: Button
    private lateinit var btnLoadUnloadModel: Button

    // Certified brain packs
    private lateinit var tvCertsStatus: TextView
    private lateinit var btnFetchCerts: Button
    private lateinit var certPacksContainer: LinearLayout

    // Kids mode PIN
    private lateinit var tvKidsStatus: TextView
    private lateinit var btnToggleKidsMode: Button

    // Permissions & general settings
    private lateinit var tvOverlayStatus: TextView
    private lateinit var tvMicStatus: TextView
    private lateinit var btnGrantOverlay: Button
    private lateinit var btnGrantMic: Button
    private lateinit var btnToggleBubble: Button

    private lateinit var switchTts: Switch
    private lateinit var switchFlashBridge: Switch
    private lateinit var switchLoyal: Switch
    private lateinit var switchAutoBoot: Switch
    private lateinit var etLoyalUrl: EditText
    private lateinit var btnSaveLoyalUrl: Button

    // Optional Base-3 Vision module card
    private lateinit var switchVisionEnabled: Switch
    private lateinit var tvVisionStatus: TextView
    private lateinit var btnVisionAutoInstall: Button
    private lateinit var pbVisionSetup: ProgressBar
    private lateinit var tvVisionSetupInfo: TextView
    private lateinit var btnVisionCreateMini: Button
    private lateinit var btnVisionImport: Button
    private lateinit var btnVisionDelete: Button

    private var currentModels: List<QiModelSpec> = emptyList()
    private var selectedModel: QiModelSpec? = null
    private var isDownloadingNow: Boolean = false

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            refreshPermissionsUi()
        }

    private val importVisionLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri == null) return@registerForActivityResult
            importVisionFileFromUri(uri)
        }

    private val importJsonLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri == null) return@registerForActivityResult
            try {
                val jsonText = contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }
                if (jsonText.isNullOrBlank()) {
                    Toast.makeText(this, "Arquivo JSON vazio.", Toast.LENGTH_SHORT).show()
                    return@registerForActivityResult
                }
                Toast.makeText(this, "Importando lições pro Flash O(1)...", Toast.LENGTH_SHORT).show()
                QiCertSync.importLocalJsonIntoFlash(this, jsonText) { count, err ->
                    if (err != null) {
                        Toast.makeText(this, "Erro ao importar: $err", Toast.LENGTH_LONG).show()
                    } else {
                        Toast.makeText(this, "⚡ $count lições importadas no Cofre Flash!", Toast.LENGTH_LONG).show()
                    }
                }
            } catch (e: Exception) {
                Toast.makeText(this, "Falha ao abrir arquivo: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = QiEngine.getInstance(this)
        modelManager = QiModelManager.getInstance(this)
        visionManager = QiVisionManager.getInstance(this)

        engine.addListener(this)
        modelManager.addListener(this)
        visionManager.addListener(this)
        engine.ensureInitialized()

        bindViews()
        try {
            val vName = packageManager.getPackageInfo(packageName, 0).versionName ?: ""
            if (vName.isNotBlank()) {
                findViewById<TextView>(R.id.tv_app_subtitle)?.text =
                    "v$vName · Simulador ARM64/x86 + Motor C + Base-3 (0 MUL)"
            }
        } catch (_: Exception) { }
        setupListeners()
        populateModelList(modelManager.catalog)
        refreshAllUi()

        // Busca silenciosamente os catálogos atualizados no repositório (LLM + Vision)
        modelManager.fetchCatalogFromRepo()
        visionManager.fetchCatalogFromRepo()
        fetchCertifiedPacks(silent = true)
    }

    override fun onResume() {
        super.onResume()
        refreshAllUi()
        refreshVisionUi()
        engine.refreshStatus()
    }

    override fun onDestroy() {
        engine.removeListener(this)
        modelManager.removeListener(this)
        visionManager.removeListener(this)
        super.onDestroy()
    }

    private fun bindViews() {
        tvLessonsCount = findViewById(R.id.tv_lessons_count)
        tvFlashBytes = findViewById(R.id.tv_flash_bytes)
        tvRamMetrics = findViewById(R.id.tv_ram_metrics)
        pbQiSize = findViewById(R.id.pb_qi_size)
        btnExportJson = findViewById(R.id.btn_export_json)
        btnExportTdbl = findViewById(R.id.btn_export_tdbl)
        btnImportJson = findViewById(R.id.btn_import_json)

        tvModelRuntimeStatus = findViewById(R.id.tv_model_runtime_status)
        btnFetchModels = findViewById(R.id.btn_fetch_models)
        modelsListContainer = findViewById(R.id.models_list_container)
        tvModelDesc = findViewById(R.id.tv_model_desc)
        pbModelDownload = findViewById(R.id.pb_model_download)
        tvModelDownloadInfo = findViewById(R.id.tv_model_download_info)
        tvRamCeilingValue = findViewById(R.id.tv_ram_ceiling_value)
        tvDeviceRamInfo = findViewById(R.id.tv_device_ram_info)
        sbRamCeiling = findViewById(R.id.sb_ram_ceiling)
        btnRamAuto = findViewById(R.id.btn_ram_auto)
        btnRam2g = findViewById(R.id.btn_ram_2g)
        btnRam3g = findViewById(R.id.btn_ram_3g)
        btnRam4g = findViewById(R.id.btn_ram_4g)
        btnRamFree = findViewById(R.id.btn_ram_free)
        btnDownloadOrDeleteModel = findViewById(R.id.btn_download_or_delete_model)
        btnLoadUnloadModel = findViewById(R.id.btn_load_unload_model)

        tvCertsStatus = findViewById(R.id.tv_certs_status)
        btnFetchCerts = findViewById(R.id.btn_fetch_certs)
        certPacksContainer = findViewById(R.id.cert_packs_container)

        tvKidsStatus = findViewById(R.id.tv_kids_status)
        btnToggleKidsMode = findViewById(R.id.btn_toggle_kids_mode)

        tvOverlayStatus = findViewById(R.id.tv_overlay_status)
        tvMicStatus = findViewById(R.id.tv_mic_status)
        btnGrantOverlay = findViewById(R.id.btn_grant_overlay)
        btnGrantMic = findViewById(R.id.btn_grant_mic)
        btnToggleBubble = findViewById(R.id.btn_toggle_bubble)

        switchTts = findViewById(R.id.switch_tts)
        switchFlashBridge = findViewById(R.id.switch_flash_bridge)
        switchLoyal = findViewById(R.id.switch_loyal)
        switchAutoBoot = findViewById(R.id.switch_auto_boot)
        etLoyalUrl = findViewById(R.id.et_loyal_url)
        btnSaveLoyalUrl = findViewById(R.id.btn_save_loyal_url)

        switchTts.isChecked = QiPrefs.isTtsEnabled(this)
        switchFlashBridge.isChecked = QiPrefs.isFlashBridgeEnabled(this)
        switchLoyal.isChecked = QiPrefs.isLoyalEnabled(this)
        switchAutoBoot.isChecked = QiPrefs.isAutoStartOnBoot(this)
        etLoyalUrl.setText(QiPrefs.getLoyalUrl(this))
        sbRamCeiling.progress = ramMbToSeekProgress(QiPrefs.getRamCeilingMb(this))

        switchVisionEnabled = findViewById(R.id.switch_vision_enabled)
        tvVisionStatus = findViewById(R.id.tv_vision_status)
        btnVisionAutoInstall = findViewById(R.id.btn_vision_auto_install)
        pbVisionSetup = findViewById(R.id.pb_vision_setup)
        tvVisionSetupInfo = findViewById(R.id.tv_vision_setup_info)
        btnVisionCreateMini = findViewById(R.id.btn_vision_create_mini)
        btnVisionImport = findViewById(R.id.btn_vision_import)
        btnVisionDelete = findViewById(R.id.btn_vision_delete)
        switchVisionEnabled.isChecked = QiPrefs.isVisionEnabled(this)
        refreshVisionUi()
    }

    private fun setupListeners() {
        btnExportJson.setOnClickListener { promptExportJson() }

        btnExportTdbl.setOnClickListener {
            Toast.makeText(this, "Empacotando backup binário .tdbl...", Toast.LENGTH_SHORT).show()
            QiCertSync.exportVaultBinaryZip(this) { file, fileCount, err ->
                if (err != null || file == null) {
                    Toast.makeText(this, err ?: "Erro ao exportar .tdbl", Toast.LENGTH_LONG).show()
                } else {
                    Toast.makeText(this, "📦 Backup .tdbl pronto ($fileCount arquivos)!", Toast.LENGTH_SHORT).show()
                    shareExportedFile(file, "application/zip", "Backup do Cofre Flash QI (.tdbl)")
                }
            }
        }

        btnImportJson.setOnClickListener {
            importJsonLauncher.launch(arrayOf("application/json", "text/plain", "*/*"))
        }

        btnFetchModels.setOnClickListener {
            tvModelRuntimeStatus.text = "🔄 Consultando models/manifest.json no GitHub..."
            modelManager.fetchCatalogFromRepo { models, fromNet ->
                Toast.makeText(
                    this,
                    if (fromNet) "Catálogo atualizado (${models.size} modelos)!"
                    else "Usando catálogo offline (${models.size} modelos).",
                    Toast.LENGTH_SHORT
                ).show()
                populateModelList(models)
            }
        }

        btnDownloadOrDeleteModel.setOnClickListener {
            val spec = selectedModel ?: return@setOnClickListener
            if (isDownloadingNow) {
                modelManager.cancelDownload()
                return@setOnClickListener
            }
            if (modelManager.isDownloaded(spec)) {
                AlertDialog.Builder(this)
                    .setTitle("Apagar modelo local?")
                    .setMessage("Deseja apagar ${spec.name} do armazenamento do celular para liberar espaço?")
                    .setPositiveButton("Apagar") { _, _ ->
                        modelManager.deleteModelFile(spec)
                        Toast.makeText(this, "Modelo removido.", Toast.LENGTH_SHORT).show()
                        renderModelCards()
                        refreshModelControlsUi()
                    }
                    .setNegativeButton("Cancelar", null)
                    .show()
            } else {
                isDownloadingNow = true
                pbModelDownload.visibility = View.VISIBLE
                pbModelDownload.progress = 0
                tvModelDownloadInfo.visibility = View.VISIBLE
                tvModelDownloadInfo.text = "Iniciando download de ${spec.filename}..."
                btnDownloadOrDeleteModel.text = getString(R.string.btn_cancel_download)
                modelManager.startDownload(spec)
            }
        }

        sbRamCeiling.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val mb = seekProgressToRamMb(progress)
                if (fromUser) {
                    QiPrefs.setRamCeilingMb(this@MainActivity, mb)
                }
                refreshRamCeilingUi()
                refreshModelControlsUi()
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        btnRamAuto.setOnClickListener { applyRamPreset(QiPrefs.RAM_CEILING_AUTO) }
        btnRam2g.setOnClickListener { applyRamPreset(2048) }
        btnRam3g.setOnClickListener { applyRamPreset(3072) }
        btnRam4g.setOnClickListener { applyRamPreset(4096) }
        btnRamFree.setOnClickListener { applyRamPreset(QiPrefs.RAM_CEILING_UNLIMITED) }

        btnLoadUnloadModel.setOnClickListener {
            val spec = selectedModel ?: return@setOnClickListener
            val isRunning = (modelManager.runtimeState == ModelRuntimeState.LOADED ||
                modelManager.runtimeState == ModelRuntimeState.LOADING)
            val isSameModel = (modelManager.activeModel?.id == spec.id)
            val ceilingChanged = isRunning && isSameModel &&
                (modelManager.activeRamCeilingMb != null) &&
                (modelManager.activeRamCeilingMb != QiPrefs.getRamCeilingMb(this))

            if (isRunning && isSameModel && !ceilingChanged) {
                modelManager.unloadModel()
                Toast.makeText(this, "Descarregando modelo... voltando 100% ao Flash O(1) QI.", Toast.LENGTH_SHORT).show()
            } else {
                if (QiPrefs.isKidsModeEnabled(this)) {
                    Toast.makeText(
                        this,
                        "Desative o Modo Infantil (com PIN) para carregar um modelo generativo.",
                        Toast.LENGTH_LONG
                    ).show()
                    return@setOnClickListener
                }
                if (!modelManager.isDownloaded(spec)) {
                    Toast.makeText(this, "Baixe o modelo ${spec.name} primeiro!", Toast.LENGTH_SHORT).show()
                    return@setOnClickListener
                }
                modelManager.loadModel(spec)
            }
        }

        btnFetchCerts.setOnClickListener {
            fetchCertifiedPacks(silent = false)
        }

        btnToggleKidsMode.setOnClickListener {
            handleKidsModeToggle()
        }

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

        switchFlashBridge.setOnCheckedChangeListener { _, checked ->
            QiPrefs.setFlashBridgeEnabled(this, checked)
            Toast.makeText(
                this,
                if (checked) "⚡+🧠 Ponte Duas Cabeças ativada!" else "Ponte desativada (modelo pensa isolado).",
                Toast.LENGTH_SHORT
            ).show()
        }

        switchLoyal.setOnCheckedChangeListener { _, checked ->
            if (checked && QiPrefs.isKidsModeEnabled(this)) {
                switchLoyal.isChecked = false
                Toast.makeText(this, "Modo Infantil bloqueia servidores generativos.", Toast.LENGTH_SHORT).show()
                return@setOnCheckedChangeListener
            }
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

        switchVisionEnabled.setOnCheckedChangeListener { _, checked ->
            if (checked && QiPrefs.isKidsModeEnabled(this)) {
                switchVisionEnabled.isChecked = false
                Toast.makeText(this, "Modo Infantil bloqueia geração de imagem.", Toast.LENGTH_SHORT).show()
                return@setOnCheckedChangeListener
            }
            QiPrefs.setVisionEnabled(this, checked)
            if (checked) {
                val ok = QiVisionModule.ensureEnabledFromPrefs(this)
                if (!ok) {
                    Toast.makeText(
                        this,
                        "Módulo ativado! Clique em \"Criar Mini Base-3\" ou \"Importar .tdb3v\" abaixo.",
                        Toast.LENGTH_LONG
                    ).show()
                } else {
                    Toast.makeText(this, "📸 Base-3 Vision pronto no chat da QIzinha!", Toast.LENGTH_SHORT).show()
                }
            } else {
                QiVisionModule.disable()
            }
            refreshVisionUi()
        }

        btnVisionAutoInstall.setOnClickListener {
            val spec = visionManager.catalog.firstOrNull() ?: return@setOnClickListener
            if (visionManager.isRunning()) {
                visionManager.cancelSetup()
                Toast.makeText(this, "Pausando download/conversão... progresso salvo no Flash.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (visionManager.isFullyInstalled(spec)) {
                QiPrefs.setVisionVaePath(this, visionManager.vaeVaultFile(spec).absolutePath)
                QiPrefs.setVisionDitPath(this, visionManager.ditVaultFile(spec).absolutePath)
                QiPrefs.setVisionQwen3Path(this, visionManager.qwen3VaultFile(spec).absolutePath)
                QiPrefs.setVisionEnabled(this, true)
                switchVisionEnabled.isChecked = true
                QiVisionModule.ensureEnabledFromPrefs(this)
                refreshVisionUi()
                Toast.makeText(this, "✅ FLUX.2-klein-4B Base-3 já instalado e ativado! Teste no chat da QIzinha.", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val doneStages = visionManager.installedStageCount(spec)
            val actionTitle = if (doneStages > 0) "▶️ Retomar FLUX.2-klein-4B ($doneStages/3 prontos)" else "📸 Instalar FLUX.2-klein-4B Base-3"
            AlertDialog.Builder(this)
                .setTitle(actionTitle)
                .setMessage(
                    "Tudo no automático em 3 etapas sequenciais:\n\n" +
                        "1️⃣ AutoencoderKL VAE → .tdb3vae (~160 MB)\n" +
                        "2️⃣ FLUX.2-klein-4B DiT → .tdb3v (~2,6 GB)\n" +
                        "3️⃣ Qwen3-4B Texto → .tdb3t (~2,4 GB)\n\n" +
                        "• Apaga os .safetensors brutos após cada etapa\n" +
                        "• Espaço final: ~5,2 GB (precisa ~9 GB livres agora)\n" +
                        "• Pode pausar e retomar depois sem perder nada\n" +
                        "• RAM volta a 0 B após cada foto gerada!\n\n" +
                        "Recomendado estar no Wi-Fi."
                )
                .setPositiveButton(if (doneStages > 0) "▶️ Retomar Agora" else "🚀 Iniciar Agora") { _, _ ->
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    visionManager.startAutomaticSetup(spec)
                    refreshVisionUi()
                }
                .setNegativeButton("Cancelar", null)
                .show()
        }

        btnVisionCreateMini.setOnClickListener {
            btnVisionCreateMini.isEnabled = false
            tvVisionStatus.text = "⏳ Criando arquivo Flash-as-RAM Mini Base-3 (B3-9)..."
            Thread {
                val dst = QiVisionModule.defaultMiniModelFile(this)
                val ok = QiVisionModule.createPresetOnDevice(dst.absolutePath, "mini", compactB39 = true, seed = 42L)
                runOnUiThread {
                    btnVisionCreateMini.isEnabled = true
                    if (ok && dst.exists()) {
                        QiPrefs.setVisionDitPath(this, dst.absolutePath)
                        QiPrefs.setVisionEnabled(this, true)
                        switchVisionEnabled.isChecked = true
                        QiVisionModule.ensureEnabledFromPrefs(this)
                        Toast.makeText(this, "⚡ Base-3 Vision Mini pronto! Digite \"gera uma imagem de ...\" no chat.", Toast.LENGTH_LONG).show()
                    } else {
                        Toast.makeText(this, "Falha ao criar .tdb3v no aparelho.", Toast.LENGTH_LONG).show()
                    }
                    refreshVisionUi()
                }
            }.start()
        }

        btnVisionImport.setOnClickListener {
            importVisionLauncher.launch(arrayOf("*/*"))
        }

        btnVisionDelete.setOnClickListener {
            val ditPath = QiPrefs.getVisionDitPath(this)
            val vaePath = QiPrefs.getVisionVaePath(this)
            val qwenPath = QiPrefs.getVisionQwen3Path(this)
            visionManager.catalog.forEach { visionManager.deleteAllVisionFiles(it) }
            QiVisionModule.disable()
            QiPrefs.setVisionEnabled(this, false)
            QiPrefs.setVisionDitPath(this, null)
            QiPrefs.setVisionVaePath(this, null)
            QiPrefs.setVisionQwen3Path(this, null)
            if (!ditPath.isNullOrBlank()) File(ditPath).delete()
            if (!vaePath.isNullOrBlank()) File(vaePath).delete()
            if (!qwenPath.isNullOrBlank()) File(qwenPath).delete()
            switchVisionEnabled.isChecked = false
            pbVisionSetup.visibility = View.GONE
            tvVisionSetupInfo.visibility = View.GONE
            refreshVisionUi()
            Toast.makeText(this, "Arquivos Base-3 Vision removidos e buffers limpos (0 B RAM).", Toast.LENGTH_SHORT).show()
        }
    }

    private fun refreshVisionUi() {
        val enabled = QiPrefs.isVisionEnabled(this)
        val ditPath = QiPrefs.getVisionDitPath(this)?.takeIf { File(it).exists() }
        val vaePath = QiPrefs.getVisionVaePath(this)?.takeIf { File(it).exists() }
        val qwenPath = QiPrefs.getVisionQwen3Path(this)?.takeIf { File(it).exists() }

        val spec = visionManager.catalog.firstOrNull()
        val running = visionManager.isRunning()
        if (running) {
            btnVisionAutoInstall.text = "⏹️ Pausar Download / Conversão FLUX.2"
            btnVisionAutoInstall.setBackgroundResource(R.drawable.bg_btn_danger)
            btnVisionCreateMini.isEnabled = false
            btnVisionImport.isEnabled = false
            pbVisionSetup.visibility = View.VISIBLE
            tvVisionSetupInfo.visibility = View.VISIBLE
            visionManager.lastProgress?.let { p ->
                pbVisionSetup.progress = p.percent
                tvVisionSetupInfo.text = "${p.stageTitle}\n${p.detail}"
            }
        } else {
            btnVisionCreateMini.isEnabled = true
            btnVisionImport.isEnabled = true
            if (spec != null && visionManager.isFullyInstalled(spec)) {
                btnVisionAutoInstall.text = "✅ FLUX.2-klein-4B Base-3 Instalado (3/3)"
                btnVisionAutoInstall.setBackgroundResource(R.drawable.bg_btn_primary)
            } else if (spec != null && visionManager.installedStageCount(spec) > 0) {
                val n = visionManager.installedStageCount(spec)
                btnVisionAutoInstall.text = "▶️ Retomar FLUX.2-klein-4B ($n/3 prontos)"
                btnVisionAutoInstall.setBackgroundResource(R.drawable.bg_btn_emerald)
            } else {
                btnVisionAutoInstall.text = "📥 Baixar & Converter FLUX.2-klein-4B (Automático)"
                btnVisionAutoInstall.setBackgroundResource(R.drawable.bg_btn_emerald)
            }
        }

        if (!enabled) {
            tvVisionStatus.text = if (ditPath != null) {
                val sz = Formatter.formatShortFileSize(this, File(ditPath).length())
                "Desligado · 0 B RAM (arquivo salvo no Flash: $sz)"
            } else {
                "Desligado · 0 B RAM (libqi_b3_vision.so não carregada)"
            }
            return
        }
        if (ditPath == null) {
            tvVisionStatus.text = "⚠️ Ativado, mas sem arquivo .tdb3v. Baixe o FLUX.2 acima ou crie o Mini."
        } else {
            QiVisionModule.ensureEnabledFromPrefs(this)
            val sz = Formatter.formatShortFileSize(this, File(ditPath).length())
            val qTag = if (qwenPath != null) " + Qwen3(.tdb3t)" else ""
            val vaeTag = if (vaePath != null) " + VAE(.tdb3vae)" else ""
            val modeTag = if (QiVisionModule.isFullFlux2Ready()) "384px Real" else "Mini Teste"
            tvVisionStatus.text = "✅ Ativo ($modeTag): ${File(ditPath).name} ($sz)$qTag$vaeTag · ${QiVisionModule.backendInfo()}"
        }
    }

    private fun importVisionFileFromUri(uri: Uri) {
        val name = queryDisplayName(uri) ?: "vision_model.tdb3v"
        val lower = name.lowercase()
        tvVisionStatus.text = "⏳ Copiando $name para o cofre Flash-as-RAM..."
        Thread {
            try {
                val dir = QiVisionModule.visionDir(this)
                val localFile = File(dir, name)
                contentResolver.openInputStream(uri)?.use { inp ->
                    FileOutputStream(localFile).use { out -> inp.copyTo(out) }
                } ?: throw IllegalStateException("Não foi possível ler o arquivo.")

                when {
                    lower.endsWith(".tdb3t") -> {
                        QiPrefs.setVisionQwen3Path(this, localFile.absolutePath)
                        runOnUiThread {
                            QiVisionModule.ensureEnabledFromPrefs(this)
                            refreshVisionUi()
                            Toast.makeText(this, "🧠 Encoder Qwen3 Base-3 ($name) vinculado!", Toast.LENGTH_LONG).show()
                        }
                    }
                    lower.endsWith(".tdb3vae") -> {
                        QiPrefs.setVisionVaePath(this, localFile.absolutePath)
                        runOnUiThread {
                            QiVisionModule.ensureEnabledFromPrefs(this)
                            refreshVisionUi()
                            Toast.makeText(this, "✅ AutoencoderKL VAE ($name) vinculado!", Toast.LENGTH_LONG).show()
                        }
                    }
                    lower.endsWith(".safetensors") -> {
                        runOnUiThread { tvVisionStatus.text = "⚙️ Convertendo $name → Base-3 (.tdb3v)..." }
                        val outTdb = File(dir, name.removeSuffix(".safetensors") + "_b3_9.tdb3v")
                        val rc = QiVisionModule.convertSafetensorsOnDevice(localFile.absolutePath, outTdb.absolutePath, compactB39 = true)
                        localFile.delete()
                        runOnUiThread {
                            if (rc == 0 && outTdb.exists()) {
                                QiPrefs.setVisionDitPath(this, outTdb.absolutePath)
                                QiPrefs.setVisionEnabled(this, true)
                                switchVisionEnabled.isChecked = true
                                QiVisionModule.ensureEnabledFromPrefs(this)
                                Toast.makeText(this, "⚡ Safetensors convertido para Base-3 (.tdb3v)!", Toast.LENGTH_LONG).show()
                            } else {
                                Toast.makeText(this, "Falha na conversão Safetensors (código $rc).", Toast.LENGTH_LONG).show()
                            }
                            refreshVisionUi()
                        }
                    }
                    else -> {
                        QiPrefs.setVisionDitPath(this, localFile.absolutePath)
                        QiPrefs.setVisionEnabled(this, true)
                        runOnUiThread {
                            switchVisionEnabled.isChecked = true
                            QiVisionModule.ensureEnabledFromPrefs(this)
                            refreshVisionUi()
                            Toast.makeText(this, "✅ Modelo $name pronto no Base-3 Vision!", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Erro ao importar: ${e.message}", Toast.LENGTH_LONG).show()
                    refreshVisionUi()
                }
            }
        }.start()
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) return c.getString(0)
        }
        return uri.lastPathSegment?.substringAfterLast('/')
    }

    private fun populateModelList(models: List<QiModelSpec>) {
        currentModels = models
        val savedId = QiPrefs.getSelectedModelId(this)
        val idx = models.indexOfFirst { it.id == savedId }.takeIf { it >= 0 } ?: 0
        if (models.isNotEmpty()) {
            selectedModel = models[idx]
        }
        renderModelCards()
        refreshModelControlsUi()
    }

    private fun renderModelCards() {
        modelsListContainer.removeAllViews()
        for (m in currentModels) {
            val isSelected = selectedModel?.id == m.id
            val isDownloaded = modelManager.isDownloaded(m)
            val isLoaded = modelManager.isModelLoaded() && modelManager.activeModel?.id == m.id
            val sizeLabel = Formatter.formatShortFileSize(this, m.sizeBytes)
            val speedTag = when {
                m.id.contains("0.5b") -> "🚀 1–2s"
                m.id.contains("1.5b") -> "⚡ 4–6s"
                else -> "🧠 27B"
            }

            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(12), dp(9), dp(12), dp(9))
                setBackgroundResource(
                    if (isSelected) R.drawable.bg_panel else R.drawable.bg_input
                )
                val lp = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
                layoutParams = lp
                setOnClickListener {
                    selectedModel = m
                    QiPrefs.setSelectedModelId(this@MainActivity, m.id)
                    renderModelCards()
                    refreshModelControlsUi()
                }
            }

            val statusTag = when {
                isLoaded -> " · 🟢 Carregado"
                isDownloaded -> " · ✓ Baixado"
                else -> " · Não baixado"
            }
            val radio = if (isSelected) "● " else "○ "
            val tvTitle = TextView(this).apply {
                text = "$radio${m.name}"
                textSize = 13f
                setTextColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (isSelected) R.color.qi_cyan else R.color.qi_text_primary
                    )
                )
            }
            val tvMeta = TextView(this).apply {
                text = "$speedTag · $sizeLabel$statusTag"
                textSize = 11.5f
                setTextColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (isLoaded || isDownloaded) R.color.qi_emerald else R.color.qi_text_secondary
                    )
                )
            }
            card.addView(tvTitle)
            card.addView(tvMeta)
            modelsListContainer.addView(card)
        }
    }

    private fun refreshAllUi() {
        refreshPermissionsUi()
        refreshBubbleButtonUi()
        refreshRamCeilingUi()
        refreshModelControlsUi()
        refreshKidsModeUi()
    }

    private fun seekProgressToRamMb(progress: Int): Int = when {
        progress <= 0 -> QiPrefs.RAM_CEILING_AUTO
        progress >= 13 -> QiPrefs.RAM_CEILING_UNLIMITED
        else -> progress * 512
    }

    private fun ramMbToSeekProgress(mb: Int): Int = when {
        mb == QiPrefs.RAM_CEILING_AUTO -> 0
        mb == QiPrefs.RAM_CEILING_UNLIMITED -> 13
        else -> (mb / 512).coerceIn(1, 12)
    }

    private fun applyRamPreset(mb: Int) {
        QiPrefs.setRamCeilingMb(this, mb)
        sbRamCeiling.progress = ramMbToSeekProgress(mb)
        refreshRamCeilingUi()
        refreshModelControlsUi()
    }

    private fun refreshRamCeilingUi() {
        val mb = QiPrefs.getRamCeilingMb(this)
        tvRamCeilingValue.text = QiPrefs.formatRamCeilingLabel(mb)

        val am = getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        if (am != null) {
            am.getMemoryInfo(mi)
            val totalGb = mi.totalMem / (1024.0 * 1024.0 * 1024.0)
            val availGb = mi.availMem / (1024.0 * 1024.0 * 1024.0)
            val availMb = (mi.availMem / (1024L * 1024L)).toInt()
            val note = when {
                mb == QiPrefs.RAM_CEILING_UNLIMITED ->
                    String.format("RAM: %.1f GB total · %.1f GB livres · ⚠️ Sem eviction (máx. velocidade, risco LMK)", totalGb, availGb)
                mb > 0 && mb > (availMb * 65) / 100 ->
                    String.format("RAM: %.1f GB total · %.1f GB livres · ⚠️ Alto para RAM livre atual (anti-LMK protege)", totalGb, availGb)
                else ->
                    String.format("RAM do celular: %.1f GB total · %.1f GB livres agora", totalGb, availGb)
            }
            tvDeviceRamInfo.text = note
            tvDeviceRamInfo.setTextColor(
                ContextCompat.getColor(
                    this,
                    if (mb == QiPrefs.RAM_CEILING_UNLIMITED || (mb > 0 && mb > (availMb * 65) / 100)) {
                        R.color.qi_amber
                    } else {
                        R.color.qi_text_secondary
                    }
                )
            )
        }
    }

    private fun refreshModelControlsUi() {
        val state = modelManager.runtimeState
        tvModelRuntimeStatus.text = modelManager.statusDetail
        tvModelRuntimeStatus.setTextColor(
            ContextCompat.getColor(
                this,
                when (state) {
                    ModelRuntimeState.LOADED -> R.color.qi_emerald
                    ModelRuntimeState.LOADING -> R.color.qi_amber
                    ModelRuntimeState.ERROR -> R.color.qi_danger
                    ModelRuntimeState.UNLOADED -> R.color.qi_text_secondary
                }
            )
        )

        val spec = selectedModel
        if (spec != null) {
            val downloaded = modelManager.isDownloaded(spec)
            val sizeStr = Formatter.formatShortFileSize(this, spec.sizeBytes)
            val binOk = modelManager.isServerBinaryBundled()
            val binNote = if (binOk) "Motor ARM64 embutido ✓" else "Motor ARM64 ausente neste ABI"
            tvModelDesc.text = "${spec.description}\nArquivo: ${spec.filename} ($sizeStr) · ${if (downloaded) "Baixado ✓" else "Não baixado"} · $binNote"

            if (!isDownloadingNow) {
                btnDownloadOrDeleteModel.text = if (downloaded) {
                    getString(R.string.btn_delete_model)
                } else {
                    getString(R.string.btn_download_model)
                }
            }

            val isRunning = (state == ModelRuntimeState.LOADED || state == ModelRuntimeState.LOADING)
            val isSameModel = (modelManager.activeModel?.id == spec.id)
            val ceilingChanged = isRunning && isSameModel &&
                (modelManager.activeRamCeilingMb != null) &&
                (modelManager.activeRamCeilingMb != QiPrefs.getRamCeilingMb(this))

            if (isRunning && isSameModel && !ceilingChanged) {
                btnLoadUnloadModel.text = getString(R.string.btn_unload_model)
                btnLoadUnloadModel.setBackgroundResource(R.drawable.bg_btn_danger)
                btnLoadUnloadModel.isEnabled = true
            } else {
                btnLoadUnloadModel.text = when {
                    ceilingChanged -> getString(R.string.btn_reload_model)
                    isRunning -> getString(R.string.btn_switch_model)
                    else -> getString(R.string.btn_load_model)
                }
                btnLoadUnloadModel.setBackgroundResource(
                    if (downloaded && !QiPrefs.isKidsModeEnabled(this)) R.drawable.bg_btn_emerald
                    else R.drawable.bg_btn_secondary
                )
                btnLoadUnloadModel.isEnabled = downloaded && !QiPrefs.isKidsModeEnabled(this)
            }
        }
    }

    private fun promptExportJson() {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(12), dp(20), dp(4))
        }
        val etArea = EditText(this).apply {
            hint = "Área (ex: Geral, Medicina, Engenharia)"
            setText("Comunidade")
        }
        val etAuditor = EditText(this).apply {
            hint = "Seu @usuario no GitHub (ex: @jrqsoft)"
            setText("@jrqsoft")
        }
        box.addView(etArea)
        box.addView(etAuditor)

        AlertDialog.Builder(this)
            .setTitle("📤 Exportar Cofre para JSON")
            .setMessage("Gera um arquivo .json pronto para compartilhar no WhatsApp ou abrir PR no QI-Certification.")
            .setView(box)
            .setPositiveButton("Exportar e Compartilhar") { _, _ ->
                val area = etArea.text?.toString()?.trim().orEmpty().ifEmpty { "Comunidade" }
                val aud = etAuditor.text?.toString()?.trim().orEmpty().ifEmpty { "@usuario" }
                Toast.makeText(this, "Exportando Cofre Flash...", Toast.LENGTH_SHORT).show()
                QiCertSync.exportVaultJsonFile(this, area, "Cofre Local", aud) { file, count, err ->
                    if (err != null || file == null) {
                        Toast.makeText(this, err ?: "Erro na exportação", Toast.LENGTH_LONG).show()
                    } else {
                        Toast.makeText(this, "📤 $count lições exportadas!", Toast.LENGTH_SHORT).show()
                        shareExportedFile(file, "application/json", "Cofre QI ($count lições)")
                    }
                }
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun shareExportedFile(file: File, mimeType: String, subject: String) {
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, subject)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Compartilhar $subject"))
    }

    private fun fetchCertifiedPacks(silent: Boolean) {
        if (!silent) {
            tvCertsStatus.text = "🔄 Buscando pacotes certificados no GitHub..."
        }
        QiCertSync.fetchAvailablePacks { packs, summary ->
            tvCertsStatus.text = summary
            renderCertPacks(packs)
        }
    }

    private fun renderCertPacks(packs: List<QiCertPack>) {
        certPacksContainer.removeAllViews()
        for (pack in packs) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(dp(10), dp(8), dp(10), dp(8))
                setBackgroundResource(R.drawable.bg_input)
                val lp = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
                layoutParams = lp
            }

            val col = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }

            val kidsTag = if (pack.kidsSafe) " 🛡️" else ""
            val tvTitle = TextView(this).apply {
                text = "🏅 ${pack.area}$kidsTag"
                textSize = 13f
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.qi_text_primary))
            }
            val tvSub = TextView(this).apply {
                text = "${pack.subarea} (${pack.count} lições)"
                textSize = 11f
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.qi_text_secondary))
            }
            col.addView(tvTitle)
            col.addView(tvSub)

            val btnImport = Button(this).apply {
                text = "⬇️ Importar"
                textSize = 12f
                isAllCaps = false
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.qi_bg))
                setBackgroundResource(R.drawable.bg_btn_primary)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    dp(34)
                ).apply { marginStart = dp(8) }
                setPadding(dp(12), 0, dp(12), 0)
                setOnClickListener {
                    isEnabled = false
                    text = "Importando..."
                    QiCertSync.syncPackIntoFlash(this@MainActivity, pack) { res ->
                        isEnabled = true
                        if (res.error != null) {
                            text = "⬇️ Importar"
                            Toast.makeText(this@MainActivity, res.error, Toast.LENGTH_LONG).show()
                        } else {
                            text = "✓ ${res.importedCount} no Flash"
                            Toast.makeText(
                                this@MainActivity,
                                "🏅 ${res.importedCount} lições de ${pack.area} gravadas no Flash O(1)!",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                }
            }

            row.addView(col)
            row.addView(btnImport)
            certPacksContainer.addView(row)
        }
    }

    private fun handleKidsModeToggle() {
        val enabled = QiPrefs.isKidsModeEnabled(this)
        if (!enabled) {
            if (!QiPrefs.hasKidsPin(this)) {
                promptCreatePin { pin ->
                    QiPrefs.setKidsPin(this, pin)
                    activateKidsMode()
                }
            } else {
                activateKidsMode()
            }
        } else {
            promptVerifyPin {
                QiPrefs.setKidsModeEnabled(this, false)
                Toast.makeText(this, "🔓 Modo Infantil desativado.", Toast.LENGTH_SHORT).show()
                refreshKidsModeUi()
                refreshModelControlsUi()
            }
        }
    }

    private fun activateKidsMode() {
        QiPrefs.setKidsModeEnabled(this, true)
        QiPrefs.setLoyalEnabled(this, false)
        switchLoyal.isChecked = false
        modelManager.unloadModel()
        Toast.makeText(
            this,
            "🛡️ Modo Infantil ATIVO! Modelo descarregado — somente respostas certificadas no Flash.",
            Toast.LENGTH_LONG
        ).show()
        refreshKidsModeUi()
        refreshModelControlsUi()
    }

    private fun promptCreatePin(onPinSet: (String) -> Unit) {
        val input = EditText(this).apply {
            hint = "Digite um PIN de 4 dígitos"
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD
        }
        AlertDialog.Builder(this)
            .setTitle("🛡️ Criar PIN dos Pais")
            .setMessage("Esse PIN será exigido para sair do Modo Infantil.")
            .setView(input)
            .setPositiveButton("Ativar") { _, _ ->
                val pin = input.text?.toString()?.trim().orEmpty()
                if (pin.length < 4) {
                    Toast.makeText(this, "Use pelo menos 4 dígitos no PIN.", Toast.LENGTH_SHORT).show()
                } else {
                    onPinSet(pin)
                }
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun promptVerifyPin(onVerified: () -> Unit) {
        val input = EditText(this).apply {
            hint = "PIN dos pais"
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD
        }
        AlertDialog.Builder(this)
            .setTitle("🔓 PIN dos Pais")
            .setMessage("Digite o PIN para desativar o Modo Infantil.")
            .setView(input)
            .setPositiveButton("Confirmar") { _, _ ->
                val pin = input.text?.toString()?.trim().orEmpty()
                if (QiPrefs.verifyKidsPin(this, pin)) {
                    onVerified()
                } else {
                    Toast.makeText(this, "PIN incorreto!", Toast.LENGTH_SHORT).show()
                }
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun refreshKidsModeUi() {
        val kids = QiPrefs.isKidsModeEnabled(this)
        if (kids) {
            tvKidsStatus.text = "🛡️ MODO INFANTIL ATIVO — IA generativa bloqueada. Somente Flash Certificado!"
            tvKidsStatus.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
            btnToggleKidsMode.text = getString(R.string.btn_kids_disable)
            btnToggleKidsMode.setBackgroundResource(R.drawable.bg_btn_emerald)
            btnToggleKidsMode.setTextColor(0xFFFFFFFF.toInt())
        } else {
            tvKidsStatus.text = "🔓 Modo Normal. Ative o Modo Infantil para descarregar a IA generativa e permitir SOMENTE respostas certificadas no Flash."
            tvKidsStatus.setTextColor(ContextCompat.getColor(this, R.color.qi_text_secondary))
            btnToggleKidsMode.text = getString(R.string.btn_kids_enable)
            btnToggleKidsMode.setBackgroundResource(R.drawable.bg_btn_secondary)
            btnToggleKidsMode.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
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

    // ---- QiEngine.Listener ----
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

    // ---- QiModelManager.Listener ----
    override fun onRuntimeStateChanged(state: ModelRuntimeState, loadedModel: QiModelSpec?, detail: String) {
        renderModelCards()
        refreshModelControlsUi()
        engine.refreshStatus()
    }

    override fun onDownloadProgress(progress: ModelDownloadProgress) {
        if (progress.active) {
            isDownloadingNow = true
            pbModelDownload.visibility = View.VISIBLE
            pbModelDownload.progress = progress.percent
            tvModelDownloadInfo.visibility = View.VISIBLE
            val dlStr = Formatter.formatShortFileSize(this, progress.downloadedBytes)
            val totStr = Formatter.formatShortFileSize(this, progress.totalBytes)
            tvModelDownloadInfo.text = "Baixando... ${progress.percent}% ($dlStr / $totStr)"
            btnDownloadOrDeleteModel.text = getString(R.string.btn_cancel_download)
        } else {
            isDownloadingNow = false
            pbModelDownload.visibility = View.GONE
            if (progress.error != null) {
                tvModelDownloadInfo.visibility = View.VISIBLE
                tvModelDownloadInfo.text = "⚠️ ${progress.error}"
            } else {
                tvModelDownloadInfo.visibility = View.VISIBLE
                tvModelDownloadInfo.text = "✅ Download concluído! Toque em 'Carregar Modelo'."
                populateModelList(modelManager.catalog)
            }
            refreshModelControlsUi()
        }
    }

    override fun onCatalogUpdated(models: List<QiModelSpec>, fromNetwork: Boolean) {
        populateModelList(models)
    }

    // ---- QiVisionManager.Listener ----
    override fun onVisionCatalogUpdated(models: List<QiVisionModelSpec>, fromNetwork: Boolean) {
        refreshVisionUi()
    }

    override fun onVisionSetupProgress(progress: QiVisionSetupProgress) {
        if (progress.active) {
            pbVisionSetup.visibility = View.VISIBLE
            pbVisionSetup.progress = progress.percent
            tvVisionSetupInfo.visibility = View.VISIBLE
            tvVisionSetupInfo.setTextColor(ContextCompat.getColor(this, R.color.qi_cyan))
            tvVisionSetupInfo.text = "${progress.stageTitle}\n${progress.detail}"
            btnVisionAutoInstall.text = "⏹️ Pausar Download / Conversão FLUX.2"
            btnVisionAutoInstall.setBackgroundResource(R.drawable.bg_btn_danger)
            btnVisionCreateMini.isEnabled = false
            btnVisionImport.isEnabled = false
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            pbVisionSetup.visibility = View.GONE
            tvVisionSetupInfo.visibility = View.VISIBLE
            if (progress.completed) {
                tvVisionSetupInfo.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
                tvVisionSetupInfo.text = "${progress.stageTitle}\n${progress.detail}"
                switchVisionEnabled.isChecked = true
                Toast.makeText(
                    this,
                    "📸 FLUX.2-klein-4B Base-3 pronto! Abra a bolha e peça uma imagem real.",
                    Toast.LENGTH_LONG
                ).show()
            } else {
                tvVisionSetupInfo.setTextColor(ContextCompat.getColor(this, R.color.qi_amber))
                tvVisionSetupInfo.text = "${progress.stageTitle}\n${progress.detail}"
            }
            refreshVisionUi()
        }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()
}
