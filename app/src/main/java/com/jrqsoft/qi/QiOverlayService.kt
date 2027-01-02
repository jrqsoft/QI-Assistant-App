package com.jrqsoft.qi

import android.Manifest
import android.animation.ValueAnimator
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.BitmapFactory
import android.graphics.PixelFormat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.text.format.Formatter
import android.view.Gravity
import android.view.KeyEvent
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import java.io.File
import kotlin.math.abs

/**
 * Foreground Service responsável pelo botão flutuante do QI sobre qualquer app do Android
 * e pelo painel de interação em tempo real (Voz pt-BR + Texto + Quarentena + Ensinar).
 */
class QiOverlayService : Service(), QiEngine.Listener {

    companion object {
        const val ACTION_START = "com.jrqsoft.qi.action.START"
        const val ACTION_STOP = "com.jrqsoft.qi.action.STOP"
        const val ACTION_OPEN_PANEL = "com.jrqsoft.qi.action.OPEN_PANEL"

        private const val CHANNEL_ID = "qi_overlay_channel"
        private const val NOTIFICATION_ID = 1064
        private const val VISION_DONE_CHANNEL_ID = "qi_vision_done_channel"
        private const val VISION_DONE_NOTIFICATION_ID = 1065

        @Volatile
        var isRunning: Boolean = false
            private set

        fun start(context: Context) {
            val intent = Intent(context, QiOverlayService::class.java).apply {
                action = ACTION_START
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun stop(context: Context) {
            val intent = Intent(context, QiOverlayService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }
    }

    private lateinit var windowManager: WindowManager
    private lateinit var engine: QiEngine
    private val mainHandler = Handler(Looper.getMainLooper())

    // Views do overlay
    private var bubbleView: View? = null
    private var bubbleParams: WindowManager.LayoutParams? = null
    private var bubbleStatusDot: View? = null
    private var bubbleRing: View? = null

    private var dismissView: View? = null
    private var dismissParams: WindowManager.LayoutParams? = null

    private var panelView: View? = null
    private var panelParams: WindowManager.LayoutParams? = null

    // Controles do painel flutuante
    private var tvPanelQiSize: TextView? = null
    private var tvPanelLatency: TextView? = null
    private var pbPanelFlash: ProgressBar? = null
    private var scrollChat: ScrollView? = null
    private var chatContainer: LinearLayout? = null
    private var quarantineBar: LinearLayout? = null
    private var tvQuarantineTitle: TextView? = null
    private var btnQuarantineCommit: Button? = null
    private var btnQuarantineTeach: Button? = null
    private var teachBox: LinearLayout? = null
    private var tvTeachPrompt: TextView? = null
    private var etTeachAnswer: EditText? = null
    private var etInput: EditText? = null
    private var btnMic: ImageButton? = null
    private var btnMute: ImageButton? = null
    private var btnSendView: ImageButton? = null

    private var speechRecognizer: SpeechRecognizer? = null
    private var isListening = false
    private var lastPartialSpeech: String = ""
    private var isSpeaking = false
    private var isGenerating = false
    @Volatile
    private var isVisionGenerating = false
    private var isExpanded = false
    private var isPanelOpen = false
    private var lastPrompt: String = ""
    private var askSeq: Long = 0L
    @Volatile
    private var visionJobSeq: Long = 0L
    private var activeStreamTextView: TextView? = null
    private var latestStatus: QiStatus? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        engine = QiEngine.getInstance(this)
        engine.addListener(this)
        engine.ensureInitialized()

        createNotificationChannel()
        startForegroundSafe()

        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, R.string.toast_need_overlay, Toast.LENGTH_LONG).show()
            stopSelf()
            return
        }

        isRunning = true
        setupDismissTarget()
        setupFloatingBubble()
        engine.refreshStatus()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_OPEN_PANEL -> {
                mainHandler.post { openPanel(startVoice = false) }
            }
        }
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        isRunning = false
        stopVoiceListening()
        engine.removeListener(this)
        engine.stopSpeaking()
        removeViewSafe(panelView)
        removeViewSafe(bubbleView)
        removeViewSafe(dismissView)
        panelView = null
        bubbleView = null
        dismissView = null
        super.onDestroy()
    }

    private fun startForegroundSafe() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val hasMic = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            val fgsType = if (hasMic) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE or
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            } else {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
            }
            try {
                startForeground(NOTIFICATION_ID, notification, fgsType)
            } catch (_: SecurityException) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
                )
            }
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val hasMic = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            if (hasMic) {
                try {
                    startForeground(
                        NOTIFICATION_ID,
                        notification,
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                    )
                } catch (_: SecurityException) {
                    startForeground(NOTIFICATION_ID, notification)
                }
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val mgr = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.notif_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = getString(R.string.notif_channel_desc)
                setShowBadge(false)
            }
            mgr.createNotificationChannel(channel)

            val doneChannel = NotificationChannel(
                VISION_DONE_CHANNEL_ID,
                "Base-3 Vision (Imagens & Vídeos Prontos)",
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "Avisa quando uma imagem ou vídeo gerado em segundo plano ficar pronto."
                setShowBadge(true)
            }
            mgr.createNotificationChannel(doneChannel)
        }
    }

    private fun buildNotification(
        customTitle: String? = null,
        customText: String? = null,
        progressMax: Int = 0,
        progressCur: Int = 0
    ): Notification {
        val openAppIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val openPanelIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, QiOverlayService::class.java).apply { action = ACTION_OPEN_PANEL },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, QiOverlayService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_qi_notif)
            .setContentTitle(customTitle ?: getString(R.string.notif_title))
            .setContentText(customText ?: getString(R.string.notif_text))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(if (customTitle != null) openPanelIntent else openAppIntent)
            .addAction(0, getString(R.string.action_open_assistant), openPanelIntent)
            .addAction(0, getString(R.string.action_stop), stopIntent)

        if (progressMax > 0) {
            builder.setProgress(progressMax, progressCur.coerceIn(0, progressMax), false)
        }
        return builder.build()
    }

    private fun updateVisionProgressNotification(title: String, detail: String, cur: Int, max: Int) {
        try {
            val mgr = getSystemService(NotificationManager::class.java)
            mgr.notify(NOTIFICATION_ID, buildNotification(title, detail, max, cur))
        } catch (_: Exception) { }
    }

    private fun restoreIdleNotification() {
        try {
            val mgr = getSystemService(NotificationManager::class.java)
            mgr.notify(NOTIFICATION_ID, buildNotification())
        } catch (_: Exception) { }
    }

    private fun postVisionDoneNotification(
        isVideo: Boolean,
        prompt: String,
        totalMs: Long,
        bmp: android.graphics.Bitmap?
    ) {
        try {
            val openPanelIntent = PendingIntent.getService(
                this,
                3,
                Intent(this, QiOverlayService::class.java).apply { action = ACTION_OPEN_PANEL },
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
            val secStr = if (totalMs >= 1000L) String.format("%.1fs", totalMs / 1000.0) else "${totalMs}ms"
            val title = if (isVideo) "🎬 Vídeo Base-3 pronto!" else "📸 Imagem Base-3 pronta!"
            val body = "\"$prompt\" · $secStr · 🧹 RAM limpa (toque para abrir e salvar)"
            val builder = NotificationCompat.Builder(this, VISION_DONE_CHANNEL_ID)
                .setSmallIcon(R.drawable.ic_qi_notif)
                .setContentTitle(title)
                .setContentText(body)
                .setAutoCancel(true)
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setDefaults(NotificationCompat.DEFAULT_ALL)
                .setContentIntent(openPanelIntent)

            if (bmp != null) {
                builder.setLargeIcon(bmp)
                builder.setStyle(
                    NotificationCompat.BigPictureStyle()
                        .bigPicture(bmp)
                        .setSummaryText(body)
                )
            }
            val mgr = getSystemService(NotificationManager::class.java)
            mgr.notify(VISION_DONE_NOTIFICATION_ID, builder.build())
        } catch (_: Exception) { }
    }

    private fun overlayWindowType(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

    private fun setupDismissTarget() {
        val inflater = LayoutInflater.from(this)
        val view = inflater.inflate(R.layout.overlay_dismiss, null)
        view.visibility = View.GONE
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            y = dp(36)
        }
        windowManager.addView(view, params)
        dismissView = view
        dismissParams = params
    }

    private fun setupFloatingBubble() {
        val inflater = LayoutInflater.from(this)
        val view = inflater.inflate(R.layout.overlay_bubble, null)
        bubbleStatusDot = view.findViewById(R.id.bubble_status_dot)
        bubbleRing = view.findViewById(R.id.bubble_ring)

        val dm = resources.displayMetrics
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dm.widthPixels - dp(76)
            y = (dm.heightPixels * 0.32f).toInt()
        }

        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop
        var initX = 0
        var initY = 0
        var touchX = 0f
        var touchY = 0f
        var moved = false
        var longPressTriggered = false

        val longPressRunnable = Runnable {
            if (!moved) {
                longPressTriggered = true
                openPanel(startVoice = true)
            }
        }

        view.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initX = params.x
                    initY = params.y
                    touchX = event.rawX
                    touchY = event.rawY
                    moved = false
                    longPressTriggered = false
                    mainHandler.postDelayed(longPressRunnable, 480L)
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - touchX).toInt()
                    val dy = (event.rawY - touchY).toInt()
                    if (!moved && (abs(dx) > touchSlop || abs(dy) > touchSlop)) {
                        moved = true
                        mainHandler.removeCallbacks(longPressRunnable)
                        dismissView?.visibility = View.VISIBLE
                    }
                    if (moved) {
                        params.x = initX + dx
                        params.y = initY + dy
                        updateViewSafe(view, params)
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(longPressRunnable)
                    dismissView?.visibility = View.GONE

                    if (!moved && !longPressTriggered && event.actionMasked == MotionEvent.ACTION_UP) {
                        val actuallyOpen = isPanelOpen && panelView?.visibility == View.VISIBLE
                        if (actuallyOpen) closePanel() else openPanel(startVoice = false)
                    } else if (moved) {
                        if (isOverDismissZone(event.rawX, event.rawY)) {
                            stopSelf()
                        } else {
                            snapBubbleToEdge(view, params)
                        }
                    }
                    true
                }
                else -> false
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            view.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
                if (v.width > 0 && v.height > 0) {
                    v.systemGestureExclusionRects = listOf(android.graphics.Rect(0, 0, v.width, v.height))
                }
            }
        }

        windowManager.addView(view, params)
        bubbleView = view
        bubbleParams = params
        updateBubbleVisualState()
    }

    private fun isOverDismissZone(rawX: Float, rawY: Float): Boolean {
        val dm = resources.displayMetrics
        val centerX = dm.widthPixels / 2f
        val dismissY = dm.heightPixels - dp(84)
        return abs(rawX - centerX) < dp(72) && rawY > dismissY
    }

    private fun snapBubbleToEdge(view: View, params: WindowManager.LayoutParams) {
        val dm = resources.displayMetrics
        val bubbleW = view.width.takeIf { it > 0 } ?: dp(64)
        val margin = dp(10)
        val targetX = if (params.x + bubbleW / 2 < dm.widthPixels / 2) {
            margin
        } else {
            dm.widthPixels - bubbleW - margin
        }
        val clampedY = params.y.coerceIn(dp(48), dm.heightPixels - bubbleW - dp(80))
        params.y = clampedY

        val startX = params.x
        ValueAnimator.ofInt(startX, targetX).apply {
            duration = 220
            interpolator = DecelerateInterpolator()
            addUpdateListener { anim ->
                params.x = anim.animatedValue as Int
                updateViewSafe(view, params)
            }
            start()
        }
    }

    private fun openPanel(startVoice: Boolean) {
        if (panelView == null) {
            createPanelView()
        }
        panelParams?.let { p ->
            p.flags = WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
            updateViewSafe(panelView, p)
        }
        panelView?.visibility = View.VISIBLE
        bubbleView?.visibility = View.GONE
        isPanelOpen = true
        latestStatus?.let { bindStatusToPanel(it) }
        engine.refreshStatus()

        if (startVoice) {
            mainHandler.postDelayed({ toggleVoiceListening() }, 150L)
        }
    }

    private fun closePanel() {
        stopVoiceListening()
        panelView?.visibility = View.GONE
        panelParams?.let { p ->
            p.flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
            updateViewSafe(panelView, p)
        }
        bubbleView?.visibility = View.VISIBLE
        isPanelOpen = false
    }

    private fun createPanelView() {
        val inflater = LayoutInflater.from(this)
        val view = inflater.inflate(R.layout.overlay_panel, null)

        try {
            val vName = packageManager.getPackageInfo(packageName, 0).versionName ?: ""
            if (vName.isNotBlank()) {
                view.findViewById<TextView>(R.id.tv_panel_title)?.text = "QI Assistente v$vName"
            }
        } catch (_: Exception) { }

        tvPanelQiSize = view.findViewById(R.id.tv_panel_qi_size)
        tvPanelLatency = view.findViewById(R.id.tv_panel_latency)
        pbPanelFlash = view.findViewById(R.id.pb_panel_flash)
        scrollChat = view.findViewById(R.id.scroll_chat)
        chatContainer = view.findViewById(R.id.chat_container)
        chatContainer?.addOnLayoutChangeListener { _, _, _, _, bottom, _, _, _, oldBottom ->
            if (bottom != oldBottom) {
                scrollChat?.post {
                    scrollChat?.scrollTo(0, bottom)
                    scrollChat?.fullScroll(View.FOCUS_DOWN)
                }
            }
        }
        scrollChat?.addOnLayoutChangeListener { _, _, _, _, bottom, _, _, _, oldBottom ->
            if (bottom != oldBottom) {
                scrollChat?.post {
                    chatContainer?.let { c -> scrollChat?.scrollTo(0, c.bottom) }
                    scrollChat?.fullScroll(View.FOCUS_DOWN)
                }
            }
        }
        quarantineBar = view.findViewById(R.id.quarantine_bar)
        tvQuarantineTitle = view.findViewById(R.id.tv_quarantine_title)
        teachBox = view.findViewById(R.id.teach_box)
        tvTeachPrompt = view.findViewById(R.id.tv_teach_prompt)
        etTeachAnswer = view.findViewById(R.id.et_teach_answer)
        etInput = view.findViewById(R.id.et_prompt_input)
        btnMic = view.findViewById(R.id.btn_mic)
        btnMute = view.findViewById(R.id.btn_toggle_tts)

        val btnExpand: ImageButton = view.findViewById(R.id.btn_expand)
        val btnMinimize: ImageButton = view.findViewById(R.id.btn_minimize)
        val btnCloseService: ImageButton = view.findViewById(R.id.btn_close_overlay)
        val btnSend: ImageButton = view.findViewById(R.id.btn_send)
        val btnCommit: Button = view.findViewById(R.id.btn_quarantine_commit)
        val btnTeach: Button = view.findViewById(R.id.btn_quarantine_teach)
        val btnDiscard: Button = view.findViewById(R.id.btn_quarantine_discard)
        val btnSaveTeach: Button = view.findViewById(R.id.btn_teach_save)
        val btnCancelTeach: Button = view.findViewById(R.id.btn_teach_cancel)
        btnQuarantineCommit = btnCommit
        btnQuarantineTeach = btnTeach
        btnSendView = btnSend

        updateMuteButtonUi()
        updateSendStopButtonUi()

        btnExpand.setOnClickListener {
            isExpanded = !isExpanded
            scrollChat?.layoutParams = scrollChat?.layoutParams?.apply {
                height = dp(currentChatHeightDp())
            }
            refreshPanelLayout()
            scrollChatToBottom()
        }

        btnMinimize.setOnClickListener {
            if (!isVisionGenerating) {
                engine.cancelActiveGeneration()
                isGenerating = false
                updateSendStopButtonUi()
            } else {
                Toast.makeText(
                    this,
                    "🎨 Gerando em segundo plano — aviso por notificação quando ficar pronto!",
                    Toast.LENGTH_SHORT
                ).show()
            }
            closePanel()
        }
        btnCloseService.setOnClickListener {
            engine.cancelActiveGeneration()
            visionJobSeq++
            isVisionGenerating = false
            QiVisionModule.cancel()
            stopSelf()
        }

        btnMute?.setOnClickListener {
            val next = !QiPrefs.isTtsEnabled(this)
            QiPrefs.setTtsEnabled(this, next)
            if (!next) engine.stopSpeaking()
            updateMuteButtonUi()
        }

        btnMic?.setOnClickListener { toggleVoiceListening() }

        btnSend.setOnClickListener {
            if (isGenerating || isVisionGenerating) {
                if (isVisionGenerating) {
                    visionJobSeq++
                    isVisionGenerating = false
                    QiVisionModule.cancel()
                    restoreIdleNotification()
                }
                engine.cancelActiveGeneration()
                isGenerating = false
                updateSendStopButtonUi()
                tvPanelLatency?.text = "⏹️ Interrompido"
                return@setOnClickListener
            }
            val text = etInput?.text?.toString()?.trim().orEmpty()
            if (text.isNotEmpty()) {
                etInput?.setText("")
                submitPrompt(text)
            }
        }

        etInput?.setOnEditorActionListener { _, actionId, event ->
            if (actionId == EditorInfo.IME_ACTION_SEND ||
                (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN)
            ) {
                if (isGenerating) {
                    engine.cancelActiveGeneration()
                    isGenerating = false
                    updateSendStopButtonUi()
                }
                val text = etInput?.text?.toString()?.trim().orEmpty()
                if (text.isNotEmpty()) {
                    etInput?.setText("")
                    submitPrompt(text)
                }
                true
            } else {
                false
            }
        }

        btnCommit.setOnClickListener {
            engine.commitStaging { ok ->
                hideActionAndTeachBars()
                appendSystemBadge(
                    if (ok) "⚡ Gravado no Flash O(1)! Próxima vez responde em microssegundos."
                    else "Nenhum rascunho pendente para gravar."
                )
            }
        }

        btnDiscard.setOnClickListener {
            engine.discardStaging {
                hideActionAndTeachBars()
            }
        }

        btnTeach.setOnClickListener {
            if (lastPrompt.isBlank()) {
                Toast.makeText(this, "Faça uma pergunta primeiro para ensinar o QI.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            tvTeachPrompt?.text = getString(R.string.teach_prompt_label, lastPrompt)
            etTeachAnswer?.setText("")
            setTeachBoxVisible(true)
            etTeachAnswer?.requestFocus()
        }

        btnCancelTeach.setOnClickListener {
            setTeachBoxVisible(false)
        }

        btnSaveTeach.setOnClickListener {
            val ans = etTeachAnswer?.text?.toString()?.trim().orEmpty()
            if (ans.isEmpty()) {
                Toast.makeText(this, R.string.toast_type_answer, Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val promptToTeach = lastPrompt
            engine.teachAndCommit(promptToTeach, ans) { ok ->
                hideActionAndTeachBars()
                if (ok) {
                    appendBubble(
                        isUser = false,
                        text = ans,
                        badge = "⚡ ENSINADO & GRAVADO NO FLASH O(1)"
                    )
                    appendSystemBadge("Pronto! Pergunte \"$promptToTeach\" de novo para testar o HIT instantâneo.")
                } else {
                    appendSystemBadge("Erro ao gravar no Flash.")
                }
            }
        }

        // Mensagem inicial de boas-vindas no chat flutuante
        appendBubble(
            isUser = false,
            text = "QI pronto no Flash! Toque no microfone ou digite abaixo. Diga \"Oi\" ou \"Como você funciona\" para testar o HIT instantâneo.",
            badge = "⚡ FLASH O(1) PRONTO"
        )

        val dm = resources.displayMetrics
        val width = (dm.widthPixels * 0.94f).toInt().coerceAtMost(dp(400))
        val params = WindowManager.LayoutParams(
            width,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = dp(32)
            @Suppress("DEPRECATION")
            softInputMode = WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
        }

        windowManager.addView(view, params)
        panelView = view
        panelParams = params
    }

    private data class ChatBubbleViews(
        val wrapper: LinearLayout?,
        val badge: TextView?,
        val body: TextView,
        val stamp: TextView?
    )

    private fun currentChatHeightDp(): Int = if (isExpanded) 280 else 135

    private fun updateSendStopButtonUi() {
        val btn = btnSendView ?: return
        if (isGenerating || isVisionGenerating) {
            btn.setBackgroundResource(R.drawable.bg_mic_active)
            btn.setImageResource(R.drawable.ic_stop)
        } else {
            btn.setBackgroundResource(R.drawable.bg_send_circle)
            btn.setImageResource(R.drawable.ic_send)
        }
    }

    private fun refreshPanelLayout() {
        panelView?.let { v ->
            v.requestLayout()
            updateViewSafe(v, panelParams)
        }
    }

    private fun setTeachBoxVisible(visible: Boolean) {
        teachBox?.visibility = if (visible) View.VISIBLE else View.GONE
        if (visible) {
            quarantineBar?.visibility = View.GONE
        }
        scrollChat?.layoutParams = scrollChat?.layoutParams?.apply {
            height = dp(if (visible) 80 else currentChatHeightDp())
        }
        refreshPanelLayout()
        scrollChatToBottom()
    }

    private fun hideActionAndTeachBars() {
        quarantineBar?.visibility = View.GONE
        teachBox?.visibility = View.GONE
        scrollChat?.layoutParams = scrollChat?.layoutParams?.apply {
            height = dp(currentChatHeightDp())
        }
        refreshPanelLayout()
    }

    private fun showActionBarForResponse(source: QiAnswerSource) {
        if (QiPrefs.isKidsModeEnabled(this)) {
            hideActionAndTeachBars()
            return
        }
        teachBox?.visibility = View.GONE
        scrollChat?.layoutParams = scrollChat?.layoutParams?.apply {
            height = dp(currentChatHeightDp())
        }
        when (source) {
            QiAnswerSource.LOYAL_STREAM -> {
                tvQuarantineTitle?.text = getString(R.string.quarantine_title)
                btnQuarantineCommit?.visibility = View.VISIBLE
                btnQuarantineTeach?.text = getString(R.string.btn_teach)
                quarantineBar?.visibility = View.VISIBLE
            }
            QiAnswerSource.QUARANTINE_MISS -> {
                tvQuarantineTitle?.text = getString(R.string.quarantine_miss_title)
                btnQuarantineCommit?.visibility = View.GONE
                btnQuarantineTeach?.text = getString(R.string.btn_teach)
                quarantineBar?.visibility = View.VISIBLE
            }
            QiAnswerSource.FLASH_HIT, QiAnswerSource.FLASH_CONTEXT_HIT, QiAnswerSource.MATH_ALU, QiAnswerSource.BASE3_FLASH -> {
                tvQuarantineTitle?.text = when (source) {
                    QiAnswerSource.MATH_ALU -> getString(R.string.quarantine_math_title)
                    QiAnswerSource.BASE3_FLASH -> getString(R.string.quarantine_base3_title)
                    else -> getString(R.string.quarantine_hit_title)
                }
                btnQuarantineCommit?.visibility = View.GONE
                btnQuarantineTeach?.text = getString(R.string.btn_reteach)
                quarantineBar?.visibility = View.VISIBLE
            }
        }
        refreshPanelLayout()
    }

    private fun tryHandleLiveStatusQuery(prompt: String): Boolean {
        val norm = prompt.lowercase()
            .replace("á", "a").replace("à", "a").replace("â", "a").replace("ã", "a")
            .replace("é", "e").replace("ê", "e").replace("í", "i")
            .replace("ó", "o").replace("ô", "o").replace("õ", "o").replace("ú", "u")
            .replace("ç", "c")
            .trim()
        val isMathLog = norm.contains("log(") || norm.contains("log10") || norm.contains("log2") || norm.contains("logaritmo")
        val hasLogWord = !isMathLog && Regex("\\blog(s)?\\b").containsMatchIn(norm)
        val hasStatusWord = Regex("\\bstatus\\b").containsMatchIn(norm)
        val isStatusIntent = (
            hasLogWord ||
            hasStatusWord ||
            norm.contains("telemetria") ||
            norm.contains("diagnostico") ||
            (norm.contains("bateria") && norm.contains("memoria"))
        )
        if (!isStatusIntent) return false

        val t0 = System.nanoTime()
        val am = getSystemService(ACTIVITY_SERVICE) as? android.app.ActivityManager
        val mi = android.app.ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val availRam = Formatter.formatShortFileSize(this, mi.availMem)
        val totalRam = Formatter.formatShortFileSize(this, mi.totalMem)
        val nativeHeap = Formatter.formatShortFileSize(this, android.os.Debug.getNativeHeapAllocatedSize())

        val battIntent = registerReceiver(null, android.content.IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = battIntent?.getIntExtra(android.os.BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = battIntent?.getIntExtra(android.os.BatteryManager.EXTRA_SCALE, 100) ?: 100
        val battPct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val tempC = (battIntent?.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
        val plugged = (battIntent?.getIntExtra(android.os.BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0

        val sf = android.os.StatFs(filesDir.absolutePath)
        val freeDisk = Formatter.formatShortFileSize(this, sf.availableBytes)
        val cpus = Runtime.getRuntime().availableProcessors()
        val reservedCpus = when {
            cpus >= 4 -> 2
            cpus == 3 -> 1
            else -> 0
        }
        val calcCpus = (cpus - reservedCpus).coerceAtLeast(1)
        val cpuDesc = if (reservedCpus >= 2) {
            "$cpus cores (CPU 0-1 livres + $calcCpus Calc)"
        } else if (reservedCpus == 1) {
            "$cpus cores (CPU 0 livre + $calcCpus Calc)"
        } else {
            "$cpus cores"
        }
        val st = latestStatus
        val flashInfo = if (st != null) {
            "${st.committedRecords} lições (${Formatter.formatShortFileSize(this, st.activeSegBytes)})"
        } else {
            "Pronto"
        }
        val visionInfo = when {
            isVisionGenerating -> "🎨 Gerando em segundo plano..."
            QiPrefs.isVisionEnabled(this) && QiVisionModule.isFullFlux2Ready() ->
                "Ativo (FLUX.2 3/3 · ${QiVisionModule.backendInfo()})"
            QiPrefs.isVisionEnabled(this) -> "Ativo (Mini · ${QiVisionModule.backendInfo()})"
            else -> "Desligado (0 B RAM)"
        }
        val us = ((System.nanoTime() - t0) / 1000L).coerceAtLeast(1L)

        val report = buildString {
            appendLine("📊 Telemetria QI em Tempo Real")
            appendLine("🔋 Bateria: ${if (battPct >= 0) "$battPct%" else "N/A"}${if (plugged) " ⚡" else ""} · ${String.format("%.1f°C", tempC)}")
            appendLine("🧠 RAM: $availRam livre / $totalRam total (Nativa: $nativeHeap)")
            appendLine("💾 Flash livre: $freeDisk · Banco O(1): $flashInfo")
            appendLine("⚙️ CPU: $cpuDesc")
            append("🎨 Vision: $visionInfo")
        }

        isGenerating = false
        updateSendStopButtonUi()
        val badge = "📊 TELEMETRIA · ${us} µs"
        tvPanelLatency?.text = badge
        appendBubble(isUser = false, text = report, badge = badge)
        scrollChatToBottom()
        return true
    }

    private fun submitPrompt(prompt: String) {
        val currentSeq = ++askSeq
        lastPrompt = prompt
        isGenerating = true
        updateSendStopButtonUi()
        hideActionAndTeachBars()
        appendBubble(isUser = true, text = prompt, badge = null)

        /* Instant O(1) live system status/log telemetry (< 1 ms, 0 B RAM!) */
        if (tryHandleLiveStatusQuery(prompt)) return

        /* Optional Base-3 Vision routing (0 B RAM when disabled!) */
        if (!QiPrefs.isKidsModeEnabled(this) &&
            QiPrefs.isVisionEnabled(this) &&
            QiVisionModule.ensureEnabledFromPrefs(this)
        ) {
            val intent = QiVisionModule.detectIntent(prompt)
            if (intent != QiVisionModule.INTENT_NONE) {
                runVisionGeneration(prompt, intent, currentSeq)
                return
            }
        }

        val placeholder = appendBubble(isUser = false, text = "Consultando Flash O(1)...", badge = "⏳ QI")
        activeStreamTextView = placeholder.body

        engine.askRealtime(
            rawPrompt = prompt,
            onStreamDelta = { partial ->
                if (currentSeq != askSeq) return@askRealtime
                placeholder.badge?.text = "🧠 MODELO LOCAL"
                activeStreamTextView?.text = partial
                tvPanelLatency?.text = getString(R.string.badge_loyal_streaming)
                scrollChatToBottom()
            },
            onComplete = { resp ->
                if (currentSeq != askSeq) return@askRealtime
                isGenerating = false
                updateSendStopButtonUi()
                val (cleanBody, certStamp) = QiSafety.splitAnswerAndStamp(resp.answer)
                placeholder.body.text = cleanBody
                if (certStamp != null) {
                    placeholder.stamp?.text = certStamp
                    placeholder.stamp?.visibility = View.VISIBLE
                }
                if (activeStreamTextView === placeholder.body) {
                    activeStreamTextView = null
                }

                when (resp.source) {
                    QiAnswerSource.FLASH_HIT -> {
                        val badgeText = getString(R.string.badge_flash_hit, resp.latencyUs)
                        tvPanelLatency?.text = if (QiPrefs.isKidsModeEnabled(this)) "🛡️ $badgeText" else badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
                    }
                    QiAnswerSource.FLASH_CONTEXT_HIT -> {
                        val badgeText = getString(R.string.badge_flash_ctx, resp.latencyUs)
                        tvPanelLatency?.text = if (QiPrefs.isKidsModeEnabled(this)) "🛡️ $badgeText" else badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_cyan))
                    }
                    QiAnswerSource.MATH_ALU -> {
                        val badgeText = getString(R.string.badge_math_alu, resp.latencyUs)
                        tvPanelLatency?.text = badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
                    }
                    QiAnswerSource.BASE3_FLASH -> {
                        val badgeText = getString(R.string.badge_base3_flash, resp.latencyUs)
                        tvPanelLatency?.text = badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_cyan))
                    }
                    QiAnswerSource.LOYAL_STREAM -> {
                        val ms = (resp.latencyUs / 1000L).coerceAtLeast(1L)
                        val badgeText = getString(R.string.badge_loyal_done, ms)
                        tvPanelLatency?.text = badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_cyan))
                    }
                    QiAnswerSource.QUARANTINE_MISS -> {
                        val badgeText = if (QiPrefs.isKidsModeEnabled(this)) {
                            "🛡️ Modo Infantil (Só Flash Certificado)"
                        } else {
                            getString(R.string.badge_quarantine)
                        }
                        tvPanelLatency?.text = badgeText
                        placeholder.badge?.text = badgeText
                        placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_amber))
                    }
                }
                showActionBarForResponse(resp.source)
                scrollChatToBottom()
            }
        )
    }

    private fun runVisionGeneration(prompt: String, intent: Int, currentSeq: Long) {
        val isVideo = (intent == QiVisionModule.INTENT_VIDEO)
        val cleanPrompt = QiVisionModule.extractCleanPrompt(prompt)
            .trim()
            .trim('"', '\'', '“', '”')
            .ifBlank { prompt.trim().trim('"', '\'', '“', '”') }
        val steps = 4
        val pLower = prompt.lowercase()
        val imgW = when {
            isVideo -> 128
            pLower.contains("512x512") || pLower.contains("512×512") || pLower.contains("512 por 512") -> 512
            pLower.contains("384x384") || pLower.contains("384×384") || pLower.contains("384 por 384") -> 384
            else -> 256
        }
        val imgH = imgW
        val frames = if (isVideo) 4 else 1

        /* Mark Vision job independently of LLM askSeq so minimizing or chatting NEVER cancels it! */
        val myVisionSeq = ++visionJobSeq
        isGenerating = false
        isVisionGenerating = true
        updateSendStopButtonUi()

        /* Expand chat panel height so both the inline image AND Save button fit without scrolling */
        if (!isExpanded) {
            scrollChat?.layoutParams = scrollChat?.layoutParams?.apply { this.height = dp(290) }
            refreshPanelLayout()
        }

        val placeholder = appendBubble(
            isUser = false,
            text = "🎨 Gerando ${if (isVideo) "vídeo ($frames frames)" else "imagem ${imgW}×${imgH}"} Base-3: \"$cleanPrompt\"...\n(Pode minimizar a bolha — aviso por notificação quando terminar!)",
            badge = "🎨 BASE-3 VISION · ${imgW}×${imgH} · Em segundo plano"
        )
        tvPanelLatency?.text = "🧠 Etapa 1/3 · Iniciando Base-3 Vision (${imgW}×${imgH})..."
        updateVisionProgressNotification(
            title = if (isVideo) "🎬 Gerando vídeo Base-3..." else "🎨 Gerando imagem ${imgW}×${imgH} Base-3...",
            detail = "Etapa 1/3 · Preparando \"$cleanPrompt\"",
            cur = 2,
            max = 100
        )

        Thread {
            val ts = System.currentTimeMillis()
            val outDir = QiVisionModule.outputDir(this)
            val targetPath = if (isVideo) {
                File(outDir, "qi_video_$ts").absolutePath
            } else {
                File(outDir, "qi_image_$ts.png").absolutePath
            }

            /* Smart RAM-aware flashStream:
             * - If >= 2.8 GB available RAM, let Linux keep the 2.7 GB DiT hot across the 4 steps
             *   instead of evicting every block 4x (saves 8.1 GB UFS reads + 100 mmap_lock stalls).
             * - Either way, close() + flushBuffers() still calls MADV_DONTNEED + munmap right at the end (0 B RAM). */
            val am = getSystemService(Context.ACTIVITY_SERVICE) as? android.app.ActivityManager
            val mi = android.app.ActivityManager.MemoryInfo()
            am?.getMemoryInfo(mi)
            val useFlashStream = (mi.availMem < 2_800_000_000L)

            var lastNotifMs = 0L
            val result = QiVisionModule.generate(
                prompt = cleanPrompt,
                outputPath = targetPath,
                width = imgW,
                height = imgH,
                steps = steps,
                frames = frames,
                threads = 0,
                seed = ts,
                flashStream = useFlashStream,
                progress = object : QiVisionModule.ProgressCallback {
                    override fun onProgress(step: Int, totalSteps: Int, stage: String): Boolean {
                        if (myVisionSeq != visionJobSeq) return true
                        val pct: Int
                        val msg: String
                        when {
                            stage.startsWith("stage1_qwen3_") -> {
                                val frac = stage.removePrefix("stage1_qwen3_")
                                pct = if (totalSteps > 0) ((step * 25) / totalSteps).coerceIn(1, 25) else 10
                                msg = "🧠 Etapa 1/3 · Qwen3 $frac ($pct%)"
                            }
                            stage.startsWith("stage1") -> {
                                pct = 2
                                msg = "🧠 Etapa 1/3 · Qwen3 Prompt..."
                            }
                            stage.startsWith("stage2_") -> {
                                /* stage2_s1/4_b7/25 -> "Passo 1/4 · Bloco 7/25" */
                                val pretty = stage.removePrefix("stage2_")
                                    .replace("s", "Passo ")
                                    .replace("_b", " · Bloco ")
                                pct = if (totalSteps > 0) (26 + (step * 64) / totalSteps).coerceIn(26, 90) else 50
                                msg = "🎨 Etapa 2/3 · FLUX.2 $pretty ($pct%)"
                            }
                            stage.startsWith("stage3") -> {
                                pct = 93
                                msg = "🖼️ Etapa 3/3 · VAE + Limpando RAM (93%)"
                            }
                            else -> {
                                pct = if (totalSteps > 0) (26 + (step * 64) / totalSteps).coerceIn(26, 90) else 50
                                msg = "🎨 Etapa 2/3 · FLUX.2 Passo $step/$totalSteps ($pct%)"
                            }
                        }
                        val now = System.currentTimeMillis()
                        val shouldNotify = (now - lastNotifMs >= 700L) || stage.startsWith("stage3")
                        if (shouldNotify) {
                            lastNotifMs = now
                            updateVisionProgressNotification(
                                title = if (isVideo) "🎬 Base-3 Vision ($pct%)" else "🎨 Base-3 Vision ($pct%)",
                                detail = msg,
                                cur = pct,
                                max = 100
                            )
                        }
                        mainHandler.post {
                            if (myVisionSeq != visionJobSeq) return@post
                            tvPanelLatency?.text = msg
                            placeholder.badge?.text = msg
                        }
                        return false
                    }
                }
            )

            mainHandler.post {
                if (myVisionSeq != visionJobSeq) return@post
                isVisionGenerating = false
                updateSendStopButtonUi()
                restoreIdleNotification()

                if (!result.ok) {
                    placeholder.badge?.text = "⚠️ BASE-3 VISION"
                    placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_amber))
                    placeholder.body.text = "Não foi possível gerar: ${result.error ?: "erro interno"}"
                    tvPanelLatency?.text = "⚠️ Vision falhou"
                    scrollChatToBottom()
                    return@post
                }

                val previewFile = if (isVideo) File("${targetPath}_000.png") else File(targetPath)
                val bmp = if (previewFile.exists()) BitmapFactory.decodeFile(previewFile.absolutePath) else null
                val totalMs = result.totalMs.toLong().coerceAtLeast(1L)
                val secLabel = if (totalMs >= 1000L) String.format("%.1fs", totalMs / 1000.0) else "${totalMs}ms"
                val stageBreakdown = if (result.textEncMs > 0.0 || result.vaeMs > 0.0) {
                    val qSec = String.format("%.1fs", (result.textEncMs / 1000.0).coerceAtLeast(0.0))
                    val dSec = String.format("%.1fs", (result.denoiseMs / 1000.0).coerceAtLeast(0.0))
                    val vSec = String.format("%.1fs", (result.vaeMs / 1000.0).coerceAtLeast(0.0))
                    " (Q:$qSec D:$dSec V:$vSec)"
                } else {
                    ""
                }
                val badgeDone = "🎨 BASE-3 VISION · ${imgW}×${imgH} · $secLabel$stageBreakdown · 🧹 RAM limpa"

                tvPanelLatency?.text = badgeDone
                placeholder.badge?.text = badgeDone
                placeholder.badge?.setTextColor(ContextCompat.getColor(this, R.color.qi_emerald))
                placeholder.body.text = if (isVideo) {
                    "Pronto! $frames frames gerados ($cleanPrompt)."
                } else {
                    "Pronto! \"$cleanPrompt\""
                }

                val wrapper = placeholder.wrapper
                if (wrapper != null && bmp != null) {
                    val iv = ImageView(this).apply {
                        setImageBitmap(bmp)
                        adjustViewBounds = true
                        scaleType = ImageView.ScaleType.FIT_CENTER
                        layoutParams = LinearLayout.LayoutParams(dp(196), dp(196)).apply {
                            topMargin = dp(6)
                        }
                    }
                    wrapper.addView(iv)

                    val btnDownload = Button(this).apply {
                        text = "💾 Baixar / Salvar na Galeria"
                        isAllCaps = false
                        textSize = 12f
                        setTextColor(0xFFFFFFFF.toInt())
                        setBackgroundResource(R.drawable.bg_btn_emerald)
                        layoutParams = LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.MATCH_PARENT,
                            dp(34)
                        ).apply {
                            topMargin = dp(6)
                        }
                        setOnClickListener {
                            val saved = QiVisionModule.saveImageToGallery(
                                this@QiOverlayService,
                                previewFile,
                                "qi_vision_$ts.png"
                            )
                            if (saved != null) {
                                text = "✅ Salvo em $saved"
                                isEnabled = false
                                Toast.makeText(
                                    this@QiOverlayService,
                                    "📸 Imagem salva na Galeria ($saved)!",
                                    Toast.LENGTH_LONG
                                ).show()
                            } else {
                                Toast.makeText(
                                    this@QiOverlayService,
                                    "Erro ao salvar imagem na Galeria.",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    }
                    wrapper.addView(btnDownload)
                }
                scrollChatToBottom()

                /* Dispara notificação de conclusão com prévia da foto! */
                postVisionDoneNotification(isVideo, cleanPrompt, totalMs, bmp)
            }
        }.start()
    }

    private fun appendBubble(isUser: Boolean, text: String, badge: String?): ChatBubbleViews {
        val container = chatContainer ?: return ChatBubbleViews(null, null, TextView(this), null)
        val wrapper = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                gravity = if (isUser) Gravity.END else Gravity.START
                topMargin = dp(6)
                bottomMargin = dp(2)
            }
            layoutParams = lp
            setPadding(dp(12), dp(8), dp(12), dp(8))
            setBackgroundResource(
                if (isUser) R.drawable.bg_msg_user else R.drawable.bg_msg_qi
            )
        }

        var tvBadge: TextView? = null
        if (!badge.isNullOrEmpty()) {
            tvBadge = TextView(this).apply {
                this.text = badge
                textSize = 10f
                setTextColor(ContextCompat.getColor(this@QiOverlayService, R.color.qi_cyan))
            }
            wrapper.addView(tvBadge)
        }

        val tvBody = TextView(this).apply {
            this.text = text
            textSize = 14f
            setTextColor(ContextCompat.getColor(this@QiOverlayService, R.color.qi_text_primary))
            maxWidth = dp(280)
        }
        wrapper.addView(tvBody)

        var tvStamp: TextView? = null
        if (!isUser) {
            tvStamp = TextView(this).apply {
                textSize = 10.5f
                setTextColor(ContextCompat.getColor(this@QiOverlayService, R.color.qi_amber))
                setPadding(0, dp(4), 0, 0)
                maxWidth = dp(280)
                visibility = View.GONE
            }
            wrapper.addView(tvStamp)
        }

        container.addView(wrapper)
        scrollChatToBottom()
        return ChatBubbleViews(wrapper, tvBadge, tvBody, tvStamp)
    }

    private fun appendSystemBadge(text: String) {
        val container = chatContainer ?: return
        val tv = TextView(this).apply {
            this.text = text
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(this@QiOverlayService, R.color.qi_emerald))
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }
        container.addView(tv)
        scrollChatToBottom()
    }

    private fun scrollChatToBottom() {
        val sc = scrollChat ?: return
        val doScroll = Runnable {
            val child = chatContainer
            if (child != null) {
                sc.scrollTo(0, child.bottom)
            }
            sc.fullScroll(View.FOCUS_DOWN)
        }
        sc.post(doScroll)
        sc.postDelayed(doScroll, 80L)
    }

    private fun destroySpeechRecognizerSafe() {
        try {
            speechRecognizer?.cancel()
            speechRecognizer?.destroy()
        } catch (_: Exception) {
        }
        speechRecognizer = null
    }

    private fun toggleVoiceListening() {
        if (isListening) {
            /* Se o usuário tocar no microfone enquanto está falando e já tem parcial, envia! */
            val spoken = lastPartialSpeech.trim()
            stopVoiceListening()
            if (spoken.isNotEmpty()) {
                etInput?.setText("")
                submitPrompt(spoken)
            }
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            Toast.makeText(this, R.string.toast_need_mic, Toast.LENGTH_LONG).show()
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, R.string.toast_no_stt, Toast.LENGTH_LONG).show()
            return
        }

        engine.stopSpeaking()
        /* Garante FGS tipo microphone ativo no Android 14/15 (HyperOS/MIUI silencia mic sem isso!) */
        if (!isVisionGenerating) {
            startForegroundSafe()
        }

        /* Sempre recria o SpeechRecognizer para evitar travamento silencioso no MIUI/HyperOS */
        destroySpeechRecognizerSafe()
        lastPartialSpeech = ""
        isListening = true
        tvPanelLatency?.text = "🎤 Abrindo microfone..."
        updateMicButtonUi()
        updateBubbleVisualState()

        val recognizer = try {
            SpeechRecognizer.createSpeechRecognizer(this)
        } catch (e: Exception) {
            isListening = false
            tvPanelLatency?.text = "🎤 Falha ao abrir voz"
            updateMicButtonUi()
            updateBubbleVisualState()
            return
        }

        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                isListening = true
                tvPanelLatency?.text = getString(R.string.badge_listening)
                updateMicButtonUi()
                updateBubbleVisualState()
            }

            override fun onBeginningOfSpeech() {
                tvPanelLatency?.text = "🎤 Ouvindo..."
            }

            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}

            override fun onEndOfSpeech() {
                isListening = false
                tvPanelLatency?.text = "🎤 Transcrevendo..."
                updateMicButtonUi()
                updateBubbleVisualState()
            }

            override fun onError(error: Int) {
                isListening = false
                updateMicButtonUi()
                updateBubbleVisualState()
                destroySpeechRecognizerSafe()

                /* Se já captou texto parcial antes do timeout, usa em vez de jogar fora! */
                val fallback = lastPartialSpeech.trim()
                lastPartialSpeech = ""
                if (fallback.isNotEmpty() &&
                    (error == SpeechRecognizer.ERROR_NO_MATCH ||
                        error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
                ) {
                    etInput?.setText("")
                    submitPrompt(fallback)
                    return
                }

                tvPanelLatency?.text = when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH,
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "🎤 Nenhuma fala captada"
                    SpeechRecognizer.ERROR_AUDIO -> "🎤 Microfone ocupado/sem áudio"
                    SpeechRecognizer.ERROR_NETWORK,
                    SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "🎤 Sem rede p/ voz (verifique pacote offline)"
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "🎤 Sem permissão de microfone"
                    else -> "🎤 Erro de voz (#$error)"
                }
            }

            override fun onResults(results: Bundle?) {
                isListening = false
                updateMicButtonUi()
                updateBubbleVisualState()
                val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                val spoken = matches?.firstOrNull()?.trim().orEmpty().ifBlank { lastPartialSpeech.trim() }
                lastPartialSpeech = ""
                destroySpeechRecognizerSafe()
                if (spoken.isNotEmpty()) {
                    etInput?.setText("")
                    submitPrompt(spoken)
                } else {
                    tvPanelLatency?.text = "🎤 Nenhuma fala captada"
                }
            }

            override fun onPartialResults(partialResults: Bundle?) {
                val partial = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    .orEmpty()
                if (partial.isNotEmpty()) {
                    lastPartialSpeech = partial
                    etInput?.setText(partial)
                    etInput?.setSelection(partial.length)
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        speechRecognizer = recognizer

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, packageName)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "pt-BR")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "pt-BR")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1500L)
        }
        try {
            recognizer.startListening(intent)
        } catch (e: Exception) {
            isListening = false
            tvPanelLatency?.text = "🎤 Erro ao iniciar voz"
            updateMicButtonUi()
            updateBubbleVisualState()
            destroySpeechRecognizerSafe()
        }
    }

    private fun stopVoiceListening() {
        isListening = false
        lastPartialSpeech = ""
        try {
            speechRecognizer?.stopListening()
        } catch (_: Exception) {
        }
        destroySpeechRecognizerSafe()
        updateMicButtonUi()
        updateBubbleVisualState()
    }

    private fun updateMicButtonUi() {
        btnMic?.setBackgroundResource(
            if (isListening) R.drawable.bg_mic_active else R.drawable.bg_icon_circle
        )
    }

    private fun updateMuteButtonUi() {
        val enabled = QiPrefs.isTtsEnabled(this)
        btnMute?.setImageResource(
            if (enabled) R.drawable.ic_volume_on else R.drawable.ic_volume_off
        )
    }

    private fun updateBubbleVisualState() {
        val dot = bubbleStatusDot ?: return
        val res = when {
            isListening -> R.drawable.dot_listening
            isSpeaking -> R.drawable.dot_speaking
            else -> R.drawable.dot_ready
        }
        dot.setBackgroundResource(res)
    }

    override fun onSpeakingChanged(speaking: Boolean) {
        isSpeaking = speaking
        updateBubbleVisualState()
    }

    override fun onStatusChanged(status: QiStatus) {
        latestStatus = status
        bindStatusToPanel(status)
    }

    private fun bindStatusToPanel(status: QiStatus) {
        val sizeStr = Formatter.formatShortFileSize(this, status.activeSegBytes)
        tvPanelQiSize?.text = getString(R.string.panel_qi_size_fmt, status.committedRecords, sizeStr)
        pbPanelFlash?.progress = status.fillPercent.coerceAtLeast(if (status.committedRecords > 0) 3 else 0)
    }

    private fun updateViewSafe(view: View?, params: WindowManager.LayoutParams?) {
        if (view != null && params != null && view.isAttachedToWindow) {
            try {
                windowManager.updateViewLayout(view, params)
            } catch (_: Exception) {
            }
        }
    }

    private fun removeViewSafe(view: View?) {
        if (view != null && view.isAttachedToWindow) {
            try {
                windowManager.removeView(view)
            } catch (_: Exception) {
            }
        }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()
}
