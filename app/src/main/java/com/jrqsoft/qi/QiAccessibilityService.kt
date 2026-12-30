package com.jrqsoft.qi

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import java.util.Locale
import kotlin.math.abs

data class ScreenReadResult(
    val packageName: String,
    val latestMessage: String,
    val hasInputBox: Boolean
)

data class ScreenSendResult(
    val ok: Boolean,
    val detail: String
)

/**
 * Agente de Tela real do QI (v0.3.0) via AccessibilityService oficial do Android:
 *  - Ignora a própria janela flutuante (`com.jrqsoft.qi`) e lê a janela do app aberto por baixo
 *  - Extrai a última mensagem recebida na conversa (WhatsApp, Messenger, Gemini, Telegram, Web/Chrome)
 *  - Preenche o campo de texto (`ACTION_SET_TEXT` com fallback `Clipboard + ACTION_PASTE`)
 *  - Toca no botão de Enviar (`ACTION_CLICK`, heurística lateral, `ACTION_IME_ENTER` ou gesto real)
 *  - Suporta Modo Conversa Ao Vivo (IA <-> IA) com debounce de estabilização para aguardar streaming terminar
 */
class QiAccessibilityService : AccessibilityService() {

    interface ScreenWatcher {
        fun onStableIncomingMessage(packageName: String, message: String)
    }

    companion object {
        private const val TAG = "QiAccessibility"
        private const val OWN_PACKAGE = "com.jrqsoft.qi"

        @Volatile
        var instance: QiAccessibilityService? = null
            private set

        @Volatile
        var watcher: ScreenWatcher? = null

        @Volatile
        var isLiveWatchActive: Boolean = false

        fun isConnected(): Boolean = instance != null
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val recentSentNormalized = ArrayDeque<String>()
    private val recentSeenNormalized = ArrayDeque<String>()

    @Volatile
    private var lastCandidateText: String = ""

    @Volatile
    private var lastCandidatePackage: String = ""

    @Volatile
    private var lastSentTimestampMs: Long = 0L

    private val stableCheckRunnable = Runnable {
        if (!isLiveWatchActive) return@Runnable
        val now = System.currentTimeMillis()
        if (now - lastSentTimestampMs < 2800L) return@Runnable

        val read = readLatestMessageFromTargetApp(skipRecentlySent = true) ?: return@Runnable
        val norm = normalizeForCompare(read.latestMessage)
        if (norm.length < 3) return@Runnable
        if (isSentByQi(norm) || isAlreadySeen(norm)) return@Runnable

        // Só dispara se o texto já estabilizou (igual ao último snapshot antes do debounce)
        if (norm == normalizeForCompare(lastCandidateText) && read.packageName == lastCandidatePackage) {
            markSeen(norm)
            watcher?.onStableIncomingMessage(read.packageName, read.latestMessage)
        } else {
            // Ainda está mudando (ex: outra IA fazendo streaming!) -> agenda mais 1.8s
            lastCandidateText = read.latestMessage
            lastCandidatePackage = read.packageName
            scheduleStabilityCheck(1800L)
        }
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        Log.i(TAG, "QI Accessibility Service connected")
    }

    override fun onInterrupt() {
        mainHandler.removeCallbacks(stableCheckRunnable)
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(stableCheckRunnable)
        if (instance === this) instance = null
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (!isLiveWatchActive || event == null) return
        val pkg = event.packageName?.toString().orEmpty()
        if (pkg.isEmpty() || pkg == OWN_PACKAGE || pkg == "com.android.systemui") return

        val now = System.currentTimeMillis()
        if (now - lastSentTimestampMs < 2500L) return

        val read = readLatestMessageFromTargetApp(skipRecentlySent = true) ?: return
        val norm = normalizeForCompare(read.latestMessage)
        if (norm.length < 3 || isSentByQi(norm) || isAlreadySeen(norm)) return

        lastCandidateText = read.latestMessage
        lastCandidatePackage = read.packageName
        // Debounce de 2.2s para garantir que uma IA em streaming terminou de responder
        scheduleStabilityCheck(2200L)
    }

    private fun scheduleStabilityCheck(delayMs: Long) {
        mainHandler.removeCallbacks(stableCheckRunnable)
        mainHandler.postDelayed(stableCheckRunnable, delayMs)
    }

    fun startLiveWatch(initialSkipCurrent: Boolean = true) {
        isLiveWatchActive = true
        if (initialSkipCurrent) {
            val cur = readLatestMessageFromTargetApp(skipRecentlySent = false)
            if (cur != null) {
                markSeen(normalizeForCompare(cur.latestMessage))
            }
        }
    }

    fun stopLiveWatch() {
        isLiveWatchActive = false
        mainHandler.removeCallbacks(stableCheckRunnable)
    }

    fun noteQiSentMessage(text: String) {
        lastSentTimestampMs = System.currentTimeMillis()
        val norm = normalizeForCompare(text)
        if (norm.isNotEmpty()) {
            synchronized(recentSentNormalized) {
                if (recentSentNormalized.size >= 12) recentSentNormalized.removeFirst()
                recentSentNormalized.addLast(norm)
            }
            markSeen(norm)
        }
    }

    private fun markSeen(norm: String) {
        if (norm.isEmpty()) return
        synchronized(recentSeenNormalized) {
            if (!recentSeenNormalized.contains(norm)) {
                if (recentSeenNormalized.size >= 16) recentSeenNormalized.removeFirst()
                recentSeenNormalized.addLast(norm)
            }
        }
    }

    private fun isSentByQi(norm: String): Boolean {
        if (norm.isEmpty()) return false
        synchronized(recentSentNormalized) {
            return recentSentNormalized.any { sent ->
                sent == norm ||
                    (norm.length >= 16 && sent.contains(norm)) ||
                    (sent.length >= 16 && norm.contains(sent))
            }
        }
    }

    private fun isAlreadySeen(norm: String): Boolean {
        synchronized(recentSeenNormalized) {
            return recentSeenNormalized.contains(norm)
        }
    }

    private fun normalizeForCompare(s: String): String =
        s.lowercase(Locale.ROOT)
            .replace(Regex("\\s+"), " ")
            .trim()

    /**
     * Encontra a janela do aplicativo real aberto por baixo do overlay do QI.
     */
    private fun findTargetAppRoot(): Pair<String, AccessibilityNodeInfo>? {
        val allWindows = try {
            windows
        } catch (_: Exception) {
            null
        }
        if (!allWindows.isNullOrEmpty()) {
            var bestRoot: AccessibilityNodeInfo? = null
            var bestPkg = ""
            var bestLayer = Int.MIN_VALUE

            for (w in allWindows) {
                if (w.type != AccessibilityWindowInfo.TYPE_APPLICATION) continue
                val root = w.root ?: continue
                val pkg = root.packageName?.toString().orEmpty()
                if (pkg.isEmpty() || pkg == OWN_PACKAGE || pkg == "com.android.systemui") continue
                if (pkg.contains("launcher", ignoreCase = true) && bestRoot != null) continue

                if (w.layer >= bestLayer) {
                    bestLayer = w.layer
                    bestRoot = root
                    bestPkg = pkg
                }
            }
            if (bestRoot != null) {
                return bestPkg to bestRoot
            }
        }

        val fallback = rootInActiveWindow ?: return null
        val pkg = fallback.packageName?.toString().orEmpty()
        if (pkg.isEmpty() || pkg == OWN_PACKAGE || pkg == "com.android.systemui") return null
        return pkg to fallback
    }

    private data class TextCandidate(
        val text: String,
        val rect: Rect
    )

    /**
     * Lê a última mensagem visível do chat aberto por baixo do QI.
     */
    fun readLatestMessageFromTargetApp(skipRecentlySent: Boolean = false): ScreenReadResult? {
        val (pkg, root) = findTargetAppRoot() ?: return null
        val dm = resources.displayMetrics
        val screenH = dm.heightPixels
        val inputNode = findBottomEditableNode(root)
        val inputRect = Rect()
        val hasInput = if (inputNode != null) {
            inputNode.getBoundsInScreen(inputRect)
            true
        } else {
            false
        }
        val maxMessageBottom = if (hasInput && inputRect.top > dp(120)) {
            inputRect.top - dp(6)
        } else {
            (screenH * 0.86f).toInt()
        }
        val minMessageTop = (screenH * 0.08f).toInt()

        val candidates = mutableListOf<TextCandidate>()
        collectMessageCandidates(root, minMessageTop, maxMessageBottom, candidates)

        if (candidates.isEmpty()) {
            return null
        }

        // Ordena de baixo para cima (mais recente no chat primeiro)
        candidates.sortWith(compareByDescending<TextCandidate> { it.rect.bottom }.thenByDescending { it.text.length })

        val chosen = candidates.firstOrNull { cand ->
            val norm = normalizeForCompare(cand.text)
            if (skipRecentlySent && isSentByQi(norm)) return@firstOrNull false
            true
        } ?: candidates.first()

        return ScreenReadResult(
            packageName = pkg,
            latestMessage = chosen.text,
            hasInputBox = hasInput
        )
    }

    private fun collectMessageCandidates(
        node: AccessibilityNodeInfo?,
        minTop: Int,
        maxBottom: Int,
        out: MutableList<TextCandidate>
    ) {
        if (node == null) return
        if (!node.isVisibleToUser) return
        if (node.isEditable) return

        val rawText = node.text?.toString()?.trim().orEmpty()
        if (rawText.isNotEmpty()) {
            val r = Rect()
            node.getBoundsInScreen(r)
            if (r.width() > dp(20) && r.height() > dp(10) &&
                r.top >= minTop && r.bottom <= maxBottom
            ) {
                if (!isUiChromeNoise(rawText)) {
                    out.add(TextCandidate(rawText, r))
                }
            }
        }

        val count = node.childCount
        for (i in 0 until count) {
            collectMessageCandidates(node.getChild(i), minTop, maxBottom, out)
        }
    }

    private fun isUiChromeNoise(text: String): Boolean {
        val t = text.trim()
        if (t.length < 3) return true
        val lower = t.lowercase(Locale.ROOT)
        // Horários (ex: "17:05", "09:42") e datas curtas
        if (Regex("^\\d{1,2}:\\d{2}(\\s?(am|pm))?$").matches(lower)) return true
        if (Regex("^\\d{1,2}/\\d{1,2}(/\\d{2,4})?$").matches(lower)) return true
        val exactIgnore = setOf(
            "mensagem", "digite uma mensagem", "escreva uma mensagem", "ask anything",
            "pergunte ao gemini", "pergunte qualquer coisa", "enviar", "send",
            "hoje", "ontem", "online", "digitando...", "escrevendo...", "visto",
            "enviado", "entregue", "lido", "novo chat", "buscar", "pesquisar",
            "compartilhar", "copiar", "mais opções", "voltar", "fechar", "ok", "sim", "não"
        )
        if (exactIgnore.contains(lower)) return true
        return false
    }

    /**
     * Cola/digita a resposta na caixa de texto do app aberto embaixo e toca no botão Enviar.
     */
    fun sendReplyToTargetApp(replyText: String, onDone: (ScreenSendResult) -> Unit) {
        val clean = QiSafety.stripCertStampForSpeech(replyText).trim()
        if (clean.isEmpty()) {
            onDone(ScreenSendResult(false, "Resposta vazia para enviar."))
            return
        }

        val target = findTargetAppRoot()
        if (target == null) {
            onDone(ScreenSendResult(false, "Nenhum app de chat encontrado por baixo do QI."))
            return
        }
        val (pkg, root) = target
        val inputNode = findBottomEditableNode(root)
        if (inputNode == null) {
            onDone(ScreenSendResult(false, "Não encontrei a caixa de texto em $pkg."))
            return
        }

        val inputRect = Rect()
        inputNode.getBoundsInScreen(inputRect)

        // 1. Foca e preenche o campo de mensagem
        inputNode.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        inputNode.performAction(AccessibilityNodeInfo.ACTION_CLICK)

        val setArgs = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, clean)
        }
        var filled = inputNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, setArgs)

        if (!filled) {
            // Fallback para WebViews / campos React onde ACTION_SET_TEXT falha: Clipboard + PASTE
            try {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("QI", clean))
                filled = inputNode.performAction(AccessibilityNodeInfo.ACTION_PASTE)
            } catch (e: Exception) {
                Log.w(TAG, "Paste fallback failed: ${e.message}")
            }
        }

        if (!filled) {
            onDone(ScreenSendResult(false, "O app $pkg bloqueou o preenchimento automático."))
            return
        }

        noteQiSentMessage(clean)

        // 2. Aguarda 260ms para o botão Microfone virar botão Enviar no app de chat
        mainHandler.postDelayed({
            val refreshed = findTargetAppRoot()
            val freshRoot = refreshed?.second ?: root
            val sendBtn = findSendButtonNode(freshRoot, inputRect)

            if (sendBtn != null) {
                val clicked = sendBtn.performAction(AccessibilityNodeInfo.ACTION_CLICK)
                if (clicked) {
                    noteQiSentMessage(clean)
                    onDone(ScreenSendResult(true, "📤 Enviado em $pkg!"))
                    return@postDelayed
                }
                // Fallback: gesto de toque real nas coordenadas do botão Enviar
                val btnRect = Rect()
                sendBtn.getBoundsInScreen(btnRect)
                if (!btnRect.isEmpty) {
                    dispatchRealTap(btnRect.exactCenterX(), btnRect.exactCenterY()) { ok ->
                        noteQiSentMessage(clean)
                        onDone(
                            if (ok) ScreenSendResult(true, "📤 Enviado por toque real em $pkg!")
                            else ScreenSendResult(false, "Texto preenchido em $pkg, mas o toque no Enviar falhou.")
                        )
                    }
                    return@postDelayed
                }
            }

            // Fallback: ação IME Enter (API 30+)
            val freshInput = findBottomEditableNode(freshRoot)
            if (freshInput != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val sentEnter = freshInput.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
                if (sentEnter) {
                    noteQiSentMessage(clean)
                    onDone(ScreenSendResult(true, "📤 Enviado via Enter em $pkg!"))
                    return@postDelayed
                }
            }

            onDone(ScreenSendResult(false, "Texto preenchido em $pkg — toque no Enviar do chat (botão não identificado)."))
        }, 260L)
    }

    private fun findBottomEditableNode(root: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        if (root == null) return null
        val list = mutableListOf<Pair<AccessibilityNodeInfo, Rect>>()
        collectEditableNodes(root, list)
        if (list.isEmpty()) return null
        list.sortByDescending { it.second.bottom }
        return list.first().first
    }

    private fun collectEditableNodes(
        node: AccessibilityNodeInfo?,
        out: MutableList<Pair<AccessibilityNodeInfo, Rect>>
    ) {
        if (node == null || !node.isVisibleToUser) return
        val cls = node.className?.toString().orEmpty()
        val isInput = node.isEditable ||
            cls.endsWith("EditText") ||
            cls.endsWith("AutoCompleteTextView")
        if (isInput && node.isEnabled) {
            val r = Rect()
            node.getBoundsInScreen(r)
            if (r.width() > dp(36) && r.height() > dp(16)) {
                out.add(node to r)
            }
        }
        val count = node.childCount
        for (i in 0 until count) {
            collectEditableNodes(node.getChild(i), out)
        }
    }

    private fun findSendButtonNode(root: AccessibilityNodeInfo?, inputRect: Rect): AccessibilityNodeInfo? {
        if (root == null) return null
        val keywords = listOf(
            "enviar", "send", "mandar", "submit", "responder", "postar",
            "send_button", "btn_send", "chat_send", "send_message", "arrow_up"
        )
        val dm = resources.displayMetrics
        val minY = (dm.heightPixels * 0.30f).toInt()

        var bestKeywordNode: AccessibilityNodeInfo? = null
        var bestKeywordScore = Int.MIN_VALUE

        var bestRightOfInputNode: AccessibilityNodeInfo? = null
        var bestRightX = Int.MIN_VALUE

        fun walk(node: AccessibilityNodeInfo?) {
            if (node == null || !node.isVisibleToUser) return
            if (!node.isEditable && node.isEnabled) {
                val clickableTarget = findClickableSelfOrParent(node)
                if (clickableTarget != null && clickableTarget.isVisibleToUser && clickableTarget.isEnabled) {
                    val r = Rect()
                    clickableTarget.getBoundsInScreen(r)
                    if (!r.isEmpty && r.bottom >= minY && r.width() <= dp(140) && r.height() <= dp(120)) {
                        val desc = node.contentDescription?.toString()?.lowercase(Locale.ROOT).orEmpty()
                        val txt = node.text?.toString()?.lowercase(Locale.ROOT).orEmpty()
                        val resId = node.viewIdResourceName?.lowercase(Locale.ROOT).orEmpty()
                        val combined = "$desc $txt $resId"

                        if (keywords.any { combined.contains(it) }) {
                            val distY = abs(r.centerY() - inputRect.centerY())
                            val score = 10000 - distY + r.right
                            if (score > bestKeywordScore) {
                                bestKeywordScore = score
                                bestKeywordNode = clickableTarget
                            }
                        }

                        // Heurística lateral: botão clicável logo à direita da caixa de texto
                        if (!inputRect.isEmpty &&
                            abs(r.centerY() - inputRect.centerY()) <= dp(72) &&
                            r.left >= inputRect.right - dp(28) &&
                            r.right >= bestRightX
                        ) {
                            bestRightX = r.right
                            bestRightOfInputNode = clickableTarget
                        }
                    }
                }
            }
            val count = node.childCount
            for (i in 0 until count) {
                walk(node.getChild(i))
            }
        }

        walk(root)
        return bestKeywordNode ?: bestRightOfInputNode
    }

    private fun findClickableSelfOrParent(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        if (node.isClickable) return node
        val parent = node.parent ?: return null
        if (parent.isClickable && !parent.isEditable) return parent
        return null
    }

    private fun dispatchRealTap(x: Float, y: Float, onResult: (Boolean) -> Unit) {
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 60L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        val dispatched = dispatchGesture(gesture, object : GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) {
                onResult(true)
            }

            override fun onCancelled(gestureDescription: GestureDescription?) {
                onResult(false)
            }
        }, mainHandler)
        if (!dispatched) onResult(false)
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()
}
