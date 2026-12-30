package com.jrqsoft.qi

import java.security.MessageDigest

/**
 * Proteção familiar & Modo Infantil:
 *  - Hash SHA-256 para PIN dos pais (4 dígitos)
 *  - Filtro determinístico local de proteção antes de exibir texto ou falar via QIAU
 *  - Separação limpa entre texto falado (TTS) e carimbo de certificação (🏅 ...)
 */
object QiSafety {

    const val CERT_MARKER = "\n\n🏅 "

    // Palavras explícitas/adultas bloqueadas quando o Modo Infantil ou filtro familiar estiver ativo
    private val BLOCKED_TERMS = listOf(
        "putaria", "sacanagem", "porno", "pornografia", "sexo explícito", "sexo explicito",
        "caralho", "porra", "buceta", "xoxota", "piroca", "pau no cu", "foda-se", "vai se foder",
        "filho da puta", "prostituta", "estupro", "suicídio", "suicidio", "como fazer bomba",
        "matar alguém", "matar alguem"
    )

    fun hashPin(pin: String): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest("qi-kids-salt:${pin.trim()}".toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { "%02x".format(it) }
    }

    fun isSafeForFamily(text: String): Boolean {
        val lower = text.lowercase()
        for (term in BLOCKED_TERMS) {
            if (lower.contains(term)) return false
        }
        return true
    }

    /** Remove o rodapé do carimbo 🏅 e símbolos Markdown antes de mandar para o TTS. */
    fun stripCertStampForSpeech(text: String): String {
        val idx = text.indexOf("🏅")
        val base = if (idx >= 0) text.substring(0, idx) else text
        return base
            .replace(Regex("[#*_`~|]+"), " ")
            .replace(Regex("-{2,}"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    /** Separa o corpo da resposta e o carimbo certificado (se houver). */
    fun splitAnswerAndStamp(fullText: String): Pair<String, String?> {
        val idx = fullText.indexOf("🏅")
        return if (idx >= 0) {
            val body = fullText.substring(0, idx).trim()
            val stamp = fullText.substring(idx).trim()
            body to stamp
        } else {
            fullText to null
        }
    }
}
