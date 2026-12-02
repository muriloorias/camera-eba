"""
Câmera com detecção de:
  - Seres humanos (esqueleto do corpo + caixa ao redor de cada pessoa)
  - Sinais com a mão (joinha, paz, mão aberta, punho, apontar, "eu te amo"...)
  - Sinais com a cabeça (SIM = acenar, NÃO = balançar, inclinar, olhar para os lados)
  - Sinal de PERGUNTA: mostre a mão aberta para a câmera (em qualquer posição)
    e segure por ~1 segundo. O programa passa a ouvir o microfone e transforma
    a fala em texto (para de ouvir sozinho quando você fica em silêncio).

Requisitos:  pip install opencv-python mediapipe sounddevice numpy SpeechRecognition
(o reconhecimento de fala usa o serviço gratuito do Google: precisa de internet)
Os modelos (.task) são baixados automaticamente na primeira execução,
para a pasta "modelos" ao lado deste arquivo.

Aperte "q" para sair.
"""

import json
import math
import os
import random
import re
import subprocess
import tempfile
import uuid
from datetime import datetime
import threading
import time
import unicodedata
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------
FONTE_CAMERA = 0  # 0 = primeira webcam
# câmera IP: FONTE_CAMERA = "rtsp://usuario:senha@IP:554/caminho"
ESPELHAR = True  # espelha a imagem (modo "selfie"), mais natural na webcam
MAX_PESSOAS = 2
MAX_MAOS = 2

# Sinal de pergunta + fala
SEGURAR_PERGUNTA_S = 2.0   # tempo com a mão aberta para disparar
IDIOMA_FALA = "pt-BR"
TAXA_AUDIO = 16000         # Hz
MAX_FALA_S = 15            # tempo máximo de gravação
ESPERA_INICIO_S = 5        # desiste se ninguém falar nesse tempo
SILENCIO_FIM_S = 1.2       # silêncio que encerra a gravação
MOSTRAR_TEXTO_S = 10       # quanto tempo o texto transcrito fica na tela
# Cada pergunta transcrita vira uma linha JSON neste arquivo (para enviar a uma API depois)
ARQUIVO_PERGUNTAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perguntas.jsonl")
# Cada pergunta transcrita é enviada (POST JSON {"question": ...}) para esta API
URL_API_PERGUNTA = "http://localhost:8080/ai/ask"
TIMEOUT_API_S = 180       # o modelo local (LM Studio) pode levar minutos em respostas longas
# Instrução enviada junto com a pergunta para a IA responder de forma curta (vai ser falada)
INSTRUCAO_RESPOSTA = ("Responda em português, de forma bem curta e direta, em no máximo "
                      "2 ou 3 frases simples, sem listas, tabelas ou fórmulas, "
                      "pois a resposta será lida em voz alta.")
# A resposta da API ("answer") é falada com a voz do Windows (SAPI)
FALAR_RESPOSTA = True
VOZ_FALA = "Daniel"        # voz masculina pt-BR; se não existir, usa qualquer voz pt-BR
VELOCIDADE_FALA = 1        # de -10 (bem devagar) a 10 (bem rápido)
# As respostas ficam numeradas em ordem de chamada (1, 2, 3...) e podem ser lidas com
#   GET http://<ip deste PC>:PORTA_RESPOSTAS/resposta      -> todas, em ordem
#   GET http://<ip deste PC>:PORTA_RESPOSTAS/resposta/2    -> só a resposta número 2
#   GET http://<ip deste PC>:PORTA_RESPOSTAS/resposta/ultima -> a mais recente
PORTA_RESPOSTAS = 7050

PASTA_MODELOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")
URL_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELOS = {
    "pose": URL_BASE + "/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "gestos": URL_BASE + "/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
    "rosto": URL_BASE + "/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

# Tradução dos gestos reconhecidos pelo modelo
GESTOS_PT = {
    "Thumb_Up": "Joinha (positivo)",
    "Thumb_Down": "Polegar para baixo (negativo)",
    "Open_Palm": "Mao aberta (oi / pare)",
    "Closed_Fist": "Punho fechado",
    "Pointing_Up": "Apontando para cima",
    "Victory": "Paz / V",
    "ILoveYou": "Eu te amo",
}

# Frases pré-programadas faladas quando um gesto é feito (e segurado por SEGURAR_GESTO_S).
# Se houver mais de uma frase, uma delas é sorteada. Para desligar um gesto, apague a linha.
# "Open_Palm" fica de fora porque é o sinal de pergunta.
# "SIM" / "NAO" são os sinais com a cabeça (acenar / balançar).
FALAR_GESTOS = True
SEGURAR_GESTO_S = 0.8      # tempo segurando o gesto para ele falar
INTERVALO_GESTO_S = 6.0    # não repete a frase do mesmo gesto antes desse tempo
FRASES_GESTOS = {
    "Thumb_Up": ["Joinha! Valeu!", "Beleza, tudo certo!", "Show de bola!"],
    "Thumb_Down": ["Poxa, que pena.", "Ih, não gostou? Vamos melhorar."],
    "Victory": ["Paz e amor!", "Tô de boa!"],
    "ILoveYou": ["Eu também te amo!", "Que fofo! Obrigado!"],
    "Pointing_Up": ["Opa, tive uma ideia!", "Olha lá em cima!"],
    "Closed_Fist": ["Força!", "Vamos com tudo!"],
    "SIM": ["Combinado!", "Entendido."],
    "NAO": ["Tudo bem, sem problemas.", "Ok, deixa pra lá."],
}

# Conexões do esqueleto do corpo (índices dos pontos do PoseLandmarker)
CONEXOES_CORPO = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),   # ombros e braços
    (11, 23), (12, 24), (23, 24),                        # tronco
    (23, 25), (25, 27), (24, 26), (26, 28),              # pernas
    (27, 31), (28, 32), (15, 19), (16, 20),              # pés e mãos
    (0, 11), (0, 12),                                    # cabeça aos ombros
]

# Conexões da mão (21 pontos)
CONEXOES_MAO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# Cores (BGR)
VERDE = (0, 220, 0)
AZUL = (255, 160, 0)
AMARELO = (0, 220, 255)
VERMELHO = (0, 0, 255)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def baixar_modelos():
    os.makedirs(PASTA_MODELOS, exist_ok=True)
    caminhos = {}
    for nome, url in MODELOS.items():
        caminho = os.path.join(PASTA_MODELOS, os.path.basename(url))
        if not os.path.exists(caminho):
            print(f"Baixando modelo '{nome}'...")
            urllib.request.urlretrieve(url, caminho)
        caminhos[nome] = caminho
    return caminhos


def escrever(img, texto, pos, cor=BRANCO, escala=0.6, espessura=2):
    """Texto com contorno preto para ficar legível em qualquer fundo."""
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, PRETO, espessura + 3, cv2.LINE_AA)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, espessura, cv2.LINE_AA)


def para_pixels(pontos, largura, altura):
    return [(int(p.x * largura), int(p.y * altura)) for p in pontos]


def contar_oscilacoes(valores, limiar):
    """Conta quantas vezes o valor muda de direção com amplitude >= limiar.
    Ex.: cabeça indo para baixo-cima-baixo = 2 ou mais oscilações."""
    if len(valores) < 3:
        return 0
    extremo = valores[0]
    direcao = 0  # +1 subindo, -1 descendo
    oscilacoes = 0
    for v in valores[1:]:
        if direcao >= 0:
            if v > extremo:
                extremo = v
            elif extremo - v >= limiar:
                if direcao == 1:
                    oscilacoes += 1
                direcao, extremo = -1, v
        if direcao <= 0:
            if v < extremo:
                extremo = v
            elif v - extremo >= limiar:
                if direcao == -1:
                    oscilacoes += 1
                direcao, extremo = 1, v
    return oscilacoes


# --------------------------------------------------------------------------
# Detecção de sinais com a cabeça
# --------------------------------------------------------------------------
class DetectorCabeca:
    JANELA_S = 1.5        # analisa os últimos 1,5 segundos de movimento
    LIMIAR_SIM = 0.04     # amplitude mínima do aceno vertical
    LIMIAR_NAO = 0.10     # amplitude mínima do balanço horizontal
    MOSTRAR_S = 1.5       # quanto tempo o sinal fica na tela

    def __init__(self):
        self.historico = deque()  # (tempo, inclinação vertical, giro horizontal)
        self.sinal = ""
        self.sinal_ate = 0.0

    def atualizar(self, pontos, agora):
        # Pontos do FaceLandmarker: 33 / 263 = cantos dos olhos,
        # 1 = ponta do nariz, 10 = testa, 152 = queixo
        olho_a, olho_b = pontos[33], pontos[263]
        nariz, testa, queixo = pontos[1], pontos[10], pontos[152]

        meio_olhos_x = (olho_a.x + olho_b.x) / 2
        dist_olhos = math.hypot(olho_b.x - olho_a.x, olho_b.y - olho_a.y) or 1e-6
        altura_rosto = (queixo.y - testa.y) or 1e-6

        giro = (nariz.x - meio_olhos_x) / dist_olhos        # esquerda/direita
        aceno = (nariz.y - testa.y) / altura_rosto           # cima/baixo
        inclinacao = math.degrees(math.atan2(olho_b.y - olho_a.y, olho_b.x - olho_a.x))

        self.historico.append((agora, aceno, giro))
        while self.historico and agora - self.historico[0][0] > self.JANELA_S:
            self.historico.popleft()

        acenos = [h[1] for h in self.historico]
        giros = [h[2] for h in self.historico]

        if contar_oscilacoes(acenos, self.LIMIAR_SIM) >= 2:
            self._definir("SIM (acenando com a cabeca)", agora)
        elif contar_oscilacoes(giros, self.LIMIAR_NAO) >= 2:
            self._definir("NAO (balancando a cabeca)", agora)

        if agora < self.sinal_ate:
            return self.sinal

        # Posições estáticas
        if inclinacao > 15:
            return "Cabeca inclinada para a direita"
        if inclinacao < -15:
            return "Cabeca inclinada para a esquerda"
        if giro > 0.25:
            return "Olhando para a direita"
        if giro < -0.25:
            return "Olhando para a esquerda"
        return "Cabeca reta"

    def _definir(self, sinal, agora):
        self.sinal = sinal
        self.sinal_ate = agora + self.MOSTRAR_S
        self.historico.clear()  # evita repetir o mesmo sinal


# --------------------------------------------------------------------------
# Sinal de pergunta (mão levantada) e transcrição da fala
# --------------------------------------------------------------------------
class DetectorPergunta:
    """Dispara quando uma mão aberta aparece (em qualquer posição da imagem)
    e fica assim por SEGURAR_PERGUNTA_S segundos."""

    TOLERANCIA_S = 0.4  # o modelo "perde" a mão por alguns quadros; não zera na hora

    def __init__(self):
        self.desde = None
        self.visto_em = 0.0
        self.dica = ""

    def atualizar(self, res_gestos, res_rosto, agora):
        """Retorna (disparou, progresso de 0 a 1)."""
        aberta = any(gestos and gestos[0].category_name == "Open_Palm"
                     for gestos in res_gestos.gestures)

        if aberta:
            self.visto_em = agora
            if self.desde is None:
                self.desde = agora
        elif self.desde is not None and agora - self.visto_em > self.TOLERANCIA_S:
            self.desde = None

        if self.desde is None:
            return False, 0.0
        self.dica = ""
        progresso = min((agora - self.desde) / SEGURAR_PERGUNTA_S, 1.0)
        if progresso >= 1:
            self.desde = None
            return True, 1.0
        return False, progresso


class FalasGestos:
    """Fala uma frase pré-programada (FRASES_GESTOS) quando um gesto da mão é
    segurado por SEGURAR_GESTO_S, ou quando a cabeça faz SIM / NÃO."""

    TOLERANCIA_S = 0.4  # o modelo "perde" a mão por alguns quadros; não zera na hora
    MOSTRAR_S = 4.0     # quanto tempo a frase fica na tela

    def __init__(self, falador):
        self.falador = falador
        self.atual = None       # gesto sendo segurado agora
        self.desde = 0.0
        self.visto_em = 0.0
        self.ja_falou = False   # fala só uma vez por "segurada"
        self.ultima_vez = {}    # gesto -> quando falou pela última vez
        self.frase = ""
        self.mostrar_ate = 0.0

    def atualizar(self, res_gestos, sinais_cabeca, agora, pode_falar):
        # Gesto de mão mais confiante entre os que têm frase
        melhor = None
        for gestos in res_gestos.gestures:
            if gestos and gestos[0].category_name in FRASES_GESTOS:
                if melhor is None or gestos[0].score > melhor.score:
                    melhor = gestos[0]
        gesto = melhor.category_name if melhor else None

        if gesto:
            if gesto != self.atual:
                self.atual, self.desde, self.ja_falou = gesto, agora, False
            self.visto_em = agora
        elif self.atual and agora - self.visto_em > self.TOLERANCIA_S:
            self.atual = None

        if not pode_falar:
            return
        if self.atual and not self.ja_falou and agora - self.desde >= SEGURAR_GESTO_S:
            self.ja_falou = True
            self._falar(self.atual, agora)
            return
        for sinal in sinais_cabeca:
            for chave in ("SIM", "NAO"):
                if sinal.startswith(chave) and chave in FRASES_GESTOS:
                    self._falar(chave, agora)
                    return

    def _falar(self, gesto, agora):
        if agora - self.ultima_vez.get(gesto, -1e9) < INTERVALO_GESTO_S:
            return
        self.ultima_vez[gesto] = agora
        self.frase = random.choice(FRASES_GESTOS[gesto])
        self.mostrar_ate = agora + self.MOSTRAR_S
        print(f"Gesto {gesto}: {self.frase}")
        self.falador.falar(self.frase)


class OuvintePergunta:
    """Grava o microfone em segundo plano e transforma a fala em texto."""

    def __init__(self, falador):
        self.estado = "parado"  # parado | ouvindo | transcrevendo | pronto | erro
        self.texto = ""
        self.mostrar_ate = 0.0
        self.reconhecedor = sr.Recognizer()
        self.falador = falador

    @property
    def ocupado(self):
        return self.estado in ("ouvindo", "transcrevendo")

    def iniciar(self):
        if self.ocupado:
            return
        self.falador.parar()  # nova pergunta interrompe a resposta anterior (e o microfone não a ouve)
        self.estado, self.texto = "ouvindo", ""
        print("Sinal de pergunta detectado: ouvindo o microfone...")
        threading.Thread(target=self._trabalhar, daemon=True).start()

    def _gravar(self):
        """Grava até a pessoa parar de falar. Retorna (falou, bytes PCM 16 bits)."""
        passo = 0.05  # blocos de 50 ms
        bloco = int(TAXA_AUDIO * passo)
        partes, ruido = [], []
        falou, silencio, t = False, 0.0, 0.0
        with sd.InputStream(samplerate=TAXA_AUDIO, channels=1, dtype="int16",
                            blocksize=bloco) as entrada:
            while t < MAX_FALA_S:
                dados, _ = entrada.read(bloco)
                partes.append(dados.copy())
                t += passo
                volume = float(np.sqrt(np.mean(dados.astype(np.float32) ** 2)))
                if t <= 0.3:  # primeiros 300 ms: mede o ruído ambiente
                    ruido.append(volume)
                    continue
                limiar = max(300.0, 2.5 * sum(ruido) / len(ruido))
                if volume > limiar:
                    falou, silencio = True, 0.0
                else:
                    silencio += passo
                    if falou and silencio >= SILENCIO_FIM_S:
                        break
                    if not falou and t >= ESPERA_INICIO_S:
                        break
        return falou, np.concatenate(partes).tobytes()

    def _trabalhar(self):
        try:
            falou, audio = self._gravar()
            if not falou:
                self._terminar("erro", "Nao ouvi nenhuma fala")
                return
            self.estado = "transcrevendo"
            dados = sr.AudioData(audio, TAXA_AUDIO, 2)
            texto = self.reconhecedor.recognize_google(dados, language=IDIOMA_FALA)
            print(f"Pergunta: {texto}")
            enviado, resposta = enviar_pergunta(texto)
            guardar_pergunta(texto, enviado)
            if resposta:
                numero = registrar_resposta(texto, resposta)
                print(f"Resposta numero {numero} disponivel em /resposta/{numero}")
            self._terminar("pronto", texto)
            if resposta and FALAR_RESPOSTA:
                self.falador.falar(resposta)
        except sr.UnknownValueError:
            self._terminar("erro", "Nao entendi a fala")
        except sr.RequestError as e:
            self._terminar("erro", f"Sem conexao com o reconhecimento de fala ({e})")
        except Exception as e:  # microfone ausente, etc.
            self._terminar("erro", f"Erro no microfone: {e}")

    def _terminar(self, estado, texto):
        self.texto = texto
        self.mostrar_ate = time.monotonic() + MOSTRAR_TEXTO_S
        self.estado = estado
        if estado == "erro":
            print(texto)


class Falador:
    """Fala um texto em voz alta com uma voz pt-BR do Windows, num processo
    separado do PowerShell (assim dá para interromper a qualquer momento).
    Usa o SAPI com as vozes "OneCore", que incluem a voz masculina Daniel
    (o System.Speech só enxerga a voz feminina Maria)."""

    SCRIPT = (
        "$s = New-Object -ComObject SAPI.SpVoice; "
        "$vozes = @(); "
        "foreach ($id in 'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech_OneCore\\Voices', "
        "'HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech\\Voices') {{ "
        "try {{ $c = New-Object -ComObject SAPI.SpObjectTokenCategory; $c.SetId($id, $false); "
        "$vozes += @($c.EnumerateTokens()) }} catch {{}} }}; "
        "$v = $vozes | Where-Object {{ $_.GetDescription() -like '*{voz}*' }} | Select-Object -First 1; "
        "if (-not $v) {{ $v = $vozes | Where-Object {{ $_.GetDescription() -match 'Portug|Brazil' }} "
        "| Select-Object -First 1 }}; "
        "if ($v) {{ $s.Voice = $v }}; "
        "$s.Rate = {velocidade}; "
        "$t = [IO.File]::ReadAllText('{arquivo}', [Text.Encoding]::UTF8); "
        "Remove-Item -LiteralPath '{arquivo}'; "
        "[void]$s.Speak($t)"
    )

    def __init__(self):
        self.processo = None

    @property
    def falando(self):
        return self.processo is not None and self.processo.poll() is None

    def falar(self, texto):
        self.parar()
        texto = limpar_para_fala(texto)
        if not texto:
            return
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt",
                                         delete=False) as arquivo:
            arquivo.write(texto)
        script = self.SCRIPT.format(velocidade=int(VELOCIDADE_FALA),
                                    voz=VOZ_FALA.replace("'", "''"),
                                    arquivo=arquivo.name.replace("'", "''"))
        try:
            self.processo = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            print("Falando... (tecla S para parar)")
        except OSError as e:
            print(f"Nao foi possivel falar a resposta: {e}")
            os.remove(arquivo.name)

    def parar(self):
        if self.falando:
            self.processo.kill()
        self.processo = None


# Símbolos que a voz lê mal ou não lê
SIMBOLOS_FALA = {
    "²": " ao quadrado", "³": " ao cubo", "=": " igual a ",
    "τ": " tau ", "α": " alfa ", "ω": " ômega ", "π": " pi ", "θ": " teta ", "Δ": " delta ",
}


def limpar_para_fala(texto):
    """Tira a formatação Markdown (negrito, títulos, listas) antes de falar."""
    texto = re.sub(r"`+", "", texto)
    texto = re.sub(r"[*_]{1,3}([^*_\n]+)[*_]{1,3}", r"\1", texto)   # **negrito**, *itálico*
    texto = re.sub(r"^\s*#+\s*", "", texto, flags=re.M)             # # títulos
    texto = re.sub(r"^\s*[*\-•]\s+", "", texto, flags=re.M)         # marcadores de lista
    texto = texto.replace("*", "")
    for simbolo, falado in SIMBOLOS_FALA.items():
        texto = texto.replace(simbolo, falado)
    # Linhas sem pontuação final ganham um ponto, para a voz fazer uma pausa
    linhas = [re.sub(r"[ \t]+", " ", l).strip() for l in texto.splitlines() if l.strip()]
    linhas = [l if l[-1] in ".!?:;," else l + "." for l in linhas]
    return " ".join(linhas)


def enviar_pergunta(texto):
    """Envia a pergunta para a API em URL_API_PERGUNTA.
    Retorna (deu certo, texto do campo "answer" ou "")."""
    pergunta = f"{texto}\n\n({INSTRUCAO_RESPOSTA})" if INSTRUCAO_RESPOSTA else texto
    corpo = json.dumps({"question": pergunta}, ensure_ascii=False).encode("utf-8")
    requisicao = urllib.request.Request(
        URL_API_PERGUNTA, data=corpo, method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(requisicao, timeout=TIMEOUT_API_S) as resposta:
            conteudo = resposta.read().decode("utf-8", errors="replace")
            print(f"Pergunta enviada para {URL_API_PERGUNTA} (HTTP {resposta.status})")
    except Exception as e:  # API fora do ar, timeout, erro HTTP...
        print(f"Falha ao enviar a pergunta para {URL_API_PERGUNTA}: {e}")
        return False, ""
    try:
        answer = json.loads(conteudo).get("answer", "")
    except (ValueError, AttributeError):
        answer = ""
    if answer:
        print(f"Resposta: {answer}")
    else:
        print(f"Resposta da API sem campo 'answer': {conteudo}")
    return True, answer if isinstance(answer, str) else str(answer)


def guardar_pergunta(texto, enviado=False):
    """Acrescenta a pergunta ao arquivo JSONL (uma pergunta por linha)."""
    registro = {
        "id": uuid.uuid4().hex,
        "texto": texto,
        "data_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
        "idioma": IDIOMA_FALA,
        "enviado": enviado,
    }
    with open(ARQUIVO_PERGUNTAS, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    print(f"Pergunta guardada em {ARQUIVO_PERGUNTAS}")
    return registro


# --------------------------------------------------------------------------
# Respostas numeradas, servidas por HTTP (GET /resposta)
# --------------------------------------------------------------------------
RESPOSTAS = []                  # em ordem de chamada: a primeira é a número 1
_TRAVA_RESPOSTAS = threading.Lock()


def registrar_resposta(pergunta, resposta):
    """Guarda a resposta com o próximo número da sequência e devolve esse número."""
    with _TRAVA_RESPOSTAS:
        numero = len(RESPOSTAS) + 1
        RESPOSTAS.append({
            "numero": numero,
            "pergunta": pergunta,
            "resposta": resposta,
            "data_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
    return numero


class ServidorRespostas(BaseHTTPRequestHandler):
    def do_GET(self):
        partes = [p for p in self.path.split("?")[0].split("/") if p]
        if not partes or partes[0] != "resposta" or len(partes) > 2:
            return self._enviar(404, {"erro": "Use GET /resposta, /resposta/<numero> ou /resposta/ultima"})
        with _TRAVA_RESPOSTAS:
            respostas = list(RESPOSTAS)
        if len(partes) == 1:
            return self._enviar(200, respostas)
        if partes[1] == "ultima":
            if not respostas:
                return self._enviar(404, {"erro": "Ainda nao ha respostas"})
            return self._enviar(200, respostas[-1])
        if partes[1].isdigit() and 1 <= int(partes[1]) <= len(respostas):
            return self._enviar(200, respostas[int(partes[1]) - 1])
        return self._enviar(404, {"erro": f"Resposta {partes[1]} nao existe "
                                          f"(ha {len(respostas)} respostas)"})

    def _enviar(self, status, dados):
        corpo = json.dumps(dados, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def log_message(self, formato, *args):  # não polui o terminal a cada GET
        pass


def iniciar_servidor_respostas():
    try:
        servidor = ThreadingHTTPServer(("0.0.0.0", PORTA_RESPOSTAS), ServidorRespostas)
    except OSError as e:
        print(f"Nao foi possivel abrir a porta {PORTA_RESPOSTAS} para as respostas: {e}")
        return None
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    print(f"Respostas disponiveis em http://localhost:{PORTA_RESPOSTAS}/resposta")
    return servidor


def sem_acentos(texto):
    """O cv2.putText não desenha acentos; troca por letras simples."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def quebrar_linhas(texto, max_chars):
    linhas, atual = [], ""
    for palavra in texto.split():
        if atual and len(atual) + 1 + len(palavra) > max_chars:
            linhas.append(atual)
            atual = palavra
        else:
            atual = f"{atual} {palavra}".strip()
    if atual:
        linhas.append(atual)
    return linhas


def desenhar_pergunta(img, ouvinte, progresso, agora):
    altura, largura = img.shape[:2]
    if ouvinte.estado == "ouvindo":
        pisca = int(agora * 2) % 2 == 0
        cv2.circle(img, (largura - 30, 30), 12, VERMELHO if pisca else BRANCO, -1)
        escrever(img, "? Ouvindo... fale sua pergunta", (largura - 380, 37), VERMELHO)
        return
    if ouvinte.estado == "transcrevendo":
        escrever(img, "? Transcrevendo...", (largura - 230, 37), AMARELO)
        return
    if progresso > 0:  # mão aberta: barra enchendo até disparar
        x1, x2 = largura - 240, largura - 20
        cv2.rectangle(img, (x1, 20), (x2, 40), BRANCO, 1)
        cv2.rectangle(img, (x1, 20), (x1 + int((x2 - x1) * progresso), 40), AZUL, -1)
        escrever(img, "? Segure para perguntar", (x1, 62), AZUL)
    elif ouvinte.estado == "parado" or agora >= ouvinte.mostrar_ate:
        escrever(img, "Perguntar: mostre a mao aberta ou tecla P",
                 (largura - 400, altura - 15), BRANCO, 0.5, 1)
    if ouvinte.estado in ("pronto", "erro") and agora < ouvinte.mostrar_ate:
        cor = BRANCO if ouvinte.estado == "pronto" else VERMELHO
        prefixo = "Pergunta: " if ouvinte.estado == "pronto" else ""
        linhas = quebrar_linhas(sem_acentos(prefixo + ouvinte.texto), max(20, largura // 14))
        topo = altura - 20 - 28 * len(linhas)
        sobreposicao = img.copy()
        cv2.rectangle(sobreposicao, (0, topo - 10), (largura, altura), PRETO, -1)
        cv2.addWeighted(sobreposicao, 0.6, img, 0.4, 0, img)
        for k, linha in enumerate(linhas):
            escrever(img, linha, (15, topo + 18 + 28 * k), cor, 0.7, 2)


# --------------------------------------------------------------------------
# Desenho
# --------------------------------------------------------------------------
def desenhar_pessoas(img, resultado):
    altura, largura = img.shape[:2]
    for i, pontos in enumerate(resultado.pose_landmarks):
        px = para_pixels(pontos, largura, altura)
        visiveis = [px[j] for j, p in enumerate(pontos) if (p.visibility or 0) > 0.5]
        for a, b in CONEXOES_CORPO:
            if (pontos[a].visibility or 0) > 0.5 and (pontos[b].visibility or 0) > 0.5:
                cv2.line(img, px[a], px[b], VERDE, 2)
        for p in visiveis:
            cv2.circle(img, p, 3, BRANCO, -1)
        if visiveis:
            xs, ys = zip(*visiveis)
            x1, y1 = max(min(xs) - 20, 0), max(min(ys) - 40, 0)
            x2, y2 = min(max(xs) + 20, largura - 1), min(max(ys) + 20, altura - 1)
            cv2.rectangle(img, (x1, y1), (x2, y2), VERDE, 2)
            escrever(img, f"Pessoa {i + 1}", (x1 + 5, y1 + 22), VERDE)
    return len(resultado.pose_landmarks)


def desenhar_maos(img, resultado):
    altura, largura = img.shape[:2]
    sinais = []
    for pontos, gestos, lado in zip(resultado.hand_landmarks, resultado.gestures, resultado.handedness):
        px = para_pixels(pontos, largura, altura)
        for a, b in CONEXOES_MAO:
            cv2.line(img, px[a], px[b], AZUL, 2)
        for p in px:
            cv2.circle(img, p, 3, BRANCO, -1)

        gesto = gestos[0] if gestos else None
        nome = GESTOS_PT.get(gesto.category_name, "") if gesto else ""
        if not nome:
            continue
        # Com a imagem espelhada, o "lado" do modelo já corresponde à mão real
        mao = "Direita" if lado[0].category_name == "Right" else "Esquerda"
        if not ESPELHAR:
            mao = "Esquerda" if mao == "Direita" else "Direita"
        texto = f"{nome} ({gesto.score:.0%})"
        x, y = min(px, key=lambda p: p[1])
        escrever(img, texto, (max(x - 60, 0), max(y - 15, 20)), AZUL)
        sinais.append(f"Mao {mao}: {nome}")
    return sinais


def desenhar_rostos(img, resultado, detectores, agora):
    altura, largura = img.shape[:2]
    sinais = []
    for i, pontos in enumerate(resultado.face_landmarks):
        px = para_pixels(pontos, largura, altura)
        xs, ys = zip(*px)
        cv2.rectangle(img, (min(xs), min(ys)), (max(xs), max(ys)), AMARELO, 1)
        for j in (1, 33, 263, 10, 152):
            cv2.circle(img, px[j], 3, AMARELO, -1)

        sinal = detectores[i].atualizar(pontos, agora)
        cor = VERMELHO if sinal.startswith(("SIM", "NAO")) else AMARELO
        escrever(img, sinal, (min(xs), max(min(ys) - 10, 20)), cor)
        sinais.append(sinal)
    return sinais


def desenhar_painel(img, n_pessoas, sinais_mao, sinais_cabeca, fps):
    linhas = [(f"Pessoas detectadas: {n_pessoas}", VERDE)]
    linhas += [(s, AZUL) for s in sinais_mao]
    linhas += [(f"Cabeca: {s}", AMARELO) for s in sinais_cabeca]
    linhas.append((f"FPS: {fps:.0f}   (q = sair)", BRANCO))

    sobreposicao = img.copy()
    cv2.rectangle(sobreposicao, (0, 0), (430, 15 + 25 * len(linhas)), PRETO, -1)
    cv2.addWeighted(sobreposicao, 0.5, img, 0.5, 0, img)
    for k, (texto, cor) in enumerate(linhas):
        escrever(img, texto, (10, 28 + 25 * k), cor, 0.6, 1)


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main():
    modelos = baixar_modelos()
    modo = vision.RunningMode.VIDEO

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=modelos["pose"]),
        running_mode=modo, num_poses=MAX_PESSOAS))
    gestos = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=modelos["gestos"]),
        running_mode=modo, num_hands=MAX_MAOS))
    rosto = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=modelos["rosto"]),
        running_mode=modo, num_faces=MAX_PESSOAS))

    detectores_cabeca = [DetectorCabeca() for _ in range(MAX_PESSOAS)]
    detector_pergunta = DetectorPergunta()
    falador = Falador()
    ouvinte = OuvintePergunta(falador)
    falas_gestos = FalasGestos(falador)
    servidor = iniciar_servidor_respostas()

    camera = cv2.VideoCapture(FONTE_CAMERA)
    if not camera.isOpened():
        print("Nao foi possivel abrir a camera.")
        return

    inicio = time.monotonic()
    ultimo_ts = -1
    anterior = inicio
    fps = 0.0

    while True:
        ok, frame = camera.read()
        if not ok:
            break
        if ESPELHAR:
            frame = cv2.flip(frame, 1)

        agora = time.monotonic()
        ts = int((agora - inicio) * 1000)
        if ts <= ultimo_ts:  # o MediaPipe exige timestamps crescentes
            ts = ultimo_ts + 1
        ultimo_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        res_pose = pose.detect_for_video(imagem, ts)
        res_gestos = gestos.recognize_for_video(imagem, ts)
        res_rosto = rosto.detect_for_video(imagem, ts)

        n_pessoas = desenhar_pessoas(frame, res_pose)
        sinais_mao = desenhar_maos(frame, res_gestos)
        sinais_cabeca = desenhar_rostos(frame, res_rosto, detectores_cabeca, agora)

        fps = 0.9 * fps + 0.1 * (1.0 / max(agora - anterior, 1e-6))
        anterior = agora
        desenhar_painel(frame, n_pessoas, sinais_mao, sinais_cabeca, fps)

        progresso = 0.0
        if not ouvinte.ocupado:  # não dispara de novo enquanto ouve
            disparou, progresso = detector_pergunta.atualizar(res_gestos, res_rosto, agora)
            if disparou:
                ouvinte.iniciar()
        desenhar_pergunta(frame, ouvinte, progresso, agora)

        # Frases dos gestos: não fala enquanto ouve a pergunta (o microfone pegaria)
        # nem por cima de outra fala (ex.: a resposta da IA)
        if FALAR_GESTOS:
            falas_gestos.atualizar(res_gestos, sinais_cabeca, agora,
                                   pode_falar=not ouvinte.ocupado and not falador.falando)
        frase_gesto = agora < falas_gestos.mostrar_ate
        if frase_gesto:
            escrever(frame, sem_acentos(f'"{falas_gestos.frase}"'),
                     (10, frame.shape[0] - 75), VERDE, 0.8, 2)
        if falador.falando and not ouvinte.ocupado and progresso == 0:
            escrever(frame, "Falando (S = parar)" if frase_gesto else "Falando a resposta (S = parar)",
                     (frame.shape[1] - 370, 37), VERDE)
        if detector_pergunta.dica and not ouvinte.ocupado:
            escrever(frame, detector_pergunta.dica, (10, frame.shape[0] - 45), AZUL)

        cv2.imshow("Camera", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):  # aperte q para sair
            break
        if tecla == ord("p"):  # aperte p para perguntar sem o gesto
            ouvinte.iniciar()
        if tecla == ord("s"):  # aperte s para parar de falar a resposta
            falador.parar()

    falador.parar()
    if servidor:
        servidor.shutdown()
    camera.release()
    cv2.destroyAllWindows()
    pose.close()
    gestos.close()
    rosto.close()


if __name__ == "__main__":
    main()
