from pathlib import Path
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

# ==============================================================================
# 1. CARREGAMENTO DO ARQUIVO DE ÁUDIO DE ENTRADA (.WAV)
# ==============================================================================

pasta_script = Path(__file__).resolve().parent
pasta_audacity = Path.home() / "Documents" / "Audacity"
nome_arquivo_wav = "testefiltro.wav"

caminho_audio_entrada = pasta_script / nome_arquivo_wav
if not caminho_audio_entrada.exists() and (pasta_audacity / nome_arquivo_wav).exists():
    caminho_audio_entrada = pasta_audacity / nome_arquivo_wav

if not caminho_audio_entrada.exists():
    raise FileNotFoundError(
        f"Arquivo '{nome_arquivo_wav}' não encontrado em '{pasta_script}' "
        f"nem em '{pasta_audacity}'."
    )

print("=" * 65)
print("CARREGAMENTO DO ARQUIVO DE ÁUDIO (.WAV)")
print("=" * 65)

fs, audio_raw = wavfile.read(str(caminho_audio_entrada))

# Se o arquivo for estéreo (2 canais), converte para mono
if audio_raw.ndim > 1:
    audio_raw = np.mean(audio_raw, axis=1)

# Converte para ponto flutuante normalizado entre -1.0 e 1.0
if np.issubdtype(audio_raw.dtype, np.integer):
    max_val = float(np.iinfo(audio_raw.dtype).max)
    audio_original = audio_raw.astype(np.float64) / max_val
else:
    audio_original = audio_raw.astype(np.float64)
    pico_inicial = np.max(np.abs(audio_original))
    if pico_inicial > 1.0:
        audio_original /= pico_inicial

N = len(audio_original)
duration = N / fs
t = np.arange(N) / fs
nyquist = fs / 2.0

if N == 0 or np.max(np.abs(audio_original)) < 1e-6:
    raise ValueError("O arquivo de áudio está vazio ou praticamente silencioso.")

print(f"Arquivo carregado: {caminho_audio_entrada}")
print(f"Taxa de amostragem: {fs} Hz")
print(f"Duração: {duration:.2f} segundos ({N} amostras)")

# ==============================================================================
# 2. INJEÇÃO DE INTERFERÊNCIAS (TOM TONAL + RUÍDO AWGN)
# ==============================================================================

f_interferencia = 1500.0
amplitude_tom = 0.25
tom_senoidal = amplitude_tom * np.sin(2 * np.pi * f_interferencia * t)

amplitude_ruido = 0.03
rng = np.random.default_rng()
ruido_branco = amplitude_ruido * rng.normal(0, 1, N)

audio_corrompido = audio_original + tom_senoidal + ruido_branco

print("\n✅ Interferências adicionadas ao sinal.")

# ==============================================================================
# 3. ANÁLISE ESPECTRAL (FFT)
# ==============================================================================

freqs = np.fft.rfftfreq(N, d=1/fs)
fft_original = np.abs(np.fft.rfft(audio_original))
fft_corrompido = np.abs(np.fft.rfft(audio_corrompido))

# ==============================================================================
# 4. REMOÇÃO DA INTERFERÊNCIA TONAL (IIR NOTCH)
# ==============================================================================

f_ton = 1500.0
Q = 30.0

b_notch, a_notch = signal.iirnotch(f_ton, Q, fs=fs)

audio_sem_tom = signal.filtfilt(b_notch, a_notch, audio_corrompido)
fft_sem_tom = np.abs(np.fft.rfft(audio_sem_tom))

print("\n" + "=" * 65)
print("FILTRO IIR NOTCH")
print("=" * 65)
print(f"Frequência rejeitada: {f_ton} Hz")
print(f"Fator de qualidade Q: {Q}")
print("✅ Interferência tonal removida.")

# ==============================================================================
# 5. PROJETO DO FILTRO FIR PASSA-FAIXA (JANELA DE KAISER)
# ==============================================================================

f_corte_baixo = 300.0
f_corte_alto = 3400.0
f_rejeicao_baixa = 200.0
f_rejeicao_alta = 3600.0

attenuation_db = 50.0
gpass = 1.0
gstop = 50.0

transition_width_hz = min(
    f_corte_baixo - f_rejeicao_baixa,
    f_rejeicao_alta - f_corte_alto
)
transition_width = transition_width_hz / nyquist

num_taps, beta = signal.kaiserord(attenuation_db, transition_width)

if num_taps % 2 == 0:
    num_taps += 1

M = num_taps - 1

print("\n" + "=" * 65)
print("PROJETO DO FILTRO FIR KAISER")
print("=" * 65)
print(f"Ordem M: {M}")
print(f"Quantidade de coeficientes: {num_taps}")
print(f"Parâmetro Beta: {beta:.4f}")
print(f"Atenuação desejada: {attenuation_db} dB")

f_ideal_baixa = (f_rejeicao_baixa + f_corte_baixo) / 2
f_ideal_alta = (f_corte_alto + f_rejeicao_alta) / 2

wc1 = f_ideal_baixa / nyquist
wc2 = f_ideal_alta / nyquist

n = np.arange(num_taps) - M // 2

h_lp2 = wc2 * np.sinc(wc2 * n)
h_lp1 = wc1 * np.sinc(wc1 * n)
h_ideal = h_lp2 - h_lp1

janela = signal.windows.kaiser(num_taps, beta)
h_passa_faixa = h_ideal * janela

f_central = (f_corte_baixo + f_corte_alto) / 2
w_central = 2 * np.pi * f_central / fs
_, resposta_central = signal.freqz(h_passa_faixa, worN=[w_central])
h_passa_faixa /= np.abs(resposta_central[0])

print(
    f"Simetria dos coeficientes: "
    f"{np.allclose(h_passa_faixa, h_passa_faixa[::-1])}"
)

audio_telefone_fir = signal.filtfilt(h_passa_faixa, [1.0], audio_sem_tom)
fft_telefone_fir = np.abs(np.fft.rfft(audio_telefone_fir))

print("✅ Filtro FIR aplicado.")

# ==============================================================================
# 6. PROJETO DO FILTRO IIR PASSA-FAIXA (CHEBYSHEV TIPO I)
# ==============================================================================

wp = [f_corte_baixo, f_corte_alto]
ws = [f_rejeicao_baixa, f_rejeicao_alta]

ordem_iir, wn_iir = signal.cheb1ord(wp, ws, gpass, gstop, fs=fs)

sos_iir = signal.cheby1(
    ordem_iir,
    gpass,
    wn_iir,
    btype='bandpass',
    output='sos',
    fs=fs
)

ordem_total_iir = ordem_iir * 2

audio_telefone_iir = signal.sosfiltfilt(sos_iir, audio_sem_tom)
fft_telefone_iir = np.abs(np.fft.rfft(audio_telefone_iir))

print("\n" + "=" * 65)
print("PROJETO DO FILTRO IIR CHEBYSHEV TIPO I")
print("=" * 65)
print(f"Ordem do protótipo: {ordem_iir}")
print(f"Ordem total do passa-faixa: {ordem_total_iir}")
print(f"Ondulação máxima: {gpass} dB")
print(f"Atenuação mínima especificada: {gstop} dB")
print("✅ Filtro IIR aplicado.")

# ==============================================================================
# 7. ANÁLISE DAS RESPOSTAS EM FREQUÊNCIA E VERIFICAÇÃO DAS ESPECIFICAÇÕES
# ==============================================================================

freq_resp_fir, H_fir = signal.freqz(h_passa_faixa, worN=32768, fs=fs)
freq_resp_iir, H_iir = signal.sosfreqz(sos_iir, worN=32768, fs=fs)

def avaliar_filtro(frequencias, resposta):
    magnitude = np.abs(resposta)

    mascara_passagem = (
        (frequencias >= f_corte_baixo) &
        (frequencias <= f_corte_alto)
    )

    referencia = np.max(magnitude[mascara_passagem])

    magnitude_db = 20 * np.log10(
        np.maximum(magnitude / referencia, 1e-12)
    )

    ripple = (
        np.max(magnitude_db[mascara_passagem])
        - np.min(magnitude_db[mascara_passagem])
    )

    mascara_rejeicao = (
        (frequencias <= f_rejeicao_baixa) |
        (frequencias >= f_rejeicao_alta)
    )

    maior_rejeicao = np.max(magnitude_db[mascara_rejeicao])
    atenuacao = -maior_rejeicao

    return magnitude_db, ripple, atenuacao

mag_fir_db, ripple_fir, atenuacao_fir = avaliar_filtro(freq_resp_fir, H_fir)
mag_iir_db, ripple_iir, atenuacao_iir = avaliar_filtro(freq_resp_iir, H_iir)

print("\n" + "=" * 65)
print("VERIFICAÇÃO DAS ESPECIFICAÇÕES")
print("=" * 65)
print("\nFIR KAISER:")
print(f"Ondulação na banda passante: {ripple_fir:.3f} dB")
print(f"Atenuação na banda de rejeição: {atenuacao_fir:.2f} dB")

print("\nIIR CHEBYSHEV:")
print(f"Ondulação na banda passante: {ripple_iir:.3f} dB")
print(f"Atenuação na banda de rejeição: {atenuacao_iir:.2f} dB")

print("\nESPECIFICAÇÕES DESEJADAS:")
print(f"Ondulação máxima: {gpass:.2f} dB")
print(f"Atenuação mínima: {gstop:.2f} dB")

# ==============================================================================
# 8. COMPARAÇÃO DAS ORDENS E RESPOSTAS EM FREQUÊNCIA
# ==============================================================================

print("\n" + "=" * 65)
print("COMPARAÇÃO FIR VS. IIR")
print("=" * 65)
print(f"Ordem FIR: {M}")
print(f"Ordem IIR: {ordem_total_iir}")
print(f"Relação entre as ordens: {M / ordem_total_iir:.2f} vezes")

plt.figure(figsize=(14, 6))
plt.plot(freq_resp_fir, mag_fir_db, label=f'FIR Kaiser - Ordem {M}', linewidth=1.5)
plt.plot(freq_resp_iir, mag_iir_db, label=f'IIR Chebyshev - Ordem {ordem_total_iir}', linewidth=1.5, linestyle='--')

plt.axvline(f_rejeicao_baixa, color='gray', linestyle=':', label='Limites da banda de rejeição')
plt.axvline(f_corte_baixo, color='gray', linestyle=':')
plt.axvline(f_corte_alto, color='gray', linestyle=':')
plt.axvline(f_rejeicao_alta, color='gray', linestyle=':')
plt.axhline(-gstop, color='red', linestyle='--', label='Atenuação mínima de 50 dB')

plt.title('Resposta em Frequência - FIR Kaiser vs. IIR Chebyshev')
plt.xlabel('Frequência (Hz)')
plt.ylabel('Magnitude (dB)')
plt.xlim(0, nyquist)
plt.ylim(-100, 5)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

# ==============================================================================
# 9. CÁLCULO E COMPARAÇÃO DO ATRASO DE GRUPO
# ==============================================================================

w_vals = np.linspace(0.001, np.pi - 0.001, 32768)
freq_gd = w_vals * fs / (2 * np.pi)

_, H_fir_gd = signal.freqz(h_passa_faixa, worN=w_vals)
_, H_iir_gd = signal.sosfreqz(sos_iir, worN=w_vals)

fase_fir = np.unwrap(np.angle(H_fir_gd))
fase_iir = np.unwrap(np.angle(H_iir_gd))

gd_fir = -np.gradient(fase_fir, w_vals)
gd_iir = -np.gradient(fase_iir, w_vals)

mascara_gd = (
    (freq_gd >= f_corte_baixo) &
    (freq_gd <= f_corte_alto)
)

freq_gd_plot = freq_gd[mascara_gd]
gd_fir_plot = gd_fir[mascara_gd]
gd_iir_plot = gd_iir[mascara_gd]

atraso_teorico_fir = M / 2

print("\n" + "=" * 65)
print("ANÁLISE DO ATRASO DE GRUPO")
print("=" * 65)
print(f"Atraso teórico FIR: {atraso_teorico_fir:.2f} amostras")
print(f"Atraso médio IIR: {np.mean(gd_iir_plot):.2f} amostras")
print(f"Atraso mínimo IIR: {np.min(gd_iir_plot):.2f} amostras")
print(f"Atraso máximo IIR: {np.max(gd_iir_plot):.2f} amostras")

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

axes[0].plot(freq_gd_plot, gd_fir_plot, label=f'FIR Kaiser - Ordem {M}', linewidth=2)
axes[0].plot(freq_gd_plot, gd_iir_plot, label=f'IIR Chebyshev - Ordem {ordem_total_iir}', linewidth=2, linestyle='--')
axes[0].set_title('Comparação do Atraso de Grupo entre FIR e IIR')
axes[0].set_xlabel('Frequência (Hz)')
axes[0].set_ylabel('Atraso de Grupo (amostras)')
axes[0].grid(True, linestyle='--', alpha=0.6)
axes[0].legend()

axes[1].plot(freq_gd_plot, gd_iir_plot, color='red', linewidth=2)
axes[1].set_title('Detalhamento do Atraso de Grupo - IIR Chebyshev')
axes[1].set_xlabel('Frequência (Hz)')
axes[1].set_ylabel('Atraso de Grupo (amostras)')
axes[1].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

# ==============================================================================
# 10. ANÁLISE ESPECTRAL FINAL
# ==============================================================================

plt.figure(figsize=(14, 15))

plt.subplot(5, 1, 1)
plt.plot(freqs, fft_original, color='blue')
plt.title('1. Espectro do Sinal Original')
plt.ylabel('Magnitude')
plt.xlim(0, nyquist)
plt.grid(True, alpha=0.5)

plt.subplot(5, 1, 2)
plt.plot(freqs, fft_corrompido, color='red')
plt.title('2. Espectro do Sinal Corrompido')
plt.ylabel('Magnitude')
plt.xlim(0, nyquist)
plt.grid(True, alpha=0.5)

plt.subplot(5, 1, 3)
plt.plot(freqs, fft_sem_tom, color='green')
plt.title('3. Espectro após o Filtro IIR Notch')
plt.ylabel('Magnitude')
plt.xlim(0, nyquist)
plt.grid(True, alpha=0.5)

plt.subplot(5, 1, 4)
plt.plot(freqs, fft_telefone_fir, color='purple')
plt.title('4. Espectro após o Filtro FIR Kaiser')
plt.ylabel('Magnitude')
plt.xlim(0, nyquist)
plt.grid(True, alpha=0.5)

plt.subplot(5, 1, 5)
plt.plot(freqs, fft_telefone_iir, color='brown')
plt.title('5. Espectro após o Filtro IIR Chebyshev')
plt.xlabel('Frequência (Hz)')
plt.ylabel('Magnitude')
plt.xlim(0, nyquist)
plt.grid(True, alpha=0.5)

plt.tight_layout()
plt.show()

# ==============================================================================
# 11. EXPORTAÇÃO DOS ARQUIVOS DE ÁUDIO (.WAV) E REPRODUÇÃO
# ==============================================================================

pasta_saida = caminho_audio_entrada.parent

pico = max(
    np.max(np.abs(audio_corrompido)),
    np.max(np.abs(audio_sem_tom)),
    np.max(np.abs(audio_telefone_fir)),
    np.max(np.abs(audio_telefone_iir))
)

ganho = 0.95 / pico if pico > 0 else 1.0

def para_int16(sinal_float):
    sinal_clip = np.clip(sinal_float * ganho, -1.0, 1.0)
    return (sinal_clip * 32767.0).astype(np.int16)

arquivos_saida = {
    "01_audio_corrompido.wav": audio_corrompido,
    "02_audio_sem_tom_notch.wav": audio_sem_tom,
    "03_audio_filtro_fir_kaiser.wav": audio_telefone_fir,
    "04_audio_filtro_iir_chebyshev.wav": audio_telefone_iir,
}

print("\n" + "=" * 65)
print("EXPORTAÇÃO DOS ARQUIVOS DE ÁUDIO")
print("=" * 65)

for nome_arquivo, vetor_sinal in arquivos_saida.items():
    destino = pasta_saida / nome_arquivo
    wavfile.write(str(destino), fs, para_int16(vetor_sinal))
    print(f"💾 Salvo: {destino}")

print("\n" + "=" * 65)
print("REPRODUÇÃO DOS RESULTADOS")
print("=" * 65)

try:
    dispositivo_saida = sd.query_devices(kind='output')
    if dispositivo_saida is not None:
        audio_corrompido_reproducao = (audio_corrompido * ganho).astype(np.float32)
        audio_fir_reproducao = (audio_telefone_fir * ganho).astype(np.float32)
        audio_iir_reproducao = (audio_telefone_iir * ganho).astype(np.float32)

        print("\n🔊 Reproduzindo áudio corrompido (Tom 1.5 kHz + Ruído AWGN)...")
        sd.play(audio_corrompido_reproducao, fs)
        sd.wait()

        print("\n🔊 Reproduzindo áudio filtrado pelo FIR Kaiser...")
        sd.play(audio_fir_reproducao, fs)
        sd.wait()

        print("\n🔊 Reproduzindo áudio filtrado pelo IIR Chebyshev...")
        sd.play(audio_iir_reproducao, fs)
        sd.wait()
except Exception as erro_som:
    print(f"\n⚠️ Reprodução ignorada (sem dispositivo de saída disponível): {erro_som}")

print("\n" + "=" * 65)
print("PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 65)