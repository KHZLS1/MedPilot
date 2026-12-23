import { useCallback, useEffect, useRef, useState } from 'react'
import { transcribeAudio } from '../api/chat'

/**
 * 将浏览器采集到的 Float32 音频帧下采样为 16kHz 单声道 16-bit PCM WAV。
 *
 * 为什么直接编码 WAV 而不是依赖 MediaRecorder 的 webm/opus：
 * 1. 各大兼容 OpenAI 的 ASR 服务（硅基流动 SenseVoiceSmall、OpenAI Whisper 等）
 *    对 16kHz 单声道 PCM WAV 兼容性 100%，不会因浏览器容器编码差异报错；
 * 2. Safari / Edge / Chrome 行为一致，无需额外第三方编解码库。
 */
function encodeWav16k(chunks: Float32Array[], inputSampleRate: number): Blob {
  let totalLen = 0
  for (const c of chunks) totalLen += c.length
  const merged = new Float32Array(totalLen)
  let offset = 0
  for (const c of chunks) {
    merged.set(c, offset)
    offset += c.length
  }

  const targetRate = 16000
  let samples: Float32Array
  if (inputSampleRate === targetRate || totalLen === 0) {
    samples = merged
  } else {
    const ratio = inputSampleRate / targetRate
    const outLen = Math.max(1, Math.round(totalLen / ratio))
    samples = new Float32Array(outLen)
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio)
      const end = Math.min(totalLen, Math.floor((i + 1) * ratio))
      let sum = 0
      let count = 0
      for (let j = start; j < end; j++) {
        sum += merged[j]
        count++
      }
      samples[i] = count > 0 ? sum / count : merged[Math.min(start, totalLen - 1)]
    }
  }

  const dataBytes = samples.length * 2
  const buffer = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buffer)

  const writeStr = (pos: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i))
  }

  writeStr(0, 'RIFF')
  view.setUint32(4, 36 + dataBytes, true)
  writeStr(8, 'WAVE')
  writeStr(12, 'fmt ')
  view.setUint32(16, 16, true)        // PCM fmt chunk size
  view.setUint16(20, 1, true)         // PCM format
  view.setUint16(22, 1, true)         // mono
  view.setUint32(24, targetRate, true)
  view.setUint32(28, targetRate * 2, true)
  view.setUint16(32, 2, true)         // block align
  view.setUint16(34, 16, true)        // bits per sample
  writeStr(36, 'data')
  view.setUint32(40, dataBytes, true)

  let pos = 44
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    pos += 2
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

type SpeechRecognitionCtor = new () => {
  lang: string
  continuous: boolean
  interimResults: boolean
  onresult: ((ev: { resultIndex: number; results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null
  onerror: ((ev: { error: string }) => void) | null
  onend: (() => void) | null
  start: () => void
  stop: () => void
  abort: () => void
}

function getBrowserSpeechRecognition(): SpeechRecognitionCtor | null {
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor
    webkitSpeechRecognition?: SpeechRecognitionCtor
  }
  return w.SpeechRecognition || w.webkitSpeechRecognition || null
}

const MAX_RECORD_SECONDS = 60

export interface UseVoiceInputOptions {
  /** 当前模型厂商是否支持云端 ASR（如硅基流动 SenseVoiceSmall / OpenAI Whisper） */
  preferServerAsr: boolean
  /** 转写成功后回调（返回识别出的中文文本） */
  onTranscript: (text: string) => void
}

export function useVoiceInput({ preferServerAsr, onTranscript }: UseVoiceInputOptions) {
  const [recording, setRecording] = useState(false)
  const [transcribing, setTranscribing] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [interimText, setInterimText] = useState('')
  const [error, setError] = useState('')

  const onTranscriptRef = useRef(onTranscript)
  useEffect(() => {
    onTranscriptRef.current = onTranscript
  }, [onTranscript])

  const modeRef = useRef<'server' | 'browser' | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const chunksRef = useRef<Float32Array[]>([])
  const sampleRateRef = useRef<number>(16000)
  const recognitionRef = useRef<InstanceType<SpeechRecognitionCtor> | null>(null)
  const timerRef = useRef<number | null>(null)

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
  }, [])

  const releaseServerAudio = useCallback(() => {
    try {
      processorRef.current?.disconnect()
    } catch {
      /* ignore */
    }
    processorRef.current = null
    try {
      audioCtxRef.current?.close()
    } catch {
      /* ignore */
    }
    audioCtxRef.current = null
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop()
      streamRef.current = null
    }
  }, [])

  const stop = useCallback(async () => {
    clearTimer()
    const activeMode = modeRef.current
    modeRef.current = null
    setRecording(false)
    setInterimText('')

    if (activeMode === 'browser') {
      try {
        recognitionRef.current?.stop()
      } catch {
        /* ignore */
      }
      recognitionRef.current = null
      return
    }

    if (activeMode === 'server') {
      const captured = chunksRef.current
      const sr = sampleRateRef.current
      chunksRef.current = []
      releaseServerAudio()

      const totalSamples = captured.reduce((acc, c) => acc + c.length, 0)
      if (totalSamples < sr * 0.25) {
        setError('录音时间过短，请按住或点击麦克风说完后再停止')
        return
      }

      setTranscribing(true)
      setError('')
      try {
        const wav = encodeWav16k(captured, sr)
        const res = await transcribeAudio(wav, 'voice.wav')
        if (res.text && res.text.trim()) {
          onTranscriptRef.current(res.text.trim())
        } else {
          setError('未识别到清晰语音，请靠近麦克风重试')
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : '语音识别失败，请重试')
      } finally {
        setTranscribing(false)
      }
    }
  }, [clearTimer, releaseServerAudio])

  const start = useCallback(async () => {
    if (recording || transcribing) return
    setError('')
    setInterimText('')
    setSeconds(0)

    if (preferServerAsr) {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError('当前浏览器不支持麦克风录音，请使用最新版 Chrome / Edge 并在 localhost 或 HTTPS 下访问')
        return
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
        const ctx = new AudioCtx()
        const source = ctx.createMediaStreamSource(stream)
        const processor = ctx.createScriptProcessor(4096, 1, 1)
        chunksRef.current = []
        sampleRateRef.current = ctx.sampleRate

        processor.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0)
          chunksRef.current.push(new Float32Array(ch))
        }

        // 挂一个静音增益节点到 destination，确保各浏览器持续触发 onaudioprocess 且不产生回声
        const mute = ctx.createGain()
        mute.gain.value = 0
        source.connect(processor)
        processor.connect(mute)
        mute.connect(ctx.destination)

        streamRef.current = stream
        audioCtxRef.current = ctx
        processorRef.current = processor
        modeRef.current = 'server'
        setRecording(true)

        timerRef.current = window.setInterval(() => {
          setSeconds((s) => {
            if (s + 1 >= MAX_RECORD_SECONDS) {
              window.setTimeout(() => {
                void stop()
              }, 0)
              return MAX_RECORD_SECONDS
            }
            return s + 1
          })
        }, 1000)
      } catch (e) {
        releaseServerAudio()
        const name = e instanceof Error ? e.name : ''
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
          setError('未获取麦克风权限，请在浏览器地址栏允许访问麦克风')
        } else if (name === 'NotFoundError') {
          setError('未检测到可用的麦克风设备')
        } else {
          setError('无法启动录音，请检查麦克风设备设置')
        }
      }
      return
    }

    // 兜底：浏览器原生 Web Speech API
    const Ctor = getBrowserSpeechRecognition()
    if (!Ctor) {
      setError('当前浏览器不支持本地语音识别；切换至「硅基流动」或「OpenAI」厂商即可使用云端语音转文字')
      return
    }
    try {
      const rec = new Ctor()
      rec.lang = 'zh-CN'
      rec.continuous = true
      rec.interimResults = true
      rec.onresult = (ev) => {
        let finalText = ''
        let interim = ''
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const item = ev.results[i]
          const txt = item[0]?.transcript || ''
          if (item.isFinal) finalText += txt
          else interim += txt
        }
        setInterimText(interim)
        if (finalText.trim()) {
          onTranscriptRef.current(finalText.trim())
        }
      }
      rec.onerror = (ev) => {
        if (ev.error === 'not-allowed') {
          setError('未获取麦克风权限，请在浏览器地址栏允许访问麦克风')
        } else if (ev.error === 'network') {
          setError('浏览器内置语音服务连接失败，建议在「模型配置」中启用硅基流动以使用国内云端语音转写')
        } else if (ev.error !== 'aborted' && ev.error !== 'no-speech') {
          setError(`语音识别异常（${ev.error}）`)
        }
        clearTimer()
        modeRef.current = null
        recognitionRef.current = null
        setRecording(false)
        setInterimText('')
      }
      rec.onend = () => {
        clearTimer()
        modeRef.current = null
        recognitionRef.current = null
        setRecording(false)
        setInterimText('')
      }
      recognitionRef.current = rec
      modeRef.current = 'browser'
      setRecording(true)
      rec.start()
      timerRef.current = window.setInterval(() => {
        setSeconds((s) => s + 1)
      }, 1000)
    } catch {
      setError('启动浏览器语音识别失败，请重试')
    }
  }, [clearTimer, preferServerAsr, recording, releaseServerAudio, stop, transcribing])

  const toggle = useCallback(() => {
    if (recording) {
      void stop()
    } else {
      void start()
    }
  }, [recording, start, stop])

  useEffect(() => {
    return () => {
      clearTimer()
      releaseServerAudio()
      try {
        recognitionRef.current?.abort()
      } catch {
        /* ignore */
      }
    }
  }, [clearTimer, releaseServerAudio])

  return {
    recording,
    transcribing,
    seconds,
    interimText,
    error,
    clearError: () => setError(''),
    mode: preferServerAsr ? ('server' as const) : ('browser' as const),
    toggle,
    stop,
  }
}
