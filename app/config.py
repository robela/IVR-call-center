from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""

    # Speech-to-Text (e.g. Deepgram, AssemblyAI, Whisper, Google, omniASR)
    stt_provider: str = "deepgram"          # deepgram | assemblyai | google | whisper | omniasr
    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""
    google_credentials_path: str = ""
    whisper_model: str = "small"            # tiny | base | small | medium | large-v3
    whisper_language: str = "am"            # BCP-47 language code
    omni_asr_model: str = "ilhanemirhan/omniASR_CTC_7B"  # HF model ID for omniASR provider
    ethio_asr_model: str = "badrex/Ethio-ASR-amharic"  # HF model ID for ethio-asr provider
    #ethio_asr_model: str = "badrex/Ethio-ASR-multilingual-94M" 
    # Hepassit AI bot
    hepassit_api_url: str = "https://api.hepassit.ai/v1/chat"
    hepassit_api_key: str = ""
    hepassit_model: str = "default"
    hepassit_system_prompt: str = (
        "You are a helpful IVR assistant. Keep answers concise and suitable for phone calls."
    )

    # OmniVoice TTS
    omnivoice_api_url: str = "https://api.omnivoice.ai/v1/tts"
    omnivoice_api_key: str = ""
    omnivoice_voice_id: str = "en-US-default"
    omnivoice_sample_rate: int = 8000       # 8000 Hz for telephony
    omnivoice_audio_format: str = "wav"

    # Audio
    audio_sample_rate: int = 8000
    audio_channels: int = 1

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
