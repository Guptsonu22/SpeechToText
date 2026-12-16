from typing import Any, Optional
from boardmeet_stt.core.config import settings
from boardmeet_stt.stt.base import BaseSTTProvider
from boardmeet_stt.stt.mock_provider import MockSarvamProvider
from boardmeet_stt.stt.aws_provider import SarvamAWSProvider
from boardmeet_stt.stt.ws_provider import SarvamGenericWSProvider


def get_stt_provider(
    meeting_id: str,
    provider_name: Optional[str] = None,
    **kwargs: Any,
) -> BaseSTTProvider:
    """
    Factory function to instantiate the configured STT provider adapter.
    Selectable via .env STT_PROVIDER or explicit parameter.
    """
    provider = (provider_name or settings.STT_PROVIDER).strip().lower()

    if provider == "sarvam_aws":
        return SarvamAWSProvider(meeting_id)
    elif provider == "sarvam_ws":
        endpoint_url = kwargs.pop("endpoint_url", settings.SARVAM_ENDPOINT_URL)
        api_key = kwargs.pop("api_key", settings.SARVAM_API_KEY)
        sample_rate = kwargs.pop("sample_rate", settings.AUDIO_SAMPLE_RATE)
        language_code = kwargs.pop("language_code", None) or settings.SARVAM_LANGUAGE_CODE
        mode = kwargs.pop("mode", None) or settings.SARVAM_MODE
        model = kwargs.pop("model", None)
        if model is not None:
            kwargs["model"] = model
        return SarvamGenericWSProvider(
            meeting_id=meeting_id,
            endpoint_url=endpoint_url,
            api_key=api_key,
            sample_rate=sample_rate,
            language_code=language_code,
            mode=mode,
            **kwargs,
        )
    elif provider == "mock":
        mock_provider = MockSarvamProvider(meeting_id)
        language_code = kwargs.pop("language_code", None)
        if language_code:
            mock_provider.language_code = language_code
        return mock_provider
    else:
        raise ValueError(
            f"Unsupported STT provider: '{provider}'. "
            f"Supported providers are: 'mock', 'sarvam_aws', 'sarvam_ws'."
        )
