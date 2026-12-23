from cosynth.eval.judges.gemini import GeminiJudge
from cosynth.eval.judges.protocol import AudioClip, RenderedPrompt
from tests.eval.conftest import write_wav


def test_gemini3_omits_deprecated_sampling_parameters(tmp_path):
    clip = AudioClip("input_audio", write_wav(tmp_path / "sound.wav"))
    prompt = RenderedPrompt("Give a grade.", (clip,), "v1")
    judge = GeminiJudge("gemini-3.8-flash", api_key="example", max_output_tokens=4096)
    call = judge.build_call(prompt, temperature=1.0)
    assert call.payload["generationConfig"] == {"maxOutputTokens": 4096}
    assert call.payload["contents"][0]["parts"][-1]["inlineData"]["mimeType"] == "audio/wav"
