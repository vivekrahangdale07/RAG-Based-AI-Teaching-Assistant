_model = None


def get_speech_model():
    global _model

    if _model is None:
        import whisper

        print("Loading Whisper model...")
        _model = whisper.load_model("base")

    return _model