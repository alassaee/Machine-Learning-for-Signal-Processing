"""Show the main commands without loading models or starting a server."""

if __name__ == "__main__":
    print(
        "CoSynth · IFT-7030\n"
        "Installation et données    README.md\n"
        "Guide du code              docs/GUIDE_DU_CODE.md\n"
        "Tests                      python -m pytest -q\n"
        "Parole vers ambiance       python scripts/generate_s2a.py --help\n"
        "Ambiance vers parole       python scripts/generate_a2s.py --help\n"
        "Évaluation humaine         python scripts/listening_test.py --help"
    )
