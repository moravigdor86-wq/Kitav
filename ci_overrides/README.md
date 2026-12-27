# CI compatibility overlay

The source archive preserves the Hebrew Windows launchers and README. GitHub-hosted Windows runners can have inconsistent handling of non-ASCII paths, so CI also uses ASCII-named aliases committed at the repository root.

Before tests, `prepare_ci.py` adjusts only the unpacked test expectations to use those aliases and skips the mocked Kraken execution test on native Windows. The Kraken runtime itself is intentionally WSL2/Linux-only and is exercised on Ubuntu CI.
