FROM ghcr.io/jujiali2020/psych-mas@sha256:6602b6cca32498260f5a594956db1eefab203fa89adfdcd9392ff79128fd8982
LABEL org.opencontainers.image.revision=45ad87f84b25a242953f9d636f26ec7d6ece6f66
COPY ui.py /app/ui.py
COPY run_snapshot.py /app/psymas_ui/run_snapshot.py
COPY update-installed.py /tmp/psymas-update-installed.py
RUN python /tmp/psymas-update-installed.py && rm /tmp/psymas-update-installed.py
