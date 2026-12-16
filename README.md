# PsyMAS Workbench (v0.7.8)

PsyMAS is a human-in-the-loop psychometric forensics workbench. It combines deterministic forensic indices, rule-based evidence governance, AI-assisted explanation, and human review. Statistical flags are review triggers; PsyMAS does not determine misconduct.

PsyMAS helps assessment teams organize and review unusual response behavior in a traceable workflow. It accepts response, response-time, item-parameter, exposure, and answer-change data; runs reproducible psychometric and forensic checks; maps eligible index flags into evidence domains; and prepares cautious case summaries for human review. The system keeps index values, rules, thresholds, source columns, domain profiles, reviewer decisions, and audit records connected so that a reviewer can see what was observed, why it was included, and what remains uncertain. It is intended for research, demonstrations, and review support rather than automatic misconduct classification.

## Install and Start

Watch the [PsyMAS installation walkthrough (MP4)](https://github.com/JujiaLi2020/psych-mas/releases/download/v0.7.8/PsyMAS_installation.mp4).

Choose one method.

### 1. Windows installer (recommended)

1. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Download `PsyMAS-Setup-Windows-v0.7.8.exe` from the [v0.7.8 release](https://github.com/JujiaLi2020/psych-mas/releases/tag/v0.7.8).
3. Run the installer. When prompted, choose OpenRouter, No AI, or Local Ollama.
4. Open `http://localhost:8501`.

Windows 10/11, Docker Desktop, 8 GB RAM, and 5-10 GB free disk space are recommended.

### 2. CLI installation

The CLI can silently install or check the runtime dependencies and then start the same Docker-based PsyMAS services used by the installer. Requirements are Python 3.11+ and [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv tool install --force "psych-mas @ git+https://github.com/JujiaLi2020/psych-mas.git@v0.7.8"
psymas install
```

`psymas install` checks Docker, silently installs it when requested and missing, optionally installs Ollama and the default `llama3.1:8b` model, creates the local PsyMAS data directory, pulls the versioned image, and starts the UI and backend. On Windows, dependency installation uses non-interactive `winget`; on macOS it can use quiet Homebrew commands. Linux users should install Docker Engine and Ollama as system services using their distribution's documented installers, then run `psymas install`.

On Windows and macOS, Docker is provided by Docker Desktop. The package installation is silent, but Docker Desktop may require administrator approval, WSL 2 setup, or a restart during its first installation. Docker Desktop remains the local container service; its window can be closed after the service is ready. Ollama is started as a background server and does not require an interactive terminal. A completely headless Docker Engine is supported on Linux, not as a native replacement for Docker Desktop on Windows or macOS.

The CLI asks before installing optional software. To request local Ollama setup directly (installation and model download are non-interactive):

```bash
psymas install --ollama --model llama3.1:8b
```

Choose `No AI` by answering no to the Ollama question, or start later with OpenRouter/local Ollama from **Configuration**. Open `http://localhost:8501` after installation. Useful commands:

```bash
psymas status
psymas logs --follow
psymas restart
psymas stop
```

`psymas start` only starts an already-installed Docker environment; it does not install Docker or Ollama. `psymas doctor` checks the current environment without changing it. Re-running `psymas install` is safe: detected Docker, Ollama, and already-downloaded models are skipped.

### 3. Docker Compose

```bash
git clone https://github.com/JujiaLi2020/psych-mas.git
cd psych-mas
git switch --detach v0.7.8
```

Create `.env` from `.env.example`, then start the published image:

```bash
docker compose -f docker-compose.release.yml pull
docker compose -f docker-compose.release.yml up -d
```

Open `http://localhost:8501`. Stop with `docker compose -f docker-compose.release.yml down`.

### 4. Railway deployment (managed API profile)

Railway uses the same v0.7.8 application image with a deployment profile; it is not a second software version. Create a backend service from this repository using the default Dockerfile command, and a UI service using:

```bash
sh scripts/run_ui_railway.sh
```

Set these variables in both services:

```text
PSYMAS_DEPLOYMENT_PROFILE=railway
PSYMAS_LOCK_LLM=1
PSYMAS_LLM_PROVIDER=openrouter
PSYMAS_OPENROUTER_MODEL_ID=deepseek/deepseek-v4-flash-0731
OPENROUTER_API_KEY=<Railway Secret>
```

Set `PSYMAS_BACKEND_URL` in the UI service to the backend service URL. Railway provides `PORT` automatically. In this profile, the API key and model are deployment-managed: users cannot view, replace, or switch them from the PsyMAS interface. The key is read only from Railway's secret environment and is never baked into the image, committed to Git, or included in exports. Keep the backend at one replica unless a shared Redis job store is configured.

For a public demonstration, use a separate Railway project or environment and apply rate limits, authentication, or an access-control layer before sharing the URL. Do not use a public deployment for confidential assessment data.

## First Use

1. Open **Scenario** and select **Demo**, or choose an input scenario.
2. For a new run, open **Review Workspace > 01 Data**.
3. Upload `responses.csv`; it is the only required file.
4. Add optional files when available: `response_times.csv`, `item_params.csv`, `compromised_items.csv`, and `answer_changes.csv`.
5. Select the IRT model when parameters must be estimated, then click **Run Full Forensic Review**.
6. Review **02 Evidence**, **03 AI Review**, **04 Human Review**, and **05 Record**.

The Demo loads the evaluated snapshot generated for the current release without recomputing all indices. The snapshot manifest records the exact generation version, run ID, seed, input checksums, and parameter provenance.

## Input Files

| File | Use |
| --- | --- |
| `responses.csv` | Wide binary response matrix; required |
| `response_times.csv` | Response-time matrix; enables timing evidence |
| `item_params.csv` | Item parameters; otherwise estimated with `mirt` |
| `compromised_items.csv` | Exposed or compromised item labels |
| `answer_changes.csv` | Initial/final responses for answer-change review |

Sample files and downloadable templates are in `data/sample/` and the Data page.

## LLM Configuration

LLM support is optional. The installer can install Ollama and download the default `llama3.1:8b` model when Local Ollama is selected. In **Configuration**, users can later change the provider, endpoint, and model. Choose OpenRouter and enter an API key, choose Local Ollama, or choose No LLM. For manual Ollama setup:

```bash
ollama pull llama3.1:8b
```

The LLM summarizes governed indices and selected raw-data summaries. It cannot compute indices, create or change flags, change thresholds, infer intent, determine misconduct, or recommend sanctions. On repeat installer runs, an already-installed Ollama model is detected and is not downloaded again.

## Outputs and Storage

Run data are stored locally in `data/output/psymas_run.sqlite`, including detector outputs, evidence records, domain profiles, review priorities, LLM explanations, human decisions, and audit traces. These files may contain sensitive assessment data and should not be committed or shared without authorization.

```text
Data -> Deterministic Evidence -> Evidence Governance -> AI Review -> Human Review -> Record
```

## Reproducibility

The capsule in `reproducibility/` contains the generation script, manifest, and snapshot checksum. The saved Demo run uses the exact inputs and configuration recorded in the manifest. A new run without `item_params.csv` can estimate parameters with `mirt`.

Docker image:

```text
ghcr.io/jujiali2020/psych-mas:0.7.8
sha256:47ab7587b64ba4792fd13beb8f6e00a9a53e432fbc7c553dea5392b7d581fc4f
```

### Software and reproducibility archives

The archived software release and the companion reproducibility
dataset are available separately on Zenodo.

- **PsyMAS v0.7.8 software archive**
  [10.5281/zenodo.23399811](https://doi.org/10.5281/zenodo.23399811)

- **Companion reproducibility dataset (version 1.0)**
  [10.5281/zenodo.25300517](https://doi.org/10.5281/zenodo.25300517)

The software archive provides the versioned PsyMAS release.
The companion dataset contains the materials and scripts used
to reproduce the analyses reported in the manuscript.
See `VERSIONS.md` in the reproducibility package for the
distinction between the tagged release and the revision source.

The evaluated Demo distributed with v0.7.8 preserves a run
originally generated with v0.7.7. The Docker image digest
listed above identifies the distribution image. The original
Demo manifest does not record an image digest.

**Archive clarification.** The Zenodo link in the README
preserved at tag `v0.7.8` refers to the earlier v0.7.7 archive.
Please use the v0.7.8 software DOI listed above when citing
this release.

## Project Structure

```text
ui.py                 Streamlit entry point
backend_service.py    FastAPI and R-backed analysis service
graph.py              Detector and IRT workflow entry point
psymas_graph/         Shared workflow state and graph services
psymas_ui/            UI, governance, storage, review, and export services
config/               Rulebook and threshold configuration
data/                 Samples, Demo snapshot, and runtime storage
reproducibility/      Generation script, manifest, and checksums
```

## Rulebook and thresholds

The runtime rulebook is versioned in `config/`. See **[RULEBOOK.md](RULEBOOK.md)** for the human-readable policy, domain roles, Rapid Guessing calibration, copying-pair limitations, AI-report evidence boundary, and change-control procedure.

- `config/rulebook_index.csv` registers each index, its function, domain, evidence role, family, and evidence-use policy.
- `config/b3_index_mapping.yaml` defines family aggregation, domain assignment, and the rules for entering domain evidence.
- `config/default_thresholds.yaml` provides the default external-threshold profile.
- `config/index_thresholds.yaml` records threshold parameters and their sources.

Keep these files together when changing the evidence logic. After a rule or threshold change, rerun the forensic review and regenerate the SQLite/Demo snapshot so the displayed results match the current configuration.

Current high-impact rules:

- Rapid Guessing uses the person-level `NT_2 RTE <= 0.90` rule and requires at least 90% valid RT observations; CT/CUMP remain display/audit outputs.
- Similarity and copying pairs are context-only. They do not enter B3 or priority, and source/copier direction requires external context.
- AI evidence claims and priority statements must pass case-specific citation validation; failed drafts are replaced with a deterministic summary.

## Rulebook-grounded AI review

PsyMAS does not ask the LLM to discover or recalculate forensic rules. For each selected examinee, the deterministic resolver:

1. loads the versioned registry and `config/b3_index_mapping.yaml`;
2. collapses correction variants into family-level evidence signals;
3. applies the configured domain roles, B3 strength rules, and priority policy;
4. creates a case-specific evidence packet containing the applicable rule resolution, governed families, and selected raw-data cues;
5. sends that packet to the selected hosted or local model; and
6. audits the generated language before it is shown or exported.

The LLM may explain governed evidence and use raw summaries to guide inspection. It cannot create flags, change thresholds, re-count index variants, infer intent, determine misconduct, or recommend sanctions. Raw response, timing, exposure, and answer-change summaries clarify an already governed result; they cannot create a new evidence signal. See [the rulebook-grounded analysis figure](figures/llm_rulebook_analysis_logic.svg) and [its paper-ready caption](figures/llm_rulebook_analysis_logic_caption.md).

## Troubleshooting

```bash
docker compose -f docker-compose.release.yml ps
docker compose -f docker-compose.release.yml logs backend
docker compose -f docker-compose.release.yml logs ui
```

Check `http://localhost:9000/health`. If `psymas` is not found after CLI installation, run `uv tool update-shell` and restart the terminal. Do not share `.env` when it contains an API key.

## License

PsyMAS is released under the [MIT License](LICENSE).

## Concepts

**Psychometrics** uses statistical models to describe how examinees respond to test items. In PsyMAS, `mirt` can estimate item and person parameters when supplied item parameters are unavailable. These estimates support the analysis; they are not misconduct findings.

**Forensic indices** are statistical indicators of unusual response, timing, similarity, preknowledge, answer-change, or change-pattern behavior. A flag means that an output meets its package rule or approved threshold. It is a reason to review a case, not proof of intent or misconduct.

**Agents** are separate deterministic workers, such as rapid-guessing, person-fit, preknowledge, similarity, copying, tampering, and change-point workers. A workflow router runs only the workers supported by the available inputs, then writes their outputs to a shared evidence record. Agents compute or organize evidence; they do not independently decide the final case outcome.

**Evidence governance** determines which outputs may count toward a domain profile. Package-returned or approved-threshold flags may be eligible; uncalibrated or descriptive outputs remain visible for context and audit. The LLM can explain governed evidence and selected raw-data summaries, but cannot create flags, alter rules, or replace human adjudication.
