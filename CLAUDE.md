## Project
Streamlit app to compare Strava/Zwift segment efforts by speed. Read `SPEC.md` first; it holds the goal, decisions and milestones.

## Commands
- Install / sync: `uv sync`. Add packages with `uv add <pkg>` (dev tools: `uv add --dev <pkg>`). Never use pip directly.
- Run the app: `uv run streamlit run app.py`
- Run tests: `uv run pytest`
- Strava CLI: `uv run python -m strava_zwift.strava_api list|load|login`

## Layout
- `src/strava_zwift/`: library code (API, segments, maps). Keep logic here, not in `app.py`.
- `app.py`: Streamlit UI only.
- `tests/`: pytest tests.
- `data/`: cached API responses (git-ignored). `maps/`: background map images and calibration files.

## Strava API
- Rate limits: 100 reads per 15 minutes and 1,000 per day. Always check the cache in `data/` before calling the API; never re-fetch a cached ride.
- Tests never call the API or need network access: use fixtures built from cached `data/strava/*.json`, or small synthetic data.

## Conventions
- One branch per milestone, named `milestone/m<N>-<short-name>` (e.g. `milestone/m1-ride-picker`), branched from the previous milestone's branch (M1 from `feature/start_fresh`) until that work is merged to `main`.
- Short, to-the-point commit messages with a prefix: `feat:` new features, `fix:` bug fixes, `test:` tests only, `chore:` refactoring, tooling, docs.
- A milestone is done when its acceptance criteria in `SPEC.md` hold and `uv run pytest` passes.
- Never commit tokens or secrets (`.env`, `.strava_token.json`).
