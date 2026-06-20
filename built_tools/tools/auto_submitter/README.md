# Auto-Portal Submitter

Headless browser automation for submitting IMC Prosperity trading strategies
to the official portal, polling for completion, and auto-downloading results.

## ⚠️ Operational Constraints — Read First

### 1. Headless browsers are likely blocked

The IMC portal almost certainly detects headless Chromium and will refuse login
or serve a CAPTCHA. **The default mode opens a visible browser window**
(`headless=False`). Only pass `--headless` if you have verified it works on
your network.

### 2. VPS / cloud IPs are likely blocked

Datacenter IP ranges are commonly blacklisted by trading platforms. **Run this
tool from your local machine on a residential connection.** If you must use a
remote server, tunnel through a residential proxy or VPN first.

### 3. CAPTCHA may require manual intervention

On first login (or after session expiry) the portal may present a CAPTCHA.
Use `--storage-state` to persist a manually-solved session, then subsequent
runs can skip the challenge.

## Features

- **Ledger-driven**: Reads the existing `portal-ensemble` ledger
  (`backtests/derived/portal-ensemble/<exp>/ledger.json`) to discover pending
  submissions.
- **Rate-limited**: Enforces the 1-submission-per-3-minutes portal limit via a
  persistent filesystem lock.
- **Dry-run mode**: Simulates the full pipeline without touching the portal.
- **Retry with backoff**: Failed uploads retry up to 3× with exponential
  backoff; screenshots saved on failure.
- **Tavily guard**: Optional pre-flight search for portal policy/UI changes.
- **Interactive login**: Prompts for email / password if not set via env vars.
- **Session persistence**: Saves Playwright storage state so subsequent runs can
  skip login.

## Setup

### Dependencies

```bash
pip install playwright tavily-python python-dotenv
playwright install
```

### Credentials

Set environment variables (recommended for automation):

```bash
export IMC_PORTAL_EMAIL="your@email.com"
export IMC_PORTAL_PASSWORD="your_password"
export TAVILY_API_KEY="tvly-..."  # optional
```

Or omit them — the tool will prompt interactively.

## Usage

### Dry-run (test the pipeline without touching the portal)

```bash
python -m tools.auto_submitter --experiment probe-compare --dry-run --once
```

### Submit a single variant (visible browser, default)

```bash
python -m tools.auto_submitter --experiment probe-compare --once
```

### Run until the ledger is empty

```bash
python -m tools.auto_submitter --experiment probe-compare
```

### Re-use a saved login session

Manually log in once with a visible browser, then save the session:

```bash
# Interactive — solve CAPTCHA if needed
python -m tools.auto_submitter --experiment probe-compare --once --storage-state ~/.prosperity_session.json
```

Subsequent runs reuse the saved cookies:

```bash
python -m tools.auto_submitter --experiment probe-compare --once --storage-state ~/.prosperity_session.json
```

### Force headless (not recommended)

```bash
python -m tools.auto_submitter --experiment probe-compare --headless
```

## How it works

1. **Load ledger** → find next `pending` entry (round-robin across variants).
2. **Rate-limit check** → sleep if < 3 min since last submission.
3. **Upload** → Playwright fills login form (or reuses session), navigates to
   the submit page, attaches the `.py` file, clicks submit.
4. **Poll** → scrapes the results page every 10 s for up to 10 min.
5. **Download** → on `FINISHED`, clicks the download button.
6. **Parse** → extracts per-product PnL from the portal JSON via the canonical
   `portal_reader` parser.
7. **Update ledger** → marks entry `done` with `run_id`, `total_pnl`, and
   per-product breakdowns.

## Rate limit

The portal allows **1 submission per 180 seconds**. The tool enforces this via
`backtests/derived/.last_portal_submit` — a plain-text timestamp file. Even if
you run multiple instances, they all respect the same lock.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| "playwright is not installed" | `pip install playwright && playwright install` |
| Login fails / CAPTCHA appears | Use visible browser (default); manually solve CAPTCHA once, then `--storage-state` |
| "Access denied" on headless | Expected — do not use `--headless` unless verified |
| Running on VPS/cloud IP | Use residential connection; datacenter IPs are commonly blocked |
| Selectors break after portal redesign | Open without `--headless`, note new selectors, edit `portal_driver.py` |
| Rate-limit hit unexpectedly | Check `backtests/derived/.last_portal_submit` timestamp |
| Tavily errors | Optional — set `TAVILY_API_KEY` or ignore the warning |

## Architecture

```
tools/auto_submitter/
├── config.py            # constants, env var defaults
├── rate_limiter.py      # 180 s filesystem lock
├── ledger_client.py     # read/write portal-ensemble ledger
├── portal_driver.py     # Playwright + browser-use wrapper
├── download_parser.py   # extract metrics from portal JSON
├── tavily_guard.py      # pre-flight policy check
├── orchestrator.py      # state machine + retry loop
└── __main__.py          # CLI
```
