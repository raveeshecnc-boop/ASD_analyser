## ASD Patient Care Dashboard (Streamlit)

A local Streamlit dashboard for ASD (Autism Spectrum Disorder) caregiving workflows. It includes:

- **Doctor view**: temperature vs. emotion/behavior analysis, correlations, recommendations, and clinical notes.
- **Parent view**: daily guidance, alert banner, checklists/toolkit, and daily logs.
- **Local storage**: clinical notes, alerts, and daily logs are stored in a local SQLite database.

## Tech stack

- **Python**
- **Streamlit** UI
- **Pandas / NumPy** for data handling
- **Plotly** for charts
- **SQLite** for local persistence

## Project files

- `asd_dashboard.py`: Streamlit app entrypoint
- `requirements.txt`: Python dependencies
- `asd_dashboard.db`: local SQLite database (created/used at runtime)
- `asd_research_paper_compact.pdf`: reference paper used for model formulas (optional)

## Run locally

### Prerequisites

- **Python 3.9+** (recommended: 3.10+)

### Setup (Windows / PowerShell)

```bash
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Start the app

```bash
streamlit run asd_dashboard.py
```

Streamlit will print a local URL (typically `http://localhost:8501`).

## Demo accounts

These credentials are hard-coded for demo purposes in `asd_dashboard.py`:

- **Doctor**: username `doctor`, password `doc123`
- **Parent**: username `parent`, password `parent123`

## Data & persistence

- **Charts**: the dashboard generates **sample (synthetic) data** on the fly for the visualizations.
- **SQLite DB**: the app uses a local SQLite file named `asd_dashboard.db` for:
  - `clinical_notes`
  - `daily_logs`
  - `alerts`

Tables are created automatically on startup (if missing).

## Flow charts & diagrams

> These diagrams are written in **Mermaid**. If your Markdown viewer doesn’t render Mermaid, view this README on GitHub or in a Mermaid-enabled Markdown preview.

### 1) App flow (high level)

```mermaid
flowchart TD
  A[Start Streamlit app<br/>streamlit run asd_dashboard.py] --> B[create_tables()<br/>ensure SQLite tables exist]
  B --> C{Logged in?}
  C -- No --> D[Login page<br/>username + password]
  D --> E{Valid credentials?}
  E -- No --> D
  E -- Yes --> F{User type}
  F -- Doctor --> G[Doctor dashboard]
  F -- Parent --> H[Parent dashboard]
  G --> I[Logout] --> C
  H --> J[Logout] --> C
```

### 2) Doctor dashboard (main capabilities)

```mermaid
flowchart LR
  D[Doctor dashboard] --> S[Generate synthetic dataset<br/>30 days temperature + scores]
  S --> V[Charts: trends + correlations + predictions]
  V --> R[Compute: correlations, optimal temp range,<br/>risk label, incident probability, Cohen's d]
  D --> N[Clinical notes]
  N --> N1[Add note] --> DB[(SQLite: clinical_notes)]
  DB --> N2[Load recent notes]
  D --> L[Parent daily logs]
  L --> L1[Load logs] --> DB2[(SQLite: daily_logs)]
  L --> L2[Mark logs as read<br/>session_state only]
  D --> A[Alerts]
  A --> A1[Send/Clear alert] --> DB3[(SQLite: alerts)]
```

### 3) Parent dashboard (main capabilities)

```mermaid
flowchart LR
  P[Parent dashboard] --> X[Alert overlay]
  X --> X1[get_alert_status()] --> DB3[(SQLite: alerts)]
  P --> G[Guidance tabs<br/>home, temperature guide, warning signs, checklist]
  P --> T[Weekly trends (synthetic charts)]
  P --> RT[Routine tracker + toolkit]
  P --> DL[Daily log form]
  DL --> DL1[Save daily log] --> DB2[(SQLite: daily_logs)]
  P --> CN[Clinical notes feed]
  CN --> CN1[Load notes] --> DB1[(SQLite: clinical_notes)]
  P --> MR[Mark notes as read<br/>session_state only]
```

### 4) Alerts / notes / logs interactions (sequence)

```mermaid
sequenceDiagram
  participant Doctor as Doctor UI
  participant Parent as Parent UI
  participant App as Streamlit app
  participant DB as SQLite (asd_dashboard.db)

  Doctor->>App: Click "Send Alert to Parent"
  App->>DB: UPDATE alerts SET active=1, updated_at, sender
  Parent->>App: Render parent dashboard
  App->>DB: SELECT active, updated_at, sender FROM alerts
  App-->>Parent: Show red flashing overlay + sender/time

  Parent->>App: Save Daily Log
  App->>DB: INSERT INTO daily_logs (...)
  Doctor->>App: View "Parent Daily Logs"
  App->>DB: SELECT * FROM daily_logs ORDER BY id DESC LIMIT 10
  App-->>Doctor: Display latest parent logs

  Doctor->>App: Save Clinical Note
  App->>DB: INSERT INTO clinical_notes (...)
  Parent->>App: View "Clinical Notes"
  App->>DB: SELECT * FROM clinical_notes ORDER BY id DESC LIMIT 10
  App-->>Parent: Display latest clinical notes
```

### 5) SQLite schema (ER diagram)

```mermaid
erDiagram
  CLINICAL_NOTES {
    INTEGER id PK
    TEXT created_at
    TEXT author
    TEXT note
  }

  DAILY_LOGS {
    INTEGER id PK
    TEXT created_at
    TEXT author
    REAL temperature
    TEXT mood
    TEXT behaviors
    TEXT note
    INTEGER read_by_doctor
  }

  ALERTS {
    INTEGER id PK "always 1"
    INTEGER active
    TEXT updated_at
    TEXT sender
  }
```

## Notes / limitations

- **Not production-ready authentication**: credentials are in code (demo only).
- **Local-only storage**: SQLite file is intended for local testing/demos.
- **Git ignore**: this repo ignores `.venv/`, `__pycache__/`, `*.db`, and `*.exe` (see `.gitignore`).

## Troubleshooting

### `streamlit` is not recognized

Make sure your virtual environment is activated and Streamlit is installed:

```bash
.\.venv\Scripts\activate
pip show streamlit
```

### Reset local data

If you want a fresh start, delete the SQLite database file and rerun the app:

- Delete `asd_dashboard.db`
- Run `streamlit run asd_dashboard.py`

