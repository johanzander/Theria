# Theria - Smart Heating Optimization

## Project Overview

Theria is a Home Assistant add-on that optimizes heating costs using electricity price-based control. It monitors Nordpool day-ahead prices and learns thermal characteristics of heating zones to minimize energy costs while maintaining comfort.

**Current Status:** the plan runs in shadow mode. It moves the pump setpoint from dear to cheap windows and closes or opens the floor loops per room; the rest of the closed-loop shift is designed and not built.

**Canonical documents:** `docs/SOFTWARE_DESIGN.md` (how the code is built) and `docs/ALGORITHM_EXPLAINED.md` (how the plan decides, heat demand and energy calculations). Keep them current when the code changes.

## Core Strategy

**Heat Capacitor Approach** (inspired by PowerSaver):

- Pre-heat zones during cheap electricity hours (store thermal energy)
- Coast during expensive hours (use stored energy)
- Stay within user-defined comfort boundaries (e.g., 21°C ± 1°C)

**Key Principle:** Use your building's thermal mass as a battery to shift energy consumption to cheaper hours.

## Architecture

### What's Implemented ✅

1. **ThermalLearningService** - Continuously learns thermal characteristics:

   - Heating rate (°C/hour when heating active)
   - Cooling rate (°C/hour when heating off)
   - Runs every 15 minutes, tracks measurements

2. **Price plan** (`core/theria/plan/`) - the price feed is HA's Nord Pool integration (`nordpool.get_prices_for_date`),
   the one price source for the plan, the charts and the measured days; the plan moves heating by changing the pump setpoint

3. **Zone Configuration** - Multi-zone support:

   - Each zone has climate_entities, temp_sensors
   - comfort_target and allowed_deviation defined (not used yet)

4. **History Tracking** - Temperature and control event logging

5. **FastAPI Backend** - REST API with endpoints:

   - `/api/zones/{id}/status` - Zone temperature readings
   - `/api/price/current` - Current price and category
   - `/api/price/forecast` - 24h price forecast
   - `/api/thermal/characteristics` - Learned thermal rates

### What's Planned (Designed, Not Implemented) 📋

The rest of the closed-loop heat shift: window length from measured cooling, the energy limit, deviation handling. See `docs/superpowers/specs/2026-11-09-closed-loop-shift-design.md` and `2026-11-09-part1-floor-heating-design.md`.

## Key Design Decisions

1. **Heat shift, not MPC** - The plan moves a fixed setpoint step between price windows; the dynamic-programming optimizer was removed on 2026-11-10
2. **Measured state wins** - Each plan starts from the measured room; the models only say what a change would do
3. **Home Assistant Integration** - Deployed as HA add-on, not standalone
4. **Algorithm apart from temperatures** - Temperatures and limits are settings

## Configuration

### Zone Settings (config.yaml)

```yaml
zones:
  - id: "butik"
    name: "Butik"
    climate_entities:
      - "climate.vantsidan"
      - "climate.klippsidan"
    temp_sensors:
      - "climate.vantsidan"
      - "climate.klippsidan"
    comfort_target: 21.0  # Target comfort temperature
    allowed_deviation: 1.0  # Allowed variation (±°C)
    enabled: true
```

## Important Files

### Core Application

- `backend/app.py` - FastAPI application, lifespan management
- `backend/api.py` - REST API endpoints
- `core/theria/settings.py` - Configuration models (ZoneSettings)
- `core/theria/ha_client.py` - Home Assistant API client

### Optimization & Learning

- `core/theria/plan/heat_shift.py` - the plan: moves heat from dear to cheap windows (after PowerSaver)
- `core/theria/plan/shift_rules.py` - the rules around it: heat moved not cut, a started window runs to its end, measured guards end it
- `core/theria/plan/house_model.py` - fixed cooling and response curves for the ground floor and the salon
- `core/theria/plan/energy_forecast.py` - the pump's electricity for the next day, kept as forecast and shown against the measured
- `core/theria/plan/price_feed.py` - Nord Pool prices from Home Assistant (plan, charts, measured days)
- `core/theria/radiators/` - salon (Netatmo) and guest house (Tado) radiator plan, shadow mode only (design: `docs/superpowers/specs/2026-11-01-radiator-zones-design.md`)
- `core/theria/thermal_learning_service.py` - Background learning service
- `core/theria/zone_thermal_learner.py` - Per-zone thermal learning
- `core/theria/history.py` - Event history tracking

### Configuration & Documentation

- `config.yaml` - HA add-on configuration
- `README.md` - Project overview, heat capacitor concept
- `docs/SOFTWARE_DESIGN.md` - Components, data flow, storage and API
- `docs/ALGORITHM_EXPLAINED.md` - How the plan decides, heat demand and energy calculations
- `SYSTEM_SETUP.md` - Reference implementation (Johan's house)

### Infrastructure

- `Dockerfile` - HA add-on container
- `build.json` - Multi-architecture build config
- `package-addon.sh` - Local packaging script

## Development Workflow

### Start Dev Server

```bash
./dev-start.sh  # FastAPI on 8081 (restarts on .py/.yaml changes) and the frontend on 5175 with hot reload
```

Open http://localhost:5175 while developing: Vite reloads on changes in `frontend/src` and sends `/api` to 8081.
Port 8081 serves the frontend as last built into `backend/static/plan` (`npm run build` in `frontend/`).

`dev-start.sh` runs in test mode unless `.env` sets `HA_TEST_MODE=false`: it reads the real Home Assistant
and InfluxDB, but only `nordpool.get_prices_for_date` gets through as a service call. Before it starts it
copies the add-on's options, settings overrides, plan state and radiator preferences into `.dev-data/`
(`scripts/pull_addon_data.py`, through ingress; it stops if that fails), so the plan is made from the same
settings and models as in the add-on. A setpoint Theria
would have written shows on that entity until the next restart, so mode and settings can be changed
and the plan runs as usual; `[TEST MODE] Would call ...` in the log shows what was held back.

### Test

```bash
./test-server.sh  # Import tests and endpoint checks
```

### Read the live add-on

```bash
.venv/bin/python scripts/fetch_live.py OUTDIR /api/plan/forecast-check?days=7 /api/plan/day /api/plan/runs?hours=168
```

Fetches any GET endpoint of the running add-on through HA ingress (read-only) and saves each as JSON: no browser needed to
check the plan against what happened.

### Environment

- Python 3.11+ with `.venv`
- Requires `.env` file with HA_URL and HA_TOKEN
- Uses watchdog for auto-reload

## Reference System

**Johan's House (Sweden):**

- IVT AirX heat pump (Husdata H60 integration)
- 3 zones: Boutique (radiators), First Floor (floor heating), Guest House (radiators)
- Nordpool SE4 pricing
- Outdoor sensor: `sensor.outdoor`
- System identification shows: Boutique has 2.33 MJ/K thermal mass, 51.7 W/K heat loss

## Code Style & Quality Standards

**See [CODING_STANDARDS.md](../CODING_STANDARDS.md) for complete coding guidelines.**

Key highlights:

- **Pre-commit**: Zero tolerance for IDE errors/warnings
- **Error handling**: Never use string matching on exception messages
- **Testing**: Focus on behavior verification, not implementation details
- **Git commits**: Never commit without approval, no AI attribution in messages
- **Code quality**: DRY enforcement, no hasattr/fallbacks, deterministic design

## Important Notes

1. **comfort_target and allowed_deviation** - Belong to the older zone services; the plan uses `PlanSettings`
2. **Thermal characteristics** - The older learning service feeds the zone views, not the plan
3. **Port 8081** - Consistent across all configs (Dockerfile, config.yaml, docker-compose)
4. **Frontend** - React/Vite UI in `frontend/` (tabs: Overview, Värmepump, Plan, Savings, Energy, Models, Settings, Sensors, Control, Radiators)
5. **Shadow mode** - The add-on plans and records without writing; salon and guest house are shadow only in every mode
