# Phase 10 completion report

## Verification executed

- 139 Python tests passed, with one Starlette/httpx test-client deprecation warning.
- 11 Playwright tests passed. Browser runs covered all ten pages, five built-in models, a five-model custom CSV comparison, download agreement, mobile navigation, loading, disconnected-backend recovery, empty states and confirmation controls.
- Next.js production build and TypeScript checks passed.
- A clean Python lock installation, pip check and the then-current 117 tests passed. A clean npm installation passed.
- Startup and shutdown through start_lab.sh succeeded.
- Saved metrics were recomputed for 30 historical, 60 fresh and 108 noisy rows. Exported parameters reproduced 30 training and 60 fresh prediction sets. Noise repair contracts passed.
- The final compliance matrix is [here](docs/phase10/REQUIREMENTS.md). The original handbook was reviewed and its hash matched the project specification.

## Scientific findings

[Methodology and accounting](docs/phase10/METHODOLOGY.md) explain the model checks and limitations. The historical progress estimate was 3,600 trials while the database holds 3,630. The estimate omitted 30 outer-baseline records. The original evidence is preserved.

The recorded noise databases contain 536,712 sampled circuit instances and 1,074,233,856 simulated shots. Completed invocation wall time totals 256.349 seconds. The interrupted invocation wall time and globally unique bound-circuit count are unavailable. Full search and noise replay were not rerun in this phase.

[Actual benchmark table](docs/phase10/BENCHMARK_TABLE.md) separates original and optimized historical results. No quantum advantage or physical hardware execution is claimed.

## Security and defects

The frontend lock overrides a vulnerable nested PostCSS version. The npm audit reports zero vulnerabilities. The targeted Pillow review confirmed version 13.0.0 remains affected by moderate CVE-2026-137940. No compatible patched release was available on 2026-12-22. The app uses Pillow indirectly for PNG output and has no identified ImageMath calls or image uploads. The Python tests, scientific audit and pip check passed, and historical result hashes remained unchanged. The Python security audit still reports the advisory. The [security review](docs/phase10/SECURITY.md) and [targeted audit](docs/phase10/pillow-security-check.json) record the residual risk.

Trusted-host and browser write-origin checks were added to reduce local browser attack exposure. Tests cover both controls. The original workspace had no Git repository. A temporary Git repository verified that all manifest files are eligible for tracking. No license has been applied.

The exported candidate also passed all 139 Python tests and all 11 browser tests, including the additional state tests.

## Release preparation

[Release notes and license recommendation](docs/phase10/RELEASE.md) describe the proposed v1.0.0 release. The local candidate is exported to `release_candidate/QuantumML-Lab/`. Local research use is ready with the documented risk. Publication remains pending a verified patch or explicit risk acceptance, author review, license approval, a repository URL and explicit permission.

## Evidence

- [Scientific audit](docs/phase10/scientific-audit.json)
- [Python test results](docs/phase10/pytest.xml)
- [Browser test results](docs/phase10/browser.json)
- [Clean installation and Python advisory results](docs/phase10/clean-install.json)
- [Built-in browser results](docs/phase10/builtin-browser-results.json)
- [Custom browser results](docs/phase10/custom-browser-result.json)
- [Screenshots of all modules](docs/screenshots/phase10/)
- [Reproduction and troubleshooting](docs/phase10/REPRODUCIBILITY.md)
- [Evidence index](docs/phase10/EVIDENCE.md)
- [Dependency license inventory](docs/phase10/dependency-licenses.json)

## Run locally

```sh
./start_lab.sh
```

Open [the app](http://127.0.0.1:3000) or [API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C to stop. Installation and verification commands are in the reproduction guide.

No public deployment, GitHub push, internship presentation or Phase 11 work was performed.
