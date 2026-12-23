# Security review

This is a single-user local research application. The startup script binds both services to 127.0.0.1. Do not expose it to a network.

## Findings and fixes

- Added trusted-host validation and a browser write-origin allowlist to the API. Regression tests cover hostile hosts and origins. CLI clients without an Origin header remain supported.
- CSV uploads are bounded to 1 MiB, 1,000 rows and 40 columns. Parsing rejects malformed headers, row widths, invalid encoding and control characters. Selected features must be finite numeric values. Dataset IDs are opaque and checked before path access. Filenames are display labels.
- Experiments enforce sample and feature limits, validated model parameters, a single worker and a 600-second timeout. Quantum runs require confirmation. Memory and CPU are bounded by these input limits, without OS-level quotas.
- Initial npm audit found a vulnerable nested PostCSS dependency. The Next.js PostCSS override and lockfile now resolve 8.5.35. The final npm audit reported zero vulnerabilities.
- The Python audit reports one vulnerability in the pinned Pillow 13.0.0. [CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) is rated moderate, CVSS 4.0 5.7. Integer division or modulo in ImageMath can raise SIGFPE when a signed 32-bit minimum value is combined with a divisor of -1. A crafted mode-I TIFF can supply such pixels, causing process termination when the affected operation is performed.

## Pillow exposure and release decision

The application uses Pillow indirectly through Matplotlib to encode PNG plots. Inspection of the application, scientific code and tests found no ImageMath calls or direct Pillow imports. The custom upload endpoint accepts validated CSV data, and no image upload or image arithmetic path was identified. This limits the identified exposure to the current local workflow. It does not establish that the dependency is free of vulnerabilities.

On 2026-12-22, the advisory listed affected versions through 13.0.0 and no patched release. The configured package index also listed 13.0.0 as the latest version. Both Python lock files retain the existing pin because no compatible published fix was available. See the [Pillow release notes](https://pillow.readthedocs.io/en/stable/releasenotes/index.html) and [package index](https://pypi.org/project/Pillow/).

Keep the application bound to loopback, accept only the existing CSV input, and avoid introducing untrusted image processing or ImageMath operations. A future image-processing path could expose the process to a denial of service. Recheck the advisory before publication and upgrade both locks when a compatible patched release is available. Local research use is ready with this documented residual risk. Publication requires explicit acceptance of the unresolved advisory or a verified patch.

[Targeted audit evidence](pillow-security-check.json) records the test and dependency audit exit codes and unchanged historical result hashes. The Python audit exits with status 1 for the single Pillow advisory. The npm audit reports zero vulnerabilities.

## Inspection and remaining risks

No credentials are required. Review the release manifest and run a secret scanner again before publication. The release exporter excludes local datasets, jobs, environments and logs, and removes local absolute paths from copied textual metadata. This review uses pattern scanning and manual inspection, which cannot guarantee the absence of secrets.

Local datasets and results persist until removed by the operator. Cancelled or failed jobs can retain diagnostic files. No automatic retention or disk quota covers accumulated jobs. Local users can access the API without authentication. Origin checks do not authenticate non-browser clients. Shared hosting would require authentication, authorization, rate limiting, isolation, secure storage, request-body limits at a proxy and a dedicated security review. Dependency audits are point-in-time checks.

The test-client deprecation warning is from Starlette/httpx. It did not fail tests. No security penetration test or production deployment was performed.
