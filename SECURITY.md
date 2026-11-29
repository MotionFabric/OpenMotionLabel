# Security policy

OpenMotionLabel handles motion-capture recordings, often of patients. Its server listens on
127.0.0.1 only, answers only requests addressed to localhost (or to host names you allow for a
tunnel), and needs an access token. See
[Privacy and security](https://motionfabric.github.io/OpenMotionLabel/privacy-and-security/) in
the documentation for the whole model.

## Supported versions

Security fixes go into the latest release. During the 1.0 release candidates, that is the latest
release candidate.

## Reporting a vulnerability

Please report vulnerabilities privately through
[GitHub's security advisories](https://github.com/MotionFabric/OpenMotionLabel/security/advisories/new),
not in a public issue. Include what you found, how to reproduce it, and what an attacker could do
with it. Do not include patient recordings or anything that identifies a person.

The maintainers will acknowledge your report and keep you informed. Once a fix is released, the
advisory is published with credit to you, unless you prefer otherwise.
