# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| Latest release | Yes |
| Older releases | No |

## Reporting a Vulnerability

If you discover a security vulnerability in sushi, please report it privately:

1. **Do not** open a public issue
2. Open a private security advisory at
   [github.com/beamivalice/sushi/security/advisories/new](https://github.com/beamivalice/sushi/security/advisories/new) with:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

For anything that is not a vulnerability, use [GitHub issues](https://github.com/beamivalice/sushi/issues).

## Security Model

sushi is designed as a **local inference server** running on a single machine. It is not designed for production
deployment or untrusted network exposure.

### Authentication & Origin Protection
- **Off by default.** With no key set, every request is served.
- **`--api-key <token>`** (or `--api-key-env <VAR>`, which keeps the key out of the process table) requires the key on
  every request from another machine: `Authorization: Bearer`, `x-api-key` (Anthropic), `x-goog-api-key` (Gemini), HTTP
  Basic (key = password), or `?api_key=` / `?key=`. **`--admin-key <token>`** (`--admin-key-env <VAR>`) protects admin,
  settings, model-control, and download routes from non-loopback peers while keeping inference keyless unless `--api-key`
  is also set. `GET /health` and empty `OPTIONS` preflight responses stay open (`OPTIONS` returns `204` before route
  dispatch and never executes any handler, including `/v1/tools`).
- Loopback requests are trusted unless **`--api-key-strict`** is also given.
- **Cross-origin & clickjacking guards:** state-mutating routes, `/v1/tools`, stored Responses endpoints (`/v1/responses/{id}`,
  `/v1/responses/compact`), and `/v1/responses` WebSocket upgrades reject foreign browser `Origin` headers with `403`
  and omit wildcard `Access-Control-Allow-Origin: *`. Open inference routes advertise standard Anthropic/OpenAI browser SDK
  headers and `DELETE` on CORS preflight. Served Web UI HTML responses emit `X-Frame-Options: DENY` and
  `Content-Security-Policy: frame-ancestors 'none'`. Stored response IDs use 128-bit CSPRNG hex tokens (`resp_<32 hex>`),
  and non-upgrade `GET /v1/responses` requests return `426 Upgrade Required` before any model lookup or load.

### Tool Execution & Outbound URLs
- **Off by default.** Local file and web tools in both `sushi run` and Web UI chat are disabled until explicitly enabled.
- **User approval gate (Web UI).** Enabling Tools in Web UI offers tool definitions to the model, and every model-requested tool call requires explicit confirmation (**Allow**, **Allow always (session)**, or **Deny**, focused on **Deny**) before `POST /v1/tools` runs. Session approval lives in memory only and resets on page reload, toggling Tools off, changing the chat folder, or toggling Edit mode.
- **Outbound URL exfiltration gate (REPL & Web UI).** Once a local file tool has run in a session, outbound `fetch_url` and `view_image` requests to **any non-allowlisted host** always require explicit per-call user confirmation (even under Web UI session approval, regardless of path length or subdomain shape), and Markdown image previews for non-allowlisted hosts require an explicit click to load. The default outbound allowlist includes no remote public hosts; loopback/localhost targets stay excluded from the external-exfiltration prompt and remain refused by the SSRF public-address check before any socket connects.

### Recommendations
- The default bind is `127.0.0.1:12345` (this Mac only). `--host 0.0.0.0` opens the server to the network; set
  `--api-key` if you do. A port already in use is refused at startup, never shared.
- Only load models from trusted sources
- Do not run the server as root
