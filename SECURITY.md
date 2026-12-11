# Security Policy

## Reporting a vulnerability

If you find a security issue in FilmComp, please report it privately through GitHub's [private vulnerability reporting](https://github.com/bardisty/comfyui-filmcomp/security/advisories/new) rather than opening a public issue.

## API keys

**Topaz Video Upscale** reads your Topaz API key from the `TOPAZ_API_KEY` environment variable or `<ComfyUI user dir>/topaz_api_key.txt`. It never stores keys in node widgets, saved workflows, or output metadata. Please don't paste API keys into bug reports or exported workflows.
