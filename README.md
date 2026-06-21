# pi-vertex-anthropic

Pi package that registers Anthropic Claude models served through Google Vertex AI.

## Install

```bash
pi install git:github.com/mosfor/pi-vertex-anthropic
```

For a one-off test without installing:

```bash
pi -e git:github.com/mosfor/pi-vertex-anthropic
```

## Configuration

Set Google Cloud credentials before starting `pi`.

Required:

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/service-account.json
```

Project ID is read from the service account JSON `project_id`. You can override it:

```bash
export GOOGLE_CLOUD_PROJECT=my-gcp-project
# or
export VERTEX_PROJECT_ID=my-gcp-project
```

Optional:

```bash
export GOOGLE_CLOUD_LOCATION=global
# or
export VERTEX_LOCATION=us-east5

export VERTEX_ANTHROPIC_VERSION=vertex-2023-10-16

# If you already manage OAuth tokens yourself:
export GOOGLE_OAUTH_ACCESS_TOKEN=ya29...
```

## Models

Registers provider `vertex-anthropic` with:

- `claude-opus-4-8@default`
- `claude-opus-4-7@default`

## Notes

- This extension uses Vertex AI `streamRawPredict` for Anthropic publisher models.
- It intentionally does not ship credentials, project IDs, or local machine paths.
- Pi packages run with full system access. Review code before installing.
