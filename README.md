# credit-risk-rag

Retrieval-augmented generation for credit risk. This is a project skeleton.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- GNU make

## Getting started

```sh
make install   # create the environment and install the pre-commit hook
make check     # lint, type-check and test
uv run creditrag --version
```

## Configuration

Settings are read from `CREDITRAG_*` environment variables or a local `.env` file.
See `.env.example`.
