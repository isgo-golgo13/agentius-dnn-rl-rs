# weights/

Versioned policy weights, written by `make train`:

```
weights/<policy-id>/
├── ACTIVE                 # the promoted version number
└── v0001/
    ├── policy.safetensors
    └── manifest.toml
```

Everything here except this file is ignored by git. Weights are build
output: ship them as release artifacts, not as source.
